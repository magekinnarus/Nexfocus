from pathlib import Path

import numpy as np
import datetime
import random
import math
import os
import ntpath
import cv2
import re
from typing import List, Tuple, AnyStr, NamedTuple

import json
import hashlib

from PIL import Image

import modules.config
import modules.prompt_presets


LANCZOS = (Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS)

# Regexp compiled once. Matches entries with the following pattern:
# <lora:some_lora:1>
# <lora:aNotherLora:-1.6>
LORAS_PROMPT_PATTERN = re.compile(r"(<lora:([^:]+):([+-]?(?:\d+(?:\.\d*)?|\.\d+))>)", re.X)

HASH_SHA256_LENGTH = 10


def erode_or_dilate(x, k):
    k = int(k)
    if k > 0:
        return cv2.dilate(x, kernel=np.ones(shape=(3, 3), dtype=np.uint8), iterations=k)
    if k < 0:
        return cv2.erode(x, kernel=np.ones(shape=(3, 3), dtype=np.uint8), iterations=-k)
    return x


def resample_image(im, width, height):
    im = Image.fromarray(im)
    im = im.resize((int(width), int(height)), resample=LANCZOS)
    return np.array(im)


def resize_image(im, width, height, resize_mode=1):
    """
    Resizes an image with the specified resize_mode, width, and height.

    Args:
        resize_mode: The mode to use when resizing the image.
            0: Resize the image to the specified width and height.
            1: Resize the image to fill the specified width and height, maintaining the aspect ratio, and then center the image within the dimensions, cropping the excess.
            2: Resize the image to fit within the specified width and height, maintaining the aspect ratio, and then center the image within the dimensions, filling empty with data from image.
        im: The image to resize.
        width: The width to resize the image to.
        height: The height to resize the image to.
    """

    im = Image.fromarray(im)

    def resize(im, w, h):
        return im.resize((w, h), resample=LANCZOS)

    if resize_mode == 0:
        res = resize(im, width, height)

    elif resize_mode == 1:
        ratio = width / height
        src_ratio = im.width / im.height

        src_w = width if ratio > src_ratio else im.width * height // im.height
        src_h = height if ratio <= src_ratio else im.height * width // im.width

        resized = resize(im, src_w, src_h)
        res = Image.new("RGB", (width, height))
        res.paste(resized, box=(width // 2 - src_w // 2, height // 2 - src_h // 2))

    else:
        ratio = width / height
        src_ratio = im.width / im.height

        src_w = width if ratio < src_ratio else im.width * height // im.height
        src_h = height if ratio >= src_ratio else im.height * width // im.width

        resized = resize(im, src_w, src_h)
        res = Image.new("RGB", (width, height))
        res.paste(resized, box=(width // 2 - src_w // 2, height // 2 - src_h // 2))

        if ratio < src_ratio:
            fill_height = height // 2 - src_h // 2
            if fill_height > 0:
                res.paste(resized.resize((width, fill_height), box=(0, 0, width, 0)), box=(0, 0))
                res.paste(resized.resize((width, fill_height), box=(0, resized.height, width, resized.height)), box=(0, fill_height + src_h))
        elif ratio > src_ratio:
            fill_width = width // 2 - src_w // 2
            if fill_width > 0:
                res.paste(resized.resize((fill_width, height), box=(0, 0, 0, height)), box=(0, 0))
                res.paste(resized.resize((fill_width, height), box=(resized.width, 0, resized.width, height)), box=(fill_width + src_w, 0))

    return np.array(res)


def get_shape_ceil(h, w):
    return math.ceil(((h * w) ** 0.5) / 64.0) * 64.0


def get_image_shape_ceil(im):
    H, W = im.shape[:2]
    return get_shape_ceil(H, W)


def set_image_shape_ceil(im, shape_ceil):
    shape_ceil = float(shape_ceil)

    H_origin, W_origin, _ = im.shape
    H, W = H_origin, W_origin
    
    for _ in range(256):
        current_shape_ceil = get_shape_ceil(H, W)
        if abs(current_shape_ceil - shape_ceil) < 0.1:
            break
        k = shape_ceil / current_shape_ceil
        H = int(round(float(H) * k / 64.0) * 64)
        W = int(round(float(W) * k / 64.0) * 64)

    if H == H_origin and W == W_origin:
        return im

    return resample_image(im, width=W, height=H)


def HWC3(x):
    assert x.dtype == np.uint8
    if x.ndim == 2:
        x = x[:, :, None]
    assert x.ndim == 3
    H, W, C = x.shape
    assert C == 1 or C == 3 or C == 4
    if C == 3:
        return x
    if C == 1:
        return np.concatenate([x, x, x], axis=2)
    if C == 4:
        color = x[:, :, 0:3].astype(np.float32)
        alpha = x[:, :, 3:4].astype(np.float32) / 255.0
        y = color * alpha + 255.0 * (1.0 - alpha)
        y = y.clip(0, 255).astype(np.uint8)
        return y


def remove_empty_str(items, default=None):
    items = [x for x in items if x != ""]
    if len(items) == 0 and default is not None:
        return [default]
    return items


def safe_str(x):
    x = str(x)
    for _ in range(16):
        x = x.replace('  ', ' ')
    return x.strip(",. \r\n")


def join_prompts(*args, **kwargs):
    prompts = [str(x) for x in args if str(x) != ""]
    if len(prompts) == 0:
        return ""
    if len(prompts) == 1:
        return prompts[0]
    return ', '.join(prompts)


INVALID_OUTPUT_FOLDER_CHARS = set('<>:"|?*')
WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    ['CON', 'PRN', 'AUX', 'NUL']
    + [f'{prefix}{number}' for prefix in ('COM', 'LPT') for number in range(1, 10)]
)


def normalize_output_folder(output_folder=None) -> str:
    """Validate and normalize an optional relative output folder inside outputs/."""
    if output_folder is None:
        return ''
    raw = str(output_folder)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError('Output folder must not contain null bytes or control characters.')

    cleaned = raw.strip()
    if not cleaned:
        return ''

    if cleaned.startswith(('/', '\\')) or ntpath.splitdrive(cleaned)[0]:
        raise ValueError('Output folder must be a relative folder inside outputs/, not an absolute or rooted path.')

    if any(ch in INVALID_OUTPUT_FOLDER_CHARS for ch in cleaned):
        raise ValueError('Output folder contains invalid characters (<>:"|?*).')

    trimmed = cleaned.rstrip('/\\')
    if not trimmed:
        raise ValueError('Output folder must be a relative folder inside outputs/.')

    segments = trimmed.replace('\\', '/').split('/')
    for seg in segments:
        if seg == '' or seg.strip() == '':
            raise ValueError('Output folder must not contain empty path segments.')
        if seg in ('.', '..'):
            raise ValueError("Output folder must not contain '.' or '..' segments.")
        if seg.endswith((' ', '.')):
            raise ValueError('Output folder names must not end with a space or a dot.')
        if seg.split('.', 1)[0].rstrip(' ').upper() in WINDOWS_RESERVED_DEVICE_NAMES:
            raise ValueError(
                f"Output folder must not use a Windows reserved device name ('{seg}'), such as CON, NUL or COM1."
            )

    return '/'.join(segments)


def _is_strictly_inside(base_path, target_path) -> bool:
    base_cmp = os.path.normcase(base_path)
    target_cmp = os.path.normcase(target_path)
    try:
        common = os.path.commonpath([base_cmp, target_cmp])
    except ValueError:  # different drives, or a device-namespace path
        return False
    return common == base_cmp and target_cmp != base_cmp


def resolve_output_folder(base_folder, output_folder=None):
    """Resolve a validated relative output folder strictly inside base_folder, or return None if empty."""
    normalized = normalize_output_folder(output_folder)
    if not normalized:
        return None

    base_abs = os.path.abspath(base_folder)
    target_dir = os.path.abspath(os.path.join(base_abs, *normalized.split('/')))
    # Check the path that is actually returned, and where it leads through links.
    if not (
        _is_strictly_inside(base_abs, target_dir)
        and _is_strictly_inside(os.path.realpath(base_abs), os.path.realpath(target_dir))
    ):
        raise ValueError('Output folder must stay strictly inside the outputs directory.')

    relative = os.path.relpath(target_dir, base_abs).replace(os.sep, '/')
    if os.path.normcase(relative) != os.path.normcase(normalized):
        raise ValueError('Output folder name would be rewritten by the operating system.')

    return normalized, target_dir


def generate_temp_filename(folder='./outputs/', extension='png', output_folder=None):
    current_time = datetime.datetime.now()
    date_string = current_time.strftime("%Y-%m-%d")
    time_string = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    random_number = random.randint(1000, 9999)
    filename = f"{time_string}_{random_number}.{extension}"
    resolved = resolve_output_folder(folder, output_folder)
    if resolved is None:
        result = os.path.join(folder, date_string, filename)
        return date_string, os.path.abspath(result), filename
    folder_label, target_dir = resolved
    result = os.path.join(target_dir, filename)
    return folder_label, os.path.abspath(result), filename


def sha256(filename, use_addnet_hash=False, length=HASH_SHA256_LENGTH):
    if use_addnet_hash:
        with open(filename, "rb") as file:
            sha256_value = addnet_hash_safetensors(file)
    else:
        sha256_value = calculate_sha256(filename)

    return sha256_value[:length] if length is not None else sha256_value


def addnet_hash_safetensors(b):
    """kohya-ss hash for safetensors from https://github.com/kohya-ss/sd-scripts/blob/main/library/train_util.py"""
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    b.seek(0)
    header = b.read(8)
    n = int.from_bytes(header, "little")

    offset = n + 8
    b.seek(offset)
    for chunk in iter(lambda: b.read(blksize), b""):
        hash_sha256.update(chunk)

    return hash_sha256.hexdigest()


def calculate_sha256(filename) -> str:
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(blksize), b""):
            hash_sha256.update(chunk)

    return hash_sha256.hexdigest()


def quote(text):
    if ',' not in str(text) and '\n' not in str(text) and ':' not in str(text):
        return text

    return json.dumps(text, ensure_ascii=False)


def unquote(text):
    if len(text) == 0 or text[0] != '"' or text[-1] != '"':
        return text

    try:
        return json.loads(text)
    except Exception:
        return text


def unwrap_prompt_preset_text_from_prompt(prompt_preset_text, prompt):
    """
    Checks the prompt to see if the prompt-preset text is wrapped around it. If
    so, returns True plus the prompt text without the preset text. Otherwise,
    returns
    False with the original prompt.

    Note that the "cleaned" version of the prompt-preset text is only used for
    matching purposes here. It isn't returned; the original text is not modified.
    """
    stripped_prompt = prompt
    stripped_prompt_preset_text = prompt_preset_text
    if "{prompt}" in stripped_prompt_preset_text:
        # Work out whether the prompt is wrapped in the prompt-preset text. If
        # so, return the "inner" prompt text that is not part of the preset.
        try:
            left, right = stripped_prompt_preset_text.split("{prompt}", 2)
        except ValueError as e:
            # If the prompt-preset text has multiple "{prompt}"s, we can't split it into
            # two parts. This is an error, but we can't do anything about it.
            print(f"Unable to compare prompt-preset text to prompt:\n{prompt_preset_text}")
            print(f"Error: {e}")
            return False, prompt, ''

        left_pos = stripped_prompt.find(left)
        right_pos = stripped_prompt.find(right)
        if 0 <= left_pos < right_pos:
            real_prompt = stripped_prompt[left_pos + len(left):right_pos]
            prompt = stripped_prompt.replace(left + real_prompt + right, '', 1)
            if prompt.startswith(", "):
                prompt = prompt[2:]
            if prompt.endswith(", "):
                prompt = prompt[:-2]
            return True, prompt, real_prompt
    else:
        # Work out whether the given prompt ends with the prompt-preset text.
        # If so, return the prompt text up to where the preset text starts.
        if stripped_prompt.endswith(stripped_prompt_preset_text):
            prompt = stripped_prompt[: len(stripped_prompt) - len(stripped_prompt_preset_text)]
            if prompt.endswith(", "):
                prompt = prompt[:-2]
            return True, prompt, prompt

    return False, prompt, ''


def extract_original_prompts(prompt_preset, prompt, negative_prompt):
    """
    Takes a prompt preset and compares it to the prompt and negative prompt. If
    the preset matches, returns True plus the prompt and negative prompt with the
    preset text removed. Otherwise, returns False with the original prompt and
    negative prompt.
    """
    if not prompt_preset.prompt and not prompt_preset.negative_prompt:
        return False, prompt, negative_prompt

    match_positive, extracted_positive, real_prompt = unwrap_prompt_preset_text_from_prompt(
        prompt_preset.prompt, prompt
    )
    if not match_positive:
        return False, prompt, negative_prompt, ''

    match_negative, extracted_negative, _ = unwrap_prompt_preset_text_from_prompt(
        prompt_preset.negative_prompt, negative_prompt
    )
    if not match_negative:
        return False, prompt, negative_prompt, ''

    return True, extracted_positive, extracted_negative, real_prompt


def extract_prompt_presets_from_prompt(prompt, negative_prompt):
    extracted = []
    applicable_prompt_presets = []

    for prompt_preset_name, (prompt_preset_prompt, prompt_preset_negative_prompt) in modules.prompt_presets.prompt_presets.items():
        applicable_prompt_presets.append(PromptPreset(name=prompt_preset_name, prompt=prompt_preset_prompt, negative_prompt=prompt_preset_negative_prompt))

    real_prompt = ''

    while True:
        found_prompt_preset = None

        for prompt_preset in applicable_prompt_presets:
            is_match, new_prompt, new_neg_prompt, new_real_prompt = extract_original_prompts(
                prompt_preset, prompt, negative_prompt
            )
            if is_match:
                found_prompt_preset = prompt_preset
                prompt = new_prompt
                negative_prompt = new_neg_prompt
                if real_prompt == '' and new_real_prompt != '' and new_real_prompt != prompt:
                    real_prompt = new_real_prompt
                break

        if not found_prompt_preset:
            break

        applicable_prompt_presets.remove(found_prompt_preset)
        extracted.append(found_prompt_preset.name)

    return list(reversed(extracted)), real_prompt, negative_prompt


class PromptPreset(NamedTuple):
    name: str
    prompt: str
    negative_prompt: str


def is_json(data: str) -> bool:
    try:
        loaded_json = json.loads(data)
        assert isinstance(loaded_json, dict)
    except (ValueError, AssertionError):
        return False
    return True


def get_filname_by_stem(lora_name, filenames: List[str]) -> str | None:
    for filename in filenames:
        path = Path(filename)
        if lora_name == path.stem:
            return filename
    return None


def get_file_from_folder_list(name, folders):
    if not isinstance(folders, list):
        folders = [folders]

    name_norm = str(name).replace('\\', '/').replace('/', os.sep)

    for folder in folders:
        filename = os.path.abspath(os.path.realpath(os.path.join(folder, name_norm)))
        if os.path.isfile(filename):
            return filename

    # Fallback search for sdxl_vae.safetensors under sdxl/ if searched directly
    if name_norm.lower() == 'sdxl_vae.safetensors':
        for folder in folders:
            fallback_name = os.path.join('sdxl', name_norm)
            filename = os.path.abspath(os.path.realpath(os.path.join(folder, fallback_name)))
            if os.path.isfile(filename):
                return filename

    return os.path.abspath(os.path.realpath(os.path.join(folders[0], name_norm)))


def get_enabled_loras(loras: list, remove_none=True) -> list:
    return [(lora[1], lora[2]) for lora in loras if lora[0] and (lora[1] != 'None' if remove_none else True)]


def parse_lora_references_from_prompt(prompt: str, loras: List[Tuple[AnyStr, float]], loras_limit: int = 5,
                                      skip_file_check=False, prompt_cleanup=True, deduplicate_loras=True,
                                      lora_filenames=None) -> tuple[List[Tuple[AnyStr, float]], str]:
    # prevent unintended side effects when returning without detection
    loras = loras.copy()

    if lora_filenames is None:
        lora_filenames = []

    found_loras = []
    prompt_without_loras = ''
    cleaned_prompt = ''

    for token in prompt.split(','):
        matches = LORAS_PROMPT_PATTERN.findall(token)

        if len(matches) == 0:
            prompt_without_loras += token + ', '
            continue
        for match in matches:
            lora_name = match[1] + '.safetensors'
            if not skip_file_check:
                lora_name = get_filname_by_stem(match[1], lora_filenames)
            if lora_name is not None:
                found_loras.append((lora_name, float(match[2])))
            token = token.replace(match[0], '')
        prompt_without_loras += token + ', '

    if prompt_without_loras != '':
        cleaned_prompt = prompt_without_loras[:-2]

    if prompt_cleanup:
        cleaned_prompt = cleanup_prompt(prompt_without_loras)

    new_loras = []
    lora_names = [lora[0] for lora in loras]
    for found_lora in found_loras:
        if deduplicate_loras and (found_lora[0] in lora_names or found_lora in new_loras):
            continue
        new_loras.append(found_lora)

    if len(new_loras) == 0:
        return loras, cleaned_prompt

    updated_loras = []
    for lora in loras + new_loras:
        if lora[0] != "None":
            updated_loras.append(lora)

    return updated_loras[:loras_limit], cleaned_prompt




def cleanup_prompt(prompt):
    prompt = re.sub(' +', ' ', prompt)
    prompt = re.sub(',+', ',', prompt)
    cleaned_prompt = ''
    for token in prompt.split(','):
        token = token.strip()
        if token == '':
            continue
        cleaned_prompt += token + ', '
    return cleaned_prompt[:-2]


def get_image_size_info(image: np.ndarray, aspect_ratios: list) -> str:
    try:
        image = Image.fromarray(np.uint8(image))
        width, height = image.size
        ratio = round(width / height, 2)
        gcd = math.gcd(width, height)
        lcm_ratio = f'{width // gcd}:{height // gcd}'
        size_info = f'Image Size: {width} x {height}, Ratio: {ratio}, {lcm_ratio}'

        closest_ratio = min(aspect_ratios, key=lambda x: abs(ratio - float(x.split('*')[0]) / float(x.split('*')[1])))
        recommended_width, recommended_height = map(int, closest_ratio.split('*'))
        recommended_ratio = round(recommended_width / recommended_height, 2)
        recommended_gcd = math.gcd(recommended_width, recommended_height)
        recommended_lcm_ratio = f'{recommended_width // recommended_gcd}:{recommended_height // recommended_gcd}'

        size_info = f'{width} x {height}, {ratio}, {lcm_ratio}'
        size_info += f'\n{recommended_width} x {recommended_height}, {recommended_ratio}, {recommended_lcm_ratio}'

        return size_info
    except Exception as e:
        return f'Error reading image: {e}'
