import os
import re
import args_manager
import modules.config
import html
import json
import threading
import urllib.parse
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from modules.flags import OutputFormat
from modules.meta_parser import MetadataParser, get_exif
from modules.image_previews import try_write_preview_for_image
from modules.util import generate_temp_filename, normalize_output_folder, resolve_output_folder

log_cache = {}
_log_cache_lock = threading.RLock()

_designated_output_folder_lock = threading.RLock()
_designated_output_folder: str = ""

CHRONOLOGICAL_LOG_MARKER = '<!--nexfocus-log-order:chronological-->'
LOG_SPLIT_MARKER = '<!--fooocus-log-split-->'
LATEST_ANCHOR = '<div id="latest"></div>'
_IMAGE_CONTAINER_START_RE = re.compile(r'<div\b[^>]*\bclass=["\']image-container["\'][^>]*>')


def _extract_middle_part(existing_html: str) -> str:
    existing_split = existing_html.split(LOG_SPLIT_MARKER)
    if len(existing_split) == 3:
        return existing_split[1]
    return existing_split[0]


def _reverse_legacy_middle_part(middle_part: str) -> str:
    matches = list(_IMAGE_CONTAINER_START_RE.finditer(middle_part))
    if not matches:
        return middle_part
    prefix = middle_part[:matches[0].start()]
    blocks = [
        middle_part[matches[idx].start():(matches[idx + 1].start() if idx + 1 < len(matches) else len(middle_part))]
        for idx in range(len(matches))
    ]
    reversed_blocks = ''.join(block.rstrip('\r\n') + '\n\n' for block in reversed(blocks))
    return prefix + reversed_blocks


def _normalize_cache_path(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def invalidate_log_cache(log_path=None) -> int:
    """Drop the cached log body for ``log_path`` (or every cached log when None). Returns the count removed."""
    with _log_cache_lock:
        if log_path is None:
            removed = len(log_cache)
            log_cache.clear()
            return removed
        target = _normalize_cache_path(log_path)
        keys = [key for key in log_cache if _normalize_cache_path(key) == target]
        for key in keys:
            log_cache.pop(key, None)
        return len(keys)


def invalidate_log_cache_under(folder_path) -> int:
    """Drop every cached log located inside ``folder_path`` (used by folder moves/renames)."""
    base = _normalize_cache_path(folder_path)
    with _log_cache_lock:
        keys = []
        for key in log_cache:
            candidate = _normalize_cache_path(key)
            try:
                if os.path.commonpath([base, candidate]) == base:
                    keys.append(key)
            except ValueError:
                continue
        for key in keys:
            log_cache.pop(key, None)
        return len(keys)


def set_designated_output_folder(output_folder=None) -> str:
    """Record the UI's selected Output Folder ('' means today's date folder). Invalid values raise ValueError and leave the state unchanged."""
    global _designated_output_folder
    normalized = normalize_output_folder(output_folder)
    if normalized:
        resolve_output_folder(modules.config.path_outputs, normalized)
    with _designated_output_folder_lock:
        _designated_output_folder = normalized
    return normalized


def get_designated_output_folder() -> str:
    with _designated_output_folder_lock:
        return _designated_output_folder


def get_designated_output_dir(outputs_root=None) -> Path:
    root = outputs_root if outputs_root is not None else modules.config.path_outputs
    folder = get_designated_output_folder()
    if folder:
        resolved = resolve_output_folder(root, folder)
        if resolved is not None:
            return Path(resolved[1])
    return Path(os.path.abspath(root)) / datetime.now().strftime("%Y-%m-%d")


def get_current_html_path(output_format=None, output_folder=None):
    output_format = output_format if output_format else modules.config.default_output_format
    folder_label, local_temp_filename, only_name = generate_temp_filename(
        folder=modules.config.path_outputs,
        extension=output_format,
        output_folder=output_folder,
    )
    html_name = os.path.join(os.path.dirname(local_temp_filename), 'log.html')
    return html_name


def log(
    img,
    metadata,
    metadata_parser: MetadataParser | None = None,
    output_format=None,
    task=None,
    persist_image=True,
    clipboard_metadata: dict | None = None,
    output_folder=None,
) -> str:
    disable_image_log = getattr(args_manager.args, 'disable_image_log', False)
    use_temp_outputs = disable_image_log or not persist_image
    path_outputs = modules.config.temp_path if use_temp_outputs else modules.config.path_outputs
    effective_output_folder = None if use_temp_outputs else output_folder
    output_format = output_format if output_format else modules.config.default_output_format
    folder_label, local_temp_filename, only_name = generate_temp_filename(
        folder=path_outputs,
        extension=output_format,
        output_folder=effective_output_folder,
    )
    os.makedirs(os.path.dirname(local_temp_filename), exist_ok=True)

    parsed_parameters = metadata_parser.to_string(metadata.copy()) if metadata_parser is not None else ''
    
    if isinstance(img, str):
        image = Image.open(img).convert('RGB')
    else:
        # np array
        image = Image.fromarray(img)

    if output_format == OutputFormat.PNG.value:
        if parsed_parameters != '':
            pnginfo = PngInfo()
            pnginfo.add_text('parameters', parsed_parameters)
            pnginfo.add_text('fooocus_scheme', metadata_parser.get_scheme().value)
        else:
            pnginfo = None
        image.save(local_temp_filename, pnginfo=pnginfo)
    elif output_format == OutputFormat.JPEG.value:
        image.save(local_temp_filename, quality=95, optimize=True, progressive=True, exif=get_exif(parsed_parameters, metadata_parser.get_scheme().value) if metadata_parser else Image.Exif())
    elif output_format == OutputFormat.WEBP.value:
        image.save(local_temp_filename, quality=95, lossless=False, exif=get_exif(parsed_parameters, metadata_parser.get_scheme().value) if metadata_parser else Image.Exif())
    else:
        image.save(local_temp_filename)

    if not use_temp_outputs:
        # Derived 1024px WebP preview from the in-memory image; never fails generation.
        try_write_preview_for_image(local_temp_filename, pil_image=image)

    if disable_image_log:
        return local_temp_filename

    html_name = os.path.join(os.path.dirname(local_temp_filename), 'log.html')

    css_styles = (
        "<style>"
        "body { background-color: #121212; color: #E0E0E0; } "
        "a { color: #BB86FC; } "
        ".metadata { border-collapse: collapse; width: 100%; } "
        ".metadata .label { width: 15%; } "
        ".metadata .value { width: 85%; font-weight: bold; } "
        ".metadata th, .metadata td { border: 1px solid #4d4d4d; padding: 4px; } "
        ".image-container img { height: auto; max-width: 512px; display: block; padding-right:10px; } "
        ".image-container div { text-align: center; padding: 4px; } "
        "hr { border-color: gray; } "
        "button { background-color: black; color: white; border: 1px solid grey; border-radius: 5px; padding: 5px 10px; text-align: center; display: inline-block; font-size: 16px; cursor: pointer; }"
        "button:hover {background-color: grey; color: black;}"
        "</style>"
    )

    js = (
        """<script>
        function to_clipboard(btn, txt) {
        txt = decodeURIComponent(txt);
        if (navigator.clipboard) {
            navigator.clipboard.writeText(txt);
        } else {
            const textArea = document.createElement('textArea');
            textArea.value = txt;
            textArea.style.width = 0;
            textArea.style.position = 'fixed';
            textArea.style.left = '-999px';
            textArea.style.top = '10px';
            textArea.setAttribute('readonly', 'readonly');
            document.body.appendChild(textArea);

            textArea.select();
            document.execCommand('copy');
            document.body.removeChild(textArea);
        }
        if (btn) {
            const oldText = btn.innerText;
            btn.innerText = 'Copied!';
            setTimeout(() => { btn.innerText = oldText; }, 2000);
        }
        }
        </script>"""
    )

    escaped_label = html.escape(folder_label)
    begin_part = (
        f"<!DOCTYPE html><html><head><title>Nexfocus Image Log {escaped_label}</title>{css_styles}</head>"
        f"<body>{js}{CHRONOLOGICAL_LOG_MARKER}"
        f"<p>Nexfocus Image Log {escaped_label} (private)</p>\n"
        f"<p><a href=\"#latest\">Jump to latest</a></p>\n"
        f"<p>Metadata is embedded if enabled in the config or developer debug mode. You can find the information for each image in line Metadata Scheme.</p>"
        f"{LOG_SPLIT_MARKER}\n\n"
    )
    end_part = f"\n{LOG_SPLIT_MARKER}{LATEST_ANCHOR}</body></html>"

    with _log_cache_lock:
        middle_part = log_cache.get(html_name, "")

    if middle_part == "":
        if os.path.exists(html_name):
            with open(html_name, 'r', encoding='utf-8') as f:
                existing_html = f.read()
            middle_part = _extract_middle_part(existing_html)
            if CHRONOLOGICAL_LOG_MARKER not in existing_html:
                middle_part = _reverse_legacy_middle_part(middle_part)

    div_name = only_name.replace('.', '_')
    item = f"<div id=\"{div_name}\" class=\"image-container\"><hr><table><tr>\n"
    item += f"<td><a href=\"{only_name}\" target=\"_blank\"><img src='{only_name}' onerror=\"this.closest('.image-container').style.display='none';\" loading='lazy'/></a><div>{only_name}</div></td>"
    item += "<td><table class='metadata'>"
    for label, key, value in metadata:
        label_txt = html.escape(str(label))
        value_txt = html.escape(str(value)).replace('\n', ' <br> ')
        item += f"<tr><td class='label'>{label_txt}</td><td class='value'>{value_txt}</td></tr>\n"

    if task is not None and 'positive' in task and 'negative' in task:
        positive_text = html.escape(', '.join(str(value) for value in task['positive']))
        negative_text = html.escape(', '.join(str(value) for value in task['negative']))
        full_prompt_details = f"""<details><summary>Positive</summary>{positive_text}</details>
        <details><summary>Negative</summary>{negative_text}</details>"""
        item += f"<tr><td class='label'>Full raw prompt</td><td class='value'>{full_prompt_details}</td></tr>\n"

    item += "</table>"

    clipboard_payload = parsed_parameters or json.dumps(
        clipboard_metadata if clipboard_metadata is not None else {k: v for _, k, v in metadata},
        indent=2,
    )
    js_txt = urllib.parse.quote(clipboard_payload, safe='')
    item += f"</br><button onclick=\"to_clipboard(this, '{js_txt}')\">Copy to Clipboard</button>"

    item += "</td>"
    item += "</tr></table></div>\n\n"

    middle_part = middle_part + item

    with open(html_name, 'w', encoding='utf-8') as f:
        f.write(begin_part + middle_part + end_part)

    print(f'Image generated with private log at: {html_name}')

    with _log_cache_lock:
        log_cache.pop(html_name, None)
        log_cache[html_name] = middle_part
        while len(log_cache) > 100:
            log_cache.pop(next(iter(log_cache)))

    return local_temp_filename
