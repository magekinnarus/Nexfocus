import os
import re
import json
import itertools

from modules.extra_utils import get_files_from_folder
from random import Random

# cannot use modules.config - validators causing circular imports
prompt_presets_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../prompt_presets/'))


def normalize_key(k):
    k = k.replace('-', ' ')
    words = k.split(' ')
    words = [w[:1].upper() + w[1:].lower() for w in words]
    k = ' '.join(words)
    k = k.replace('3d', '3D')
    k = k.replace('Sai', 'SAI')
    k = k.replace('Mre', 'MRE')
    k = k.replace('(s', '(S')
    return k


prompt_presets = {}
prompt_preset_files = get_files_from_folder(prompt_presets_path, ['.json'])

for x in ['prompt_presets_fooocus.json',
          'prompt_presets_sai.json',
          'prompt_presets_mre.json',
          'prompt_presets_twri.json',
          'prompt_presets_diva.json',
          'prompt_presets_marc_k3nt3l.json']:
    if x in prompt_preset_files:
        prompt_preset_files.remove(x)
        prompt_preset_files.append(x)

for prompt_preset_file in prompt_preset_files:
    try:
        with open(os.path.join(prompt_presets_path, prompt_preset_file), encoding='utf-8') as f:
            for entry in json.load(f):
                name = normalize_key(entry['name'])
                prompt = entry['prompt'] if 'prompt' in entry else ''
                negative_prompt = entry['negative_prompt'] if 'negative_prompt' in entry else ''
                prompt_presets[name] = (prompt, negative_prompt)
    except Exception as e:
        print(str(e))
        print(f'Failed to load prompt preset file {prompt_preset_file}')

prompt_preset_keys = list(prompt_presets.keys())
random_prompt_preset_name = 'Random Preset'
legal_prompt_preset_names = [random_prompt_preset_name] + prompt_preset_keys


def get_random_prompt_preset(rng: Random) -> str:
    return rng.choice(list(prompt_presets.items()))[0]


def apply_prompt_preset(prompt_preset, positive):
    p, n = prompt_presets[prompt_preset]
    return p.replace('{prompt}', positive).splitlines(), n.splitlines(), '{prompt}' in p


_ARRAY_PATTERN = re.compile(r'\[\[((?:(?!\[\[).)*?)\]\]')


def _split_array_choices(inner):
    parts = inner.split('|') if '|' in inner else inner.split(',')
    return [part.strip() for part in parts]


def _pick_sentinel(text):
    for code in range(0xE000, 0xF8FF):
        ch = chr(code)
        if ch not in text:
            return ch
    return '\x00'


def _strip_sentinel(text, s):
    """Remove blank-choice markers and their redundant separators from one line."""
    es = re.escape(s)
    text = re.sub(rf'{es}(?:[ \t]*{es})+', s, text)
    previous = None
    while previous != text and s in text:
        previous = text
        text = re.sub(rf'[ \t]*,[ \t]*{es}[ \t]*(?=[,)\]])', '', text, count=1)
        text = re.sub(rf'^[ \t]*{es}[ \t]*,[ \t]*', '', text, count=1)
        text = re.sub(rf'([(\[])[ \t]*{es}[ \t]*,[ \t]*', r'\1', text, count=1)
        text = re.sub(rf'[ \t]*,[ \t]*{es}[ \t]*$', '', text, count=1)
        text = re.sub(rf'^[ \t]*{es}[ \t]*$', '', text, count=1)
        text = re.sub(rf'{es}(?:[ \t]*{es})+', s, text)
    while s in text:
        k = text.index(s)
        left = text[:k]
        right = text[k + 1:]
        spaced = left[-1:] in (' ', '\t') or right[:1] in (' ', '\t')
        left = left.rstrip(' \t')
        right = right.lstrip(' \t')
        if not left or not right or right[0] in ',)]:' or left[-1] in '([':
            joiner = ''
        else:
            joiner = ' ' if spaced else ''
        text = left + joiner + right
    return text


def _expand_texts(texts):
    """Expand [[...]] arrays across several texts; first array changes fastest."""
    texts = list(texts)
    spans = [list(_ARRAY_PATTERN.finditer(t)) for t in texts]
    if not any(spans):
        return [tuple(texts)]

    all_matches = [(ti, m) for ti, ms in enumerate(spans) for m in ms]
    choices = [_split_array_choices(m.group(1)) for _, m in all_matches]
    sentinels = [_pick_sentinel(t) if ms else '' for t, ms in zip(texts, spans)]

    results = []
    for combo in itertools.product(*reversed(choices)):
        combo = combo[::-1]
        out = []
        k = 0
        for ti, text in enumerate(texts):
            ms = spans[ti]
            if not ms:
                out.append(text)
                continue
            s = sentinels[ti]
            pieces = []
            pos = 0
            prev_end = None
            prev_choice = None
            for m in ms:
                choice = combo[k]
                k += 1
                pieces.append(text[pos:m.start()])
                if prev_end == m.start() and prev_choice and choice and not choice.startswith(','):
                    pieces.append(' ')
                pieces.append(choice if choice else s)
                pos = m.end()
                # Keep the last nonblank choice across contiguous blank arrays
                # so the next surviving array still receives its word separator.
                prev_choice = choice or (prev_choice if prev_end == m.start() else None)
                prev_end = m.end()
            pieces.append(text[pos:])
            lines = ''.join(pieces).replace('\r\n', '\n').split('\n')
            kept = []
            for line in lines:
                if s in line:
                    line = _strip_sentinel(line, s)
                    if not line.strip():
                        continue
                kept.append(line)
            out.append('\n'.join(kept))
        results.append(tuple(out))
    return results


def expand_prompt_arrays(text):
    """Expand [[a | b]] / [[a, b]] arrays in one prompt; unchanged without arrays."""
    text = str(text or '')
    return [r[0] for r in _expand_texts([text])]


def expand_prompt_variants(prompt, negative_prompt=''):
    """Paired expansion: positive arrays first, then negative; first array fastest."""
    prompt = str(prompt or '')
    negative_prompt = str(negative_prompt or '')
    return _expand_texts([prompt, negative_prompt])
