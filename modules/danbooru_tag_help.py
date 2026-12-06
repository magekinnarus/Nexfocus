"""Danbooru tag help: local SQLite+FTS5 tag store, direct-from-upstream downloader and query engine.

Pure rule-based (no LLM), standard library plus ``requests`` only. The upstream CSV files are
downloaded by the user on demand into ``<data_dir>/raw`` and compiled into a single
``<data_dir>/danbooru_tags.sqlite``. Nothing here is ever committed or redistributed.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Iterable

SCHEMA_VERSION = '1'
DB_NAME = 'danbooru_tags.sqlite'

TAG_DATA_SOURCES = [
    {
        'repo': 'deepghs/danbooru_wikis_full',
        'license': 'MIT (declared)',
        'note': 'Community Danbooru wiki content; downloaded directly by the user, never redistributed.',
        'files': [
            {'name': 'tags.csv', 'size_mb': 116},
            {'name': 'tag_aliases.csv', 'size_mb': 4},
            {'name': 'tag_implications.csv', 'size_mb': 3},
            {'name': 'wiki_pages.csv', 'size_mb': 66},
        ],
        'url_template': 'https://huggingface.co/datasets/deepghs/danbooru_wikis_full/resolve/main/{name}',
    },
    {
        'repo': 'newtextdoc1111/danbooru-tag-csv',
        'license': 'MIT (declared in README)',
        'note': 'Tag co-occurrence counts.',
        'files': [{'name': 'danbooru_tags_cooccurrence.csv', 'size_mb': 99}],
        'url_template': 'https://huggingface.co/datasets/newtextdoc1111/danbooru-tag-csv/resolve/main/{name}',
    },
]


def _download_items() -> list[dict]:
    items = []
    for source in TAG_DATA_SOURCES:
        for f in source['files']:
            items.append({
                'name': f['name'],
                'size_mb': f['size_mb'],
                'url': source['url_template'].format(name=f['name']),
            })
    return items


RAW_FILE_NAMES = [item['name'] for item in _download_items()]

CATEGORY_NAMES = {0: 'general', 1: 'artist', 3: 'copyright', 4: 'character', 5: 'meta'}

FEATURED_GROUPS = [
    'tag_group:image_composition', 'tag_group:posture', 'tag_group:hands', 'tag_group:gestures',
    'tag_group:lighting', 'tag_group:focus_tags', 'tag_group:attire',
]

COOC_GENERAL_KEEP = 60
COOC_OTHER_KEEP = 20
COOC_MIN_COUNT = 10
COMMON_TAG_POST_COUNT = 2_000_000

STOP_WORDS = frozenset({'a', 'an', 'the', 'of', 'with', 'and', 'or', 'to', 'for', 'is', 'at', 'by', 'from', 'not'})
SHORT_OK_TOKENS = frozenset({'up', 'in', 'on'})

_HEADING_RE = re.compile(r'^(h[1-6])(?:#[^\s.]+)?\.\s*(.*)$')
_BULLET_RE = re.compile(r'^(\*+)\s*(.*)$')
_LINK_RE = re.compile(r'\[\[([^\]\n]+?)\]\]')
_TN_RE = re.compile(r'\[tn\].*?\[/tn\]', re.IGNORECASE | re.DOTALL)
_TOKEN_RE = re.compile(r'[a-z0-9][a-z0-9\-]*')


def category_name(category: int | None) -> str:
    return CATEGORY_NAMES.get(category, 'unknown')


def normalize_tag_key(text: str | None) -> str:
    return re.sub(r'\s+', '_', str(text or '').strip().lower())


def _link_target_key(raw: str) -> str:
    target = raw.split('|', 1)[0].split('#', 1)[0]
    return normalize_tag_key(target)


def _link_label(raw: str) -> str:
    target, _, label = raw.partition('|')
    return (label or target).strip()


def dtext_to_plain(body: str) -> str:
    """Reduce Danbooru DText to readable plain text for excerpts and full-text indexing."""
    text = body or ''
    text = _TN_RE.sub(' ', text)
    text = re.sub(r'\[/?(?:expand|b|i|u|s|tn|quote|code|spoiler|nodtext|table|thead|tbody|tr|th|td|section|color)(?:=[^\]]*)?\]', ' ', text, flags=re.IGNORECASE)
    def plain_link(match):
        target, _, label = match.group(1).partition('|')
        return (target.split('#', 1)[0] + ' ' + label).replace('_', ' ')

    text = _LINK_RE.sub(plain_link, text)
    text = re.sub(r'"([^"\n]+)":\[?https?://\S+?\]?(?=\s|$)', r'\1', text)
    text = re.sub(r'"([^"\n]+)":/\S+', r'\1', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\b(?:post|topic|pool|comment|forum|user|artist|issue) #\d+', ' ', text, flags=re.IGNORECASE)
    lines = []
    for line in text.splitlines():
        line = re.sub(r'^h[1-6](?:#[^\s.]+)?\.\s*', '', line.strip())
        line = re.sub(r'^\*+\s*', '', line)
        lines.append(line)
    text = ' '.join(lines)
    return re.sub(r'\s+', ' ', text).strip()


def extract_see_also(body: str) -> list[str]:
    keys: list[str] = []
    in_section = False
    for raw_line in (body or '').splitlines():
        line = raw_line.strip()
        m = _HEADING_RE.match(line)
        if m:
            in_section = m.group(2).strip().lower().startswith('see also')
            continue
        if in_section:
            for link in _LINK_RE.findall(line):
                key = _link_target_key(link)
                if key and key not in keys:
                    keys.append(key)
    return keys


def _clean_note(text: str) -> str:
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.strip(' \t:;-–—,.')
    if text.startswith('(') and text.endswith(')'):
        text = text[1:-1].strip()
    return text[:140]


def parse_tag_group(body: str, resolve: Callable[[str], dict | None]) -> list[dict]:
    """Parse a ``tag_group:*`` DText page into ``[{title, level, items:[...]}]``."""
    sections: list[dict] = []
    current: dict | None = None
    skipping = False
    for raw_line in (body or '').splitlines():
        line = _TN_RE.sub(' ', raw_line).strip()
        m = _HEADING_RE.match(line)
        if m:
            title = _clean_note(_LINK_RE.sub(lambda mm: _link_label(mm.group(1)), m.group(2))) or 'Untitled'
            skipping = title.lower().startswith(('see also', 'external link', 'external'))
            current = None if skipping else {'title': title, 'level': int(m.group(1)[1]), 'items': []}
            if current is not None:
                sections.append(current)
            continue
        b = _BULLET_RE.match(line)
        if not b or skipping:
            continue
        depth = len(b.group(1))
        content = b.group(2)
        links = _LINK_RE.findall(content)
        if not links:
            continue
        note = _clean_note(_LINK_RE.sub(' ', content))
        if current is None:
            current = {'title': 'General', 'level': 0, 'items': []}
            sections.append(current)
        for link in links:
            key = _link_target_key(link)
            info = resolve(key)
            if info is None:
                continue
            item = dict(info)
            item['depth'] = depth
            item['note'] = note
            current['items'].append(item)
    return [s for s in sections if s['items']]


# --------------------------------------------------------------------------- download


def default_download_fn(url: str, dest: str | os.PathLike, progress_cb: Callable[[int, int], None] | None = None) -> None:
    import requests

    with requests.get(url, stream=True, timeout=(15, 60), headers={'User-Agent': 'Nexfocus-tag-help'}) as response:
        response.raise_for_status()
        total = int(response.headers.get('Content-Length') or 0)
        done = 0
        with open(dest, 'wb') as handle:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if progress_cb is not None:
                    progress_cb(done, total)


# --------------------------------------------------------------------------- store


class DanbooruTagHelpStore:
    def __init__(self, data_dir: str | os.PathLike, download_fn: Callable | None = None):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.db_path = self.data_dir / DB_NAME
        self._download_fn = download_fn or default_download_fn
        self._state_lock = threading.Lock()
        self._qlock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._state = 'idle'  # idle -> downloading -> building -> ready | error
        self._progress = 0.0
        self._message = ''
        self._error = ''
        self._thread: threading.Thread | None = None

    # ---- status

    def _db_valid(self) -> bool:
        if not self.db_path.is_file():
            return False
        try:
            conn = sqlite3.connect(f'{self.db_path.as_uri()}?mode=ro', uri=True)
            try:
                row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
                return bool(row) and row[0] == SCHEMA_VERSION
            finally:
                conn.close()
        except sqlite3.Error:
            return False

    def is_ready(self) -> bool:
        with self._state_lock:
            if self._state == 'error':
                return False
            if self._state in ('downloading', 'building'):
                return False
            if self._state == 'ready':
                return True
        if self._db_valid():
            with self._state_lock:
                if self._state not in ('downloading', 'building'):
                    self._state = 'ready'
                    self._progress = 1.0
                    self._error = ''
            return True
        return False

    def stats(self) -> dict:
        if not self.is_ready():
            return {}
        with self._qlock:
            rows = self._get_conn().execute("SELECT key, value FROM meta WHERE key LIKE 'count_%' OR key='built_at'").fetchall()
        out: dict[str, Any] = {}
        for key, value in rows:
            if key.startswith('count_'):
                out[key[6:]] = int(value)
            else:
                out[key] = value
        return out

    def status(self) -> dict:
        ready = self.is_ready()
        with self._state_lock:
            state = self._state
            progress = self._progress
            message = self._message
            error = self._error
        if ready:
            state, progress, message = 'ready', 1.0, 'Tag index ready'
        elif state == 'idle':
            state = 'not_installed'
        size_mb = round(self.db_path.stat().st_size / (1024 * 1024), 1) if self.db_path.is_file() else 0.0
        return {
            'state': state,
            'ready': ready,
            'progress': round(progress, 4),
            'message': message,
            'db_path': str(self.db_path),
            'db_size_mb': size_mb,
            'stats': self.stats() if ready else {},
            'sources': [
                {'repo': s['repo'], 'license': s['license'], 'note': s['note'], 'files': [f['name'] for f in s['files']]}
                for s in TAG_DATA_SOURCES
            ],
            'download_mb': sum(item['size_mb'] for item in _download_items()),
            'error': error,
        }

    def _set(self, **kwargs):
        with self._state_lock:
            for key, value in kwargs.items():
                setattr(self, f'_{key}', value)

    # ---- connection

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(f'{self.db_path.as_uri()}?mode=ro', uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self):
        with self._qlock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    # ---- download + build

    def start_download_and_build(self, force: bool = False, cleanup_raw: bool = True) -> str:
        with self._state_lock:
            if self._state in ('downloading', 'building'):
                return 'already_running'
        if not force and self.is_ready():
            return 'ready'
        with self._state_lock:
            if self._state in ('downloading', 'building'):
                return 'already_running'
            self._state = 'downloading'
            self._progress = 0.0
            self._message = 'Starting download'
            self._error = ''
            thread = threading.Thread(target=self._worker, args=(force, cleanup_raw), name='danbooru-tag-build', daemon=True)
            self._thread = thread
        thread.start()
        return 'started'

    def wait(self, timeout: float | None = None):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _worker(self, force: bool, cleanup_raw: bool):
        try:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            items = _download_items()
            total_mb = float(sum(item['size_mb'] for item in items)) or 1.0
            done_mb = 0.0
            for item in items:
                dest = self.raw_dir / item['name']
                if force and dest.is_file():
                    dest.unlink()
                if dest.is_file() and dest.stat().st_size > 0:
                    done_mb += item['size_mb']
                    self._set(progress=0.55 * done_mb / total_mb, message=f"Using downloaded {item['name']}")
                    continue
                partial = self.raw_dir / (item['name'] + '.partial')
                base = done_mb

                def cb(done, total, _item=item, _base=base):
                    frac = (done / total) if total else 0.0
                    mb = _base + _item['size_mb'] * min(frac, 1.0)
                    self._set(progress=0.55 * mb / total_mb, message=f"Downloading {_item['name']} ({done / 1048576:.0f} MB)")

                self._set(message=f"Downloading {item['name']}")
                self._download_fn(item['url'], str(partial), cb)
                os.replace(partial, dest)
                done_mb += item['size_mb']
            self._set(state='building', progress=0.55, message='Building tag index')
            self.build_from_raw_dir(
                self.raw_dir,
                cleanup_raw=cleanup_raw,
                progress_cb=lambda frac, msg: self._set(progress=0.55 + 0.43 * frac, message=msg),
            )
            self._set(state='ready', progress=1.0, message='Index built', error='')
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI
            self._set(state='error', message='Download or build failed', error=f'{type(exc).__name__}: {exc}')

    def build_from_raw_dir(self, raw_dir: str | os.PathLike, cleanup_raw: bool = False,
                           progress_cb: Callable[[float, str], None] | None = None) -> dict:
        raw = Path(raw_dir)
        missing = [name for name in RAW_FILE_NAMES if not (raw / name).is_file()]
        if missing:
            raise FileNotFoundError(f'Missing raw files in {raw}: {", ".join(missing)}')
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.data_dir / (DB_NAME + '.tmp')
        scratch_path = self.data_dir / (DB_NAME + '.scratch')
        for p in (tmp_path, scratch_path):
            if p.exists():
                p.unlink()
        try:
            counts = _build_database(raw, tmp_path, scratch_path, progress_cb or (lambda f, m: None))
            with self._qlock:
                self.close()
                os.replace(tmp_path, self.db_path)
        finally:
            for p in (tmp_path, scratch_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        if cleanup_raw:
            shutil.rmtree(raw, ignore_errors=True)
        self._set(state='ready', progress=1.0, error='')
        return counts

    # ---- helpers

    def _tag_row_dict(self, row, **extra) -> dict:
        d = {
            'tag': row['name'],
            'display_tag': row['display_name'],
            'category': row['category'],
            'category_name': category_name(row['category']),
            'post_count': row['post_count'],
        }
        d.update(extra)
        return d

    def _resolve_tag(self, conn, key: str):
        """Resolve a normalized key to ``(tag_row, matched_alias_display|None)`` via tags then aliases."""
        row = conn.execute('SELECT * FROM tags WHERE name=?', (key,)).fetchone()
        if row is not None:
            return row, None
        arow = conn.execute(
            'SELECT t.*, a.antecedent_display AS alias_display FROM aliases a JOIN tags t ON t.id=a.consequent_id WHERE a.antecedent=?',
            (key,)).fetchone()
        if arow is not None:
            return arow, arow['alias_display']
        return None, None

    # ---- A. autocomplete

    def autocomplete(self, prefix: str, limit: int = 25) -> list[dict]:
        norm = normalize_tag_key(prefix)
        if len(norm) < 2 or not self.is_ready():
            return []
        upper = norm[:-1] + chr(ord(norm[-1]) + 1)
        fetch = max(limit, 1) * 2
        with self._qlock:
            conn = self._get_conn()
            direct = conn.execute(
                'SELECT * FROM tags WHERE name>=? AND name<? ORDER BY (name=?) DESC, post_count DESC LIMIT ?', (norm, upper, norm, fetch)).fetchall()
            via_alias = conn.execute(
                'SELECT t.*, a.antecedent AS alias_key, a.antecedent_display AS alias_display FROM aliases a '
                'JOIN tags t ON t.id=a.consequent_id WHERE a.antecedent>=? AND a.antecedent<? '
                'ORDER BY (a.antecedent=?) DESC, t.post_count DESC LIMIT ?', (norm, upper, norm, fetch)).fetchall()
        merged: dict[int, dict] = {}
        for row in direct:
            merged[row['id']] = {'row': row, 'alias': None, 'exact_c': row['name'] == norm, 'exact_a': False}
        for row in via_alias:
            entry = merged.get(row['id'])
            exact_a = row['alias_key'] == norm
            if entry is None:
                merged[row['id']] = {'row': row, 'alias': row['alias_display'], 'exact_c': False, 'exact_a': exact_a}
            elif entry['alias'] is None:
                entry['exact_a'] = entry['exact_a'] or exact_a
        ordered = sorted(
            merged.values(),
            key=lambda e: (not e['exact_c'], not e['exact_a'], -e['row']['post_count'], e['row']['name']))
        return [self._tag_row_dict(e['row'], matched_alias=e['alias']) for e in ordered[:limit]]

    # ---- B. related search

    def search_related(self, query: str, anchor_tag: str | None = None, limit: int = 30) -> dict:
        tokens: list[str] = []
        for tok in _TOKEN_RE.findall(str(query or '').lower()):
            if tok not in tokens:
                tokens.append(tok)
        result = {
            'query': str(query or ''), 'tokens': tokens, 'tag_matches': [], 'wiki_matches': [],
            'cooccurrence': [], 'anchors': [], 'matching_groups': [], 'implications': [],
        }
        if not tokens or not self.is_ready():
            return result
        with self._qlock:
            conn = self._get_conn()
            tag_matches = self._tag_matches(conn, tokens, limit)
            wiki_matches = self._wiki_matches(conn, tokens, str(query).lower(), min(limit, 20))
            anchors = self._pick_anchors(conn, anchor_tag, tag_matches, wiki_matches)
            cooc = self._cooccurrence(conn, anchors, limit)
            groups = self._matching_groups(conn, tokens, tag_matches, wiki_matches, cooc, anchors)
            implications = self._anchor_implications(conn, anchors)
        result.update({
            'tag_matches': tag_matches[:limit], 'wiki_matches': wiki_matches, 'cooccurrence': cooc,
            'anchors': [{'tag': a['tag'], 'display_tag': a['display_tag']} for a in anchors],
            'matching_groups': groups, 'implications': implications,
        })
        return result

    def _tag_matches(self, conn, tokens: list[str], limit: int) -> list[dict]:
        found: dict[int, dict] = {}

        def add(row, kind, score, alias=None, matched=None):
            prev = found.get(row['id'])
            if prev is not None and prev['_score'] >= score:
                return
            found[row['id']] = {
                **self._tag_row_dict(row, match_kind=kind, matched_alias=alias, matched_tokens=matched or []),
                '_score': score, '_ratio': 1.0,
            }

        n = len(tokens)
        full = '_'.join(tokens)
        row, alias = self._resolve_tag(conn, full)
        if row is not None:
            add(row, 'alias' if alias else 'exact', 100 if not alias else 95, alias, tokens)
        for length in range(min(4, n), 1, -1):
            if length == n:
                continue
            for start in range(0, n - length + 1):
                key = '_'.join(tokens[start:start + length])
                row, alias = self._resolve_tag(conn, key)
                if row is not None:
                    add(row, 'phrase_alias' if alias else 'phrase', (80 if not alias else 76) + length, alias, tokens[start:start + length])
        meaningful = [t for t in tokens if t not in STOP_WORDS and (len(t) >= 3 or t in SHORT_OK_TOKENS)]
        token_set = set(meaningful)
        if meaningful:
            for tok in meaningful:
                fts = '"' + tok + '"'
                cand = conn.execute(
                    'SELECT t.*, NULL AS alias_display FROM tags_fts f JOIN tags t ON t.id=f.rowid '
                    'WHERE tags_fts MATCH ? ORDER BY t.post_count DESC LIMIT 300', (fts,)).fetchall()
                cand += conn.execute(
                    'SELECT t.*, a.antecedent_display AS alias_display FROM aliases_fts f JOIN aliases a ON a.rowid=f.rowid '
                    'JOIN tags t ON t.id=a.consequent_id WHERE aliases_fts MATCH ? ORDER BY t.post_count DESC LIMIT 150', (fts,)).fetchall()
                for row in cand:
                    if row['id'] in found and found[row['id']]['_score'] >= 70:
                        continue
                    shown = row['alias_display'] or row['display_name']
                    words = set(re.split(r'[\s_\-]+', shown.lower()))
                    matched = [t for t in meaningful if t in words]
                    if not matched:
                        continue
                    ratio = len(matched) / max(len(words), 1)
                    score = len(matched) * 10 + ratio * 5 + (1.5 if row['category'] == 0 else 0)
                    prev = found.get(row['id'])
                    if prev is not None and prev['_score'] >= score:
                        continue
                    found[row['id']] = {
                        **self._tag_row_dict(row, match_kind='alias_token' if row['alias_display'] else 'token',
                                             matched_alias=row['alias_display'], matched_tokens=matched),
                        '_score': score, '_ratio': ratio,
                    }
        items = sorted(found.values(), key=lambda d: (-d['_score'], -(d['category'] == 0), -d['post_count'], d['tag']))
        out = []
        for d in items[:max(limit, 1)]:
            d = dict(d)
            d.pop('_ratio', None)
            d.pop('_score', None)
            out.append(d)
        return out

    @staticmethod
    def _fts_query(tokens: Iterable[str], op: str) -> str:
        return f' {op} '.join('"' + t.replace('"', '') + '"' for t in tokens)

    def _wiki_matches(self, conn, tokens: list[str], query_lower: str, limit: int) -> list[dict]:
        content = [t for t in tokens if t not in STOP_WORDS] or tokens
        if not content:
            return []
        sql = (
            'SELECT w.id AS wid, w.plain_body, w.other_names, t.*, bm25(wikis_fts, 6.0, 4.0, 3.0, 1.0) AS rank '
            'FROM wikis_fts f JOIN wikis w ON w.id=f.rowid JOIN tags t ON t.id=w.tag_id '
            'WHERE wikis_fts MATCH ? AND w.is_tag_group=0 ORDER BY rank LIMIT 80')
        rows: dict[int, Any] = {}
        for op in ('AND', 'OR'):
            if op == 'OR' and len(rows) >= limit:
                break
            if op == 'OR' and len(content) < 2:
                break
            for row in conn.execute(sql, (self._fts_query(content, op),)).fetchall():
                rows.setdefault(row['id'], row)
        phrase = ' '.join(tokens)
        scored = []
        for row in rows.values():
            score = -row['rank'] + 0.4 * math.log1p(row['post_count'])
            plain = re.sub(r'[\s\-_]+', ' ', row['plain_body'].lower())
            names = re.sub(r'[\s\-_]+', ' ', (row['other_names'] or '').lower())
            phrase_hit = len(tokens) > 1 and (phrase in plain or phrase in names)
            if phrase_hit:
                score += 12.0
            scored.append((score, phrase_hit, row))
        scored.sort(key=lambda p: (-p[0], p[2]['name']))
        out = []
        for score, phrase_hit, row in scored[:limit]:
            out.append(self._tag_row_dict(row, snippet=_make_snippet(row['plain_body'], content), phrase_match=phrase_hit))
        return out

    def _pick_anchors(self, conn, anchor_tag, tag_matches, wiki_matches) -> list[dict]:
        if anchor_tag:
            row, _alias = self._resolve_tag(conn, normalize_tag_key(anchor_tag))
            return [self._tag_row_dict(row)] if row is not None else []
        anchors: list[dict] = []
        seen: set[str] = set()
        strong = [m for m in tag_matches if m['match_kind'] in ('exact', 'alias', 'phrase', 'phrase_alias')]
        if strong:
            pool = strong
        else:
            phrase_wiki = [m for m in wiki_matches if m.get('phrase_match')]
            general = [m for m in tag_matches if m['category'] == 0]
            best = max((len(m['matched_tokens']) for m in general), default=0)
            top_tokens = [m for m in general if len(m['matched_tokens']) == best] if best > 1 else []
            tag_names = {m['tag'] for m in tag_matches}
            confirmed = [m for m in wiki_matches if m['tag'] in tag_names and m['category'] == 0 and m['post_count'] >= 1000]
            pool = (phrase_wiki[:2] + top_tokens + confirmed)[:2] or general[:2]
        for m in pool:
            if m['tag'] in seen:
                continue
            seen.add(m['tag'])
            anchors.append({k: m[k] for k in ('tag', 'display_tag', 'category', 'category_name', 'post_count')})
            if len(anchors) >= 3:
                break
        return anchors

    def _cooccurrence(self, conn, anchors: list[dict], limit: int) -> list[dict]:
        if not anchors:
            return []
        anchor_names = {a['tag'] for a in anchors}
        best: dict[str, dict] = {}
        for a in anchors:
            rows = conn.execute(
                'SELECT t.*, c.cooc_count, c.cosine FROM cooccurrence c JOIN tags t ON t.id=c.related_id '
                'WHERE c.tag_id=(SELECT id FROM tags WHERE name=?) ORDER BY c.cosine DESC', (a['tag'],)).fetchall()
            for row in rows:
                if row['name'] in anchor_names:
                    continue
                prev = best.get(row['name'])
                if prev is None or row['cosine'] > prev['cosine']:
                    best[row['name']] = self._tag_row_dict(
                        row, cosine=round(row['cosine'], 4), cooc_count=row['cooc_count'],
                        from_anchor=a['tag'], from_anchor_display=a['display_tag'])
        def weight(d):  # very common tags (1girl, solo, ...) neighbour everything; rank them lower, not out
            return d['cosine'] * (0.3 if d['post_count'] >= COMMON_TAG_POST_COUNT else 1.0)

        general = sorted((d for d in best.values() if d['category'] == 0), key=lambda d: -weight(d))
        other = sorted((d for d in best.values() if d['category'] != 0), key=lambda d: -weight(d))
        merged = general[:limit]
        if len(merged) < limit:
            merged += other[:limit - len(merged)]
        return merged

    def _matching_groups(self, conn, tokens, tag_matches, wiki_matches, cooc, anchors) -> list[dict]:
        hit_names = {m['tag'] for m in tag_matches} | {m['tag'] for m in wiki_matches} | {a['tag'] for a in anchors}
        weights: dict[str, float] = {}
        if hit_names:
            ids = [r[0] for r in conn.execute(
                f"SELECT id FROM tags WHERE name IN ({','.join('?' * len(hit_names))})", tuple(hit_names)).fetchall()]
            anchor_names = {a['tag'] for a in anchors}
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                for r in conn.execute(
                        f"SELECT m.group_title, t.name FROM tag_group_members m JOIN tags t ON t.id=m.tag_id "
                        f"WHERE m.tag_id IN ({','.join('?' * len(chunk))})", chunk).fetchall():
                    weights[r['group_title']] = weights.get(r['group_title'], 0) + (3 if r['name'] in anchor_names else 1)
        for g in conn.execute('SELECT title, display_name FROM tag_groups').fetchall():
            words = set(re.split(r'[\s_]+', g['display_name'].lower()))
            overlap = len([t for t in tokens if t in words])
            if overlap:
                weights[g['title']] = weights.get(g['title'], 0) + 2 * overlap
        ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        out = []
        for title, weight in ranked:
            g = conn.execute('SELECT title, display_name, tag_count FROM tag_groups WHERE title=?', (title,)).fetchone()
            if g is not None:
                out.append({'title': g['title'], 'display_name': g['display_name'], 'tag_count': g['tag_count'], 'weight': weight})
        return out

    def _anchor_implications(self, conn, anchors) -> list[dict]:
        out = []
        for a in anchors:
            tid = conn.execute('SELECT id FROM tags WHERE name=?', (a['tag'],)).fetchone()
            if tid is None:
                continue
            implies = [r[0] for r in conn.execute(
                'SELECT t.display_name FROM implications i JOIN tags t ON t.id=i.consequent_id WHERE i.antecedent_id=? '
                'ORDER BY t.post_count DESC LIMIT 10', (tid[0],)).fetchall()]
            implied_by = [r[0] for r in conn.execute(
                'SELECT t.display_name FROM implications i JOIN tags t ON t.id=i.antecedent_id WHERE i.consequent_id=? '
                'ORDER BY t.post_count DESC LIMIT 10', (tid[0],)).fetchall()]
            if implies or implied_by:
                out.append({'tag': a['tag'], 'display_tag': a['display_tag'], 'implies': implies, 'implied_by': implied_by})
        return out

    # ---- C. detail

    def get_tag_detail(self, tag_name: str) -> dict | None:
        if not self.is_ready():
            return None
        key = normalize_tag_key(tag_name)
        with self._qlock:
            conn = self._get_conn()
            row, _alias = self._resolve_tag(conn, key)
            if row is None:
                return None
            tid = row['id']
            detail = self._tag_row_dict(row)
            detail['aliases'] = [r[0] for r in conn.execute(
                'SELECT antecedent_display FROM aliases WHERE consequent_id=? ORDER BY antecedent LIMIT 60', (tid,)).fetchall()]
            w = conn.execute('SELECT * FROM wikis WHERE tag_id=?', (tid,)).fetchone()
            detail['wiki_body'] = w['body'] if w else ''
            detail['wiki_plain'] = w['plain_body'] if w else ''
            detail['other_names'] = json.loads(w['other_names'] or '[]') if w and (w['other_names'] or '').startswith('[') else []
            see_also_keys = json.loads(w['see_also_json']) if w else []
            link_keys: list[str] = []
            if w:
                for link in _LINK_RE.findall(w['body']):
                    k = _link_target_key(link)
                    if k and k not in link_keys:
                        link_keys.append(k)
            detail['wiki_links'] = self._resolve_keys(conn, link_keys[:60])
            detail['see_also'] = self._resolve_keys(conn, see_also_keys[:30])
            detail['implies'] = [self._tag_row_dict(r) for r in conn.execute(
                'SELECT t.* FROM implications i JOIN tags t ON t.id=i.consequent_id WHERE i.antecedent_id=? ORDER BY t.post_count DESC LIMIT 40', (tid,)).fetchall()]
            detail['implied_by'] = [self._tag_row_dict(r) for r in conn.execute(
                'SELECT t.* FROM implications i JOIN tags t ON t.id=i.antecedent_id WHERE i.consequent_id=? ORDER BY t.post_count DESC LIMIT 40', (tid,)).fetchall()]
            detail['cooccurrence'] = [
                self._tag_row_dict(r, cosine=round(r['cosine'], 4), cooc_count=r['cooc_count'])
                for r in conn.execute(
                    'SELECT t.*, c.cooc_count, c.cosine FROM cooccurrence c JOIN tags t ON t.id=c.related_id '
                    'WHERE c.tag_id=? ORDER BY c.cosine DESC LIMIT 25', (tid,)).fetchall()]
            detail['tag_groups'] = [
                {'title': r['title'], 'display_name': r['display_name'], 'section': r['section_title']}
                for r in conn.execute(
                    'SELECT g.title, g.display_name, m.section_title FROM tag_group_members m JOIN tag_groups g ON g.title=m.group_title '
                    'WHERE m.tag_id=? ORDER BY g.display_name', (tid,)).fetchall()]
        detail['danbooru_url'] = 'https://danbooru.donmai.us/wiki_pages/' + urllib.parse.quote(detail['tag'], safe='')
        return detail

    def _resolve_keys(self, conn, keys: list[str]) -> list[dict]:
        out, seen = [], set()
        for k in keys:
            row, _a = self._resolve_tag(conn, k)
            if row is not None and row['name'] not in seen:
                seen.add(row['name'])
                out.append(self._tag_row_dict(row))
        return out

    # ---- D. tag groups

    def list_tag_groups(self, filter_q: str | None = None) -> list[dict]:
        if not self.is_ready():
            return []
        q = (filter_q or '').strip().lower().replace('_', ' ')
        with self._qlock:
            rows = self._get_conn().execute('SELECT title, display_name, tag_count FROM tag_groups').fetchall()
        groups = [{'title': r['title'], 'display_name': r['display_name'], 'tag_count': r['tag_count'],
                   'featured': r['title'] in FEATURED_GROUPS} for r in rows]
        if q:
            groups = [g for g in groups if q in g['display_name'].lower() or q in g['title'].replace('_', ' ')]
        order = {t: i for i, t in enumerate(FEATURED_GROUPS)}
        groups.sort(key=lambda g: (order.get(g['title'], 999), g['display_name'].lower()))
        return groups

    def get_tag_group(self, title: str) -> dict | None:
        if not self.is_ready():
            return None
        key = normalize_tag_key(title)
        if not key.startswith('tag_group:'):
            key = 'tag_group:' + key
        with self._qlock:
            row = self._get_conn().execute('SELECT * FROM tag_groups WHERE title=?', (key,)).fetchone()
        if row is None:
            return None
        return {
            'title': row['title'], 'display_name': row['display_name'],
            'danbooru_url': 'https://danbooru.donmai.us/wiki_pages/' + urllib.parse.quote(row['title'], safe=''),
            'tag_count': row['tag_count'], 'sections': json.loads(row['sections_json']),
        }


def _make_snippet(plain: str, tokens: list[str], width: int = 180) -> str:
    lower = plain.lower()
    pos = -1
    for t in tokens:
        p = lower.find(t)
        if p >= 0 and (pos < 0 or p < pos):
            pos = p
    if pos < 0:
        return plain[:width].strip()
    start = max(0, pos - width // 3)
    end = min(len(plain), start + width)
    snippet = plain[start:end].strip()
    return ('…' if start > 0 else '') + snippet + ('…' if end < len(plain) else '')


# --------------------------------------------------------------------------- builder

_SCHEMA = """
CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, display_name TEXT NOT NULL,
                   category INTEGER NOT NULL, post_count INTEGER NOT NULL, created_at REAL);
CREATE TABLE aliases (antecedent TEXT PRIMARY KEY, antecedent_display TEXT NOT NULL,
                      consequent_id INTEGER NOT NULL, consequent_name TEXT NOT NULL);
CREATE TABLE implications (antecedent_id INTEGER NOT NULL, consequent_id INTEGER NOT NULL,
                           PRIMARY KEY (antecedent_id, consequent_id));
CREATE TABLE wikis (id INTEGER PRIMARY KEY, title TEXT UNIQUE NOT NULL, display_title TEXT NOT NULL, tag_id INTEGER,
                    other_names TEXT NOT NULL, body TEXT NOT NULL, plain_body TEXT NOT NULL,
                    see_also_json TEXT NOT NULL, is_tag_group INTEGER NOT NULL);
CREATE TABLE tag_groups (title TEXT PRIMARY KEY, display_name TEXT NOT NULL, sections_json TEXT NOT NULL, tag_count INTEGER NOT NULL);
CREATE TABLE tag_group_members (group_title TEXT NOT NULL, tag_id INTEGER NOT NULL, section_title TEXT NOT NULL,
                                PRIMARY KEY (group_title, tag_id, section_title));
CREATE TABLE cooccurrence (tag_id INTEGER NOT NULL, related_id INTEGER NOT NULL, cooc_count INTEGER NOT NULL,
                           cosine REAL NOT NULL, PRIMARY KEY (tag_id, related_id));
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _read_csv(path: Path):
    with open(path, 'r', encoding='utf-8', errors='replace', newline='') as handle:
        yield from csv.DictReader(handle)


def _truthy(value) -> bool:
    return str(value).strip().lower() in ('true', '1', 't', 'yes')


def _batched(iterable, size):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _build_database(raw: Path, db_path: Path, scratch_path: Path, progress) -> dict:
    csv.field_size_limit(10 * 1024 * 1024)
    started = time.time()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('PRAGMA journal_mode=OFF')
        conn.execute('PRAGMA synchronous=OFF')
        conn.executescript(_SCHEMA)

        # ---- tags
        progress(0.0, 'Indexing tags')
        by_name: dict[str, tuple[int, int, int]] = {}
        rows = []
        for r in _read_csv(raw / 'tags.csv'):
            try:
                tid, pc, cat = int(r['id']), int(float(r['post_count'])), int(float(r['category']))
            except (ValueError, KeyError, TypeError):
                continue
            name = (r.get('name') or '').strip()
            if not name or _truthy(r.get('is_deprecated', '')):
                continue
            if not ((cat in (0, 5) and pc >= 1) or pc >= 10):
                continue
            by_name[name] = (tid, pc, cat)
            rows.append((tid, name, name.replace('_', ' '), cat, pc, None))
        for batch in _batched(rows, 50000):
            conn.executemany('INSERT OR IGNORE INTO tags VALUES (?,?,?,?,?,?)', batch)
        conn.execute('CREATE INDEX idx_tags_post_count ON tags(post_count DESC)')
        conn.execute('CREATE INDEX idx_tags_cat_count ON tags(category, post_count DESC)')
        conn.execute("CREATE VIRTUAL TABLE tags_fts USING fts5(display_name, content='tags', content_rowid='id', tokenize='unicode61')")
        conn.execute("INSERT INTO tags_fts(rowid, display_name) SELECT id, display_name FROM tags")
        id_by_name = {n: v[0] for n, v in by_name.items()}
        del rows

        # ---- aliases
        progress(0.12, 'Indexing aliases')
        alias_rows = []
        seen_alias: set[str] = set()
        for r in _read_csv(raw / 'tag_aliases.csv'):
            if (r.get('status') or '').strip().lower() != 'active':
                continue
            ant = normalize_tag_key(r.get('antecedent_name'))
            con = (r.get('consequent_name') or '').strip()
            if not ant or ant in by_name or ant in seen_alias or con not in id_by_name:
                continue
            seen_alias.add(ant)
            alias_rows.append((ant, ant.replace('_', ' '), id_by_name[con], con))
        conn.executemany('INSERT INTO aliases VALUES (?,?,?,?)', alias_rows)
        conn.execute('CREATE INDEX idx_aliases_con ON aliases(consequent_id)')
        conn.execute("CREATE VIRTUAL TABLE aliases_fts USING fts5(antecedent_display, content='aliases', content_rowid='rowid', tokenize='unicode61')")
        conn.execute("INSERT INTO aliases_fts(rowid, antecedent_display) SELECT rowid, antecedent_display FROM aliases")
        del alias_rows

        # ---- implications
        impl_rows = set()
        for r in _read_csv(raw / 'tag_implications.csv'):
            if (r.get('status') or '').strip().lower() != 'active':
                continue
            a, c = id_by_name.get((r.get('antecedent_name') or '').strip()), id_by_name.get((r.get('consequent_name') or '').strip())
            if a is not None and c is not None and a != c:
                impl_rows.add((a, c))
        conn.executemany('INSERT INTO implications VALUES (?,?)', sorted(impl_rows))
        conn.execute('CREATE INDEX idx_impl_con ON implications(consequent_id)')

        # ---- wikis and tag groups
        progress(0.2, 'Indexing wiki pages')
        info_cache: dict[str, dict | None] = {}

        def resolve(key: str):
            if key in info_cache:
                return info_cache[key]
            hit = by_name.get(key)
            info = None
            if hit is None:
                arow = conn.execute('SELECT consequent_name FROM aliases WHERE antecedent=?', (key,)).fetchone()
                if arow is not None:
                    hit = by_name.get(arow[0])
                    key = arow[0]
            if hit is not None:
                info = {'tag': key, 'display_tag': key.replace('_', ' '), 'category': hit[2],
                        'category_name': category_name(hit[2]), 'post_count': hit[1], '_id': hit[0]}
            info_cache[key] = info
            return info

        wiki_batch = []
        groups = []
        wiki_id = 0
        for r in _read_csv(raw / 'wiki_pages.csv'):
            if _truthy(r.get('is_deleted', '')):
                continue
            title = (r.get('title') or '').strip()
            if not title:
                continue
            is_group = title.lower().startswith('tag_group:')
            tag_hit = by_name.get(title)
            if not is_group and tag_hit is None:
                continue
            title_key = title.lower() if is_group else title
            body = r.get('body') or ''
            other = (r.get('other_names') or '[]').strip()
            if not other.startswith('['):
                other = '[]'
            wiki_id += 1
            wiki_batch.append((
                wiki_id, title_key, title_key.replace('_', ' '), None if is_group else tag_hit[0], other, body,
                dtext_to_plain(body), json.dumps([k for k in extract_see_also(body) if k in by_name]), 1 if is_group else 0))
            if is_group:
                groups.append((title_key, body))
            if len(wiki_batch) >= 5000:
                conn.executemany('INSERT OR IGNORE INTO wikis VALUES (?,?,?,?,?,?,?,?,?)', wiki_batch)
                wiki_batch = []
        if wiki_batch:
            conn.executemany('INSERT OR IGNORE INTO wikis VALUES (?,?,?,?,?,?,?,?,?)', wiki_batch)
        conn.execute('CREATE INDEX idx_wikis_tag ON wikis(tag_id)')
        conn.execute("CREATE VIRTUAL TABLE wikis_fts USING fts5(title, display_title, other_names, plain_body, content='wikis', content_rowid='id', tokenize='unicode61')")
        conn.execute("INSERT INTO wikis_fts(rowid, title, display_title, other_names, plain_body) SELECT id, title, display_title, other_names, plain_body FROM wikis")

        progress(0.35, 'Parsing tag groups')
        member_rows = set()
        for title_key, body in groups:
            sections = parse_tag_group(body, resolve)
            tag_names = set()
            for section in sections:
                for item in section['items']:
                    tid = item.pop('_id')
                    tag_names.add(item['tag'])
                    member_rows.add((title_key, tid, section['title']))
            display = title_key.split(':', 1)[1].replace('_', ' ')
            display = display[:1].upper() + display[1:]
            conn.execute('INSERT OR REPLACE INTO tag_groups VALUES (?,?,?,?)',
                         (title_key, display, json.dumps(sections, ensure_ascii=False), len(tag_names)))
        conn.executemany('INSERT OR IGNORE INTO tag_group_members VALUES (?,?,?)', sorted(member_rows))
        conn.execute('CREATE INDEX idx_tgm_tag ON tag_group_members(tag_id)')
        conn.commit()

        # ---- co-occurrence (top-K per tag, selected via an on-disk scratch table to keep RAM modest)
        progress(0.42, 'Reading co-occurrence')
        conn.execute('ATTACH DATABASE ? AS scratch', (str(scratch_path),))
        conn.execute('PRAGMA scratch.journal_mode=OFF')
        conn.execute('PRAGMA scratch.synchronous=OFF')
        conn.execute('CREATE TABLE scratch.raw (tag_id INTEGER, related_id INTEGER, cnt INTEGER, cos REAL, gen INTEGER)')
        cat_by_id = {v[0]: v[2] for v in by_name.values()}
        pc_by_id = {v[0]: v[1] for v in by_name.values()}
        buffer = []
        with open(raw / 'danbooru_tags_cooccurrence.csv', 'r', encoding='utf-8', errors='replace', newline='') as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for row in reader:
                if len(row) < 3:
                    continue
                ia, ib = id_by_name.get(row[0].strip()), id_by_name.get(row[1].strip())
                if ia is None or ib is None or ia == ib:
                    continue
                try:
                    cnt = int(float(row[2]))
                except ValueError:
                    continue
                if cnt < COOC_MIN_COUNT:
                    continue
                if cnt > min(pc_by_id[ia], pc_by_id[ib]):
                    continue  # counts newer than the tag snapshot would inflate cosine
                cos = cnt / math.sqrt(pc_by_id[ia] * pc_by_id[ib])
                buffer.append((ia, ib, cnt, cos, 1 if cat_by_id[ib] == 0 else 0))
                buffer.append((ib, ia, cnt, cos, 1 if cat_by_id[ia] == 0 else 0))
                if len(buffer) >= 200000:
                    conn.executemany('INSERT INTO scratch.raw VALUES (?,?,?,?,?)', buffer)
                    buffer = []
        if buffer:
            conn.executemany('INSERT INTO scratch.raw VALUES (?,?,?,?,?)', buffer)
        del buffer
        conn.commit()
        progress(0.7, 'Selecting top co-occurring tags')
        conn.execute(
            'INSERT OR IGNORE INTO cooccurrence SELECT tag_id, related_id, cnt, cos FROM ('
            ' SELECT tag_id, related_id, cnt, cos, gen, ROW_NUMBER() OVER (PARTITION BY tag_id, gen ORDER BY cos DESC) AS rn FROM ('
            '  SELECT tag_id, related_id, MAX(cnt) AS cnt, MAX(cos) AS cos, MAX(gen) AS gen FROM scratch.raw GROUP BY tag_id, related_id)'
            ') WHERE rn <= CASE gen WHEN 1 THEN ? ELSE ? END', (COOC_GENERAL_KEEP, COOC_OTHER_KEEP))
        conn.commit()
        conn.execute('DETACH DATABASE scratch')
        conn.execute('CREATE INDEX idx_cooc_tag_cos ON cooccurrence(tag_id, cosine DESC)')

        # ---- meta
        progress(0.92, 'Finalizing')
        counts = {name: conn.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]
                  for name in ('tags', 'aliases', 'implications', 'wikis', 'tag_groups', 'cooccurrence')}
        meta = [('schema_version', SCHEMA_VERSION), ('built_at', time.strftime('%Y-%m-%d %H:%M:%S')),
                ('build_seconds', f'{time.time() - started:.1f}'),
                ('sources', json.dumps([s['repo'] for s in TAG_DATA_SOURCES]))]
        meta += [(f'count_{k}', str(v)) for k, v in counts.items()]
        conn.executemany('INSERT INTO meta VALUES (?,?)', meta)
        conn.commit()
        conn.execute('PRAGMA optimize')
        progress(1.0, 'Index built')
        return counts
    finally:
        conn.close()
