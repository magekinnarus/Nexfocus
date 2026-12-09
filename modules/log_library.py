"""Log library core: outputs-rooted log discovery and parsing, output-folder edit locks, and preview backfill.

Everything here takes ``outputs_root`` explicitly so it can be tested against a
temporary directory. The module is import-cheap: ``modules.config``,
``modules.async_worker`` and ``modules.private_logger`` are imported lazily
inside the default lock accessors only.

Parsing helpers are ported from the log tool at
``Nexfocus_support/workspace/tools/log_html_tool.py`` and stay compatible with
both chronological and legacy newest-first ``log.html`` files and custom
``.html`` logs.
"""

from __future__ import annotations

import ast
import html
import json
import os
import re
import shutil
import stat
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

from modules.image_previews import (
    IMAGE_EXTENSIONS,
    PREVIEW_EXTENSION,
    PREVIEW_SUBDIR,
    get_preview_path,
    is_preview_fresh,
    write_preview_for_image,
)

CHRONOLOGICAL_LOG_MARKER = "<!--nexfocus-log-order:chronological-->"
LOG_SPLIT_MARKER = "<!--fooocus-log-split-->"
LATEST_ANCHOR = '<div id="latest"></div>'
EXCLUDED_SUBDIR_NAMES = frozenset({"staging", PREVIEW_SUBDIR})

_IMAGE_CONTAINER_START_RE = re.compile(r'<div\b[^>]*\bclass=["\']image-container["\'][^>]*>')
_DIV_ID_RE = re.compile(r'<div\b[^>]*\bid=["\']([^"\']+)["\']')
_LINK_IMG_RE = re.compile(
    r'(<a\b[^>]*\bhref=)(["\'])([^"\']+)(\2[^>]*>\s*<img\b[^>]*\bsrc=)(["\'])([^"\']+)(\5)',
    re.DOTALL,
)
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")
_META_ROW_RE = re.compile(
    r"<tr>\s*<td\s+class=['\"]label['\"]>(.*?)</td>\s*<td\s+class=['\"]value['\"]>(.*?)</td>\s*</tr>",
    re.IGNORECASE | re.DOTALL,
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_BR_RE = re.compile(r"<br\s*/?>|</br>", re.IGNORECASE)
_RESOLUTION_RE = re.compile(r"(\d{2,6})\D+(\d{2,6})")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

CSS_STYLES = (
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

# Works for both Nexfocus 2-arg to_clipboard(this, '...') and older Fooocus 1-arg to_clipboard('...').
CLIPBOARD_JS = """<script>
        function to_clipboard(arg1, arg2) {
        const btn = (arg2 === undefined) ? null : arg1;
        const raw = (arg2 === undefined) ? arg1 : arg2;
        const txt = decodeURIComponent(raw);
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


# ---------------------------------------------------------------------------
# Outputs-root containment
# ---------------------------------------------------------------------------

def _norm(path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _is_inside_or_equal(base_cmp: str, target_cmp: str) -> bool:
    try:
        return os.path.commonpath([base_cmp, target_cmp]) == base_cmp
    except ValueError:  # different drives
        return False


def is_excluded_subdir_name(name: str) -> bool:
    return str(name or "").strip().lower() in EXCLUDED_SUBDIR_NAMES


def resolve_under_outputs_root(outputs_root, rel_path: str = "", *, allow_root: bool = False) -> Path:
    """Resolve ``rel_path`` (relative, or absolute but inside the root) to a real path inside ``outputs_root``.

    Raises ValueError on control characters, ``..`` escapes, outside absolute
    paths, and symlinks/junctions that lead out of the root.
    """
    raw = str(rel_path or "")
    if _CONTROL_CHARS_RE.search(raw):
        raise ValueError("Path must not contain null bytes or control characters.")
    root_real = os.path.realpath(str(outputs_root))
    cleaned = raw.strip()
    if not cleaned:
        if allow_root:
            return Path(root_real)
        raise ValueError("A path inside the outputs folder is required.")
    candidate = os.path.realpath(os.path.join(root_real, cleaned))  # absolute input replaces root_real
    root_cmp = os.path.normcase(root_real)
    cand_cmp = os.path.normcase(candidate)
    if not _is_inside_or_equal(root_cmp, cand_cmp):
        raise ValueError("Path must stay inside the outputs folder.")
    if cand_cmp == root_cmp and not allow_root:
        raise ValueError("Path must be inside the outputs folder, not the folder itself.")
    return Path(candidate)


def _rel_posix(root_real: str, path) -> str:
    return os.path.relpath(str(path), root_real).replace(os.sep, "/")


# ---------------------------------------------------------------------------
# Log parsing (ported from log_html_tool.py)
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    entry_id: str
    block_html: str
    source_dir: Path
    image_rel: str | None
    timestamp: str | None
    chrono_seq: int
    outputs_root: Path | None = None

    @property
    def filename(self) -> str:
        if self.image_rel:
            return Path(urllib.parse.unquote(self.image_rel)).name
        return self.entry_id

    @property
    def image_path(self) -> Path | None:
        """Real path of the linked image, or None when absent, not a local file, or outside ``outputs_root``."""
        if not self.image_rel:
            return None
        unquoted = urllib.parse.unquote(self.image_rel)
        if unquoted.lower().startswith("file:") or _CONTROL_CHARS_RE.search(unquoted):
            return None
        try:
            resolved = os.path.realpath(os.path.join(str(self.source_dir), unquoted))
        except (OSError, ValueError):
            return None
        if self.outputs_root is not None and not _is_inside_or_equal(
            os.path.normcase(os.path.realpath(str(self.outputs_root))), os.path.normcase(resolved)
        ):
            return None
        return Path(resolved)

    def sort_key(self) -> tuple[int, str, str, int]:
        if self.timestamp:
            return (0, self.timestamp, self.filename, self.chrono_seq)
        return (1, "", self.filename, self.chrono_seq)

    def metadata_map(self) -> dict[str, str]:
        meta: dict[str, str] = {}
        for k_raw, v_raw in _META_ROW_RE.findall(self.block_html):
            key = html.unescape(_TAG_STRIP_RE.sub("", k_raw)).strip()
            if key == "Full raw prompt":
                continue
            v_lines = _BR_RE.sub("\n", v_raw)
            v_plain = html.unescape(_TAG_STRIP_RE.sub("", v_lines))
            v_clean = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in v_plain.splitlines())
            meta[key] = v_clean.strip()
        return meta

    def field(self, name: str) -> str:
        return self.metadata_map().get(name, "")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _is_log_text(text: str) -> bool:
    return (LOG_SPLIT_MARKER in text) or bool(_IMAGE_CONTAINER_START_RE.search(text))


def is_nexfocus_log(path: Path) -> bool:
    """True if ``path`` is an HTML file containing a Nexfocus/Fooocus image log."""
    path = Path(path)
    try:
        if not path.is_file() or path.suffix.lower() != ".html" or path.name.lower() == "index.html":
            return False
        return _is_log_text(_read_text(path))
    except OSError:
        return False


def extract_label(existing_html: str, log_path: Path) -> str:
    m = _TITLE_RE.search(existing_html)
    if m:
        title = html.unescape(m.group(1)).strip()
        for prefix in ("Nexfocus Image Log ", "Fooocus Log "):
            if title.startswith(prefix):
                label = title[len(prefix):].strip()
                if label:
                    return label
    return Path(log_path).parent.name or "log"


def extract_middle_part(existing_html: str) -> str:
    parts = existing_html.split(LOG_SPLIT_MARKER)
    if len(parts) == 3:
        return parts[1]
    return parts[0]


def _parse_log_text(text: str, log_path: Path, outputs_root: Path | None) -> tuple[str, bool, list[LogEntry]]:
    is_marked = CHRONOLOGICAL_LOG_MARKER in text
    label = extract_label(text, log_path)
    middle = extract_middle_part(text)
    matches = list(_IMAGE_CONTAINER_START_RE.finditer(middle))
    raw_blocks = [
        middle[matches[i].start(): (matches[i + 1].start() if i + 1 < len(matches) else len(middle))].strip()
        for i in range(len(matches))
    ]
    # Legacy logs store newest first; reversing gives the natural chronological sequence.
    ordered_blocks = raw_blocks if is_marked else list(reversed(raw_blocks))
    entries: list[LogEntry] = []
    source_dir = Path(os.path.realpath(str(Path(log_path).parent)))
    for seq, block in enumerate(ordered_blocks):
        entries.append(_make_entry(block, seq, source_dir, outputs_root))
    return label, is_marked, entries


def _make_entry(block: str, seq: int, source_dir: Path, outputs_root: Path | None) -> LogEntry:
    id_m = _DIV_ID_RE.search(block)
    entry_id = id_m.group(1) if id_m else f"entry_{seq + 1}"
    img_m = _LINK_IMG_RE.search(block)
    image_rel = img_m.group(3) if img_m else None
    ts_m = _TIMESTAMP_RE.search(image_rel or entry_id)
    return LogEntry(
        entry_id=entry_id,
        block_html=block,
        source_dir=source_dir,
        image_rel=image_rel,
        timestamp=ts_m.group(1) if ts_m else None,
        chrono_seq=seq,
        outputs_root=outputs_root,
    )


def parse_log(log_path: Path, outputs_root: Path | None = None) -> tuple[str, bool, list[LogEntry]]:
    """Return (label, is_marked_chronological, entries in chronological storage order)."""
    log_path = Path(log_path)
    return _parse_log_text(log_path.read_text(encoding="utf-8"), log_path, outputs_root)


def is_chronologically_sorted(entries: list[LogEntry]) -> bool:
    keys = [e.sort_key() for e in entries]
    return keys == sorted(keys)


def render_log_html(label: str, blocks: list[str], *, subtitle_html: str = "") -> str:
    escaped_label = html.escape(label)
    extra = f"{subtitle_html}\n" if subtitle_html else ""
    begin_part = (
        f"<!DOCTYPE html><html><head><title>Nexfocus Image Log {escaped_label}</title>{CSS_STYLES}</head>"
        f"<body>{CLIPBOARD_JS}{CHRONOLOGICAL_LOG_MARKER}"
        f"<p>Nexfocus Image Log {escaped_label} (private)</p>\n"
        f"{extra}"
        f'<p><a href="#latest">Jump to latest</a></p>\n'
        f"<p>Metadata is embedded if enabled in the config or developer debug mode. You can find the information for each image in line Metadata Scheme.</p>"
        f"{LOG_SPLIT_MARKER}\n\n"
    )
    middle_part = "".join(b.rstrip("\r\n") + "\n\n" for b in blocks)
    end_part = f"\n{LOG_SPLIT_MARKER}{LATEST_ANCHOR}</body></html>"
    return begin_part + middle_part + end_part


def parse_resolution_text(value: str) -> tuple[int | None, int | None]:
    """Parse ``832x1216``, ``832*1216``, ``832×1216`` or ``(832, 1216)`` into (width, height)."""
    m = _RESOLUTION_RE.search(str(value or ""))
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


_UNSET = object()


def resolve_entry_dimensions(entry: LogEntry, *, probe_header: bool = True, image_path=_UNSET) -> tuple[int | None, int | None]:
    """Width/height of the image file itself (header only), else the entry's logged ``Resolution``.

    The log's ``Resolution`` is what was requested; the file may differ (upscales, image-driven tasks, later edits), and
    the file is what the user works with, so the header wins and the log text is only the fallback (missing or
    unreadable file). ``probe_header=False`` uses the log text alone. ``image_path`` lets a caller that already resolved
    the image (see ``_FolderPreviewCache``) skip a second resolution. Never the preview's size.
    """
    if probe_header:
        if image_path is _UNSET:
            image_path = entry.image_path
        if image_path is not None:
            try:
                with open(image_path, "rb") as handle, Image.open(handle) as img:  # header only; a handle spares PIL its own realpath
                    width, height = int(img.size[0]), int(img.size[1])
                if width > 0 and height > 0:
                    return width, height
            except Exception:
                pass
    width, height = parse_resolution_text(entry.field("Resolution"))
    if width and height:
        return width, height
    return None, None


# ---------------------------------------------------------------------------
# Two-layer output-folder edit lock
# ---------------------------------------------------------------------------

_LOCK_PRIORITY = {"running": 0, "queued": 1, "designated": 2}


def _default_active_task():
    import modules.async_worker as worker
    return worker.get_active_task()


def _default_queued_tasks():
    import modules.async_worker as worker
    with worker._active_task_mutex:
        return list(worker.async_tasks)


def _default_task_snapshot():
    """(active, queued) read in one critical section, coherent with worker promotion."""
    import modules.async_worker as worker
    return worker.get_task_snapshot()


def _default_designated_dir(outputs_root):
    from modules.private_logger import get_designated_output_dir
    return get_designated_output_dir(outputs_root)


def _task_output_folder(task) -> str:
    state = getattr(task, "state", None)
    for owner in (state, task):
        value = getattr(owner, "output_folder", None) if owner is not None else None
        if value is not None:
            return str(value)
    return ""


def _output_dir_for(root_real: str, output_folder: str) -> str | None:
    """Directory a task/designation writes into: the named folder, or today's date folder when blank."""
    from modules.util import normalize_output_folder

    try:
        normalized = normalize_output_folder(output_folder)
    except ValueError:
        return None
    if not normalized:
        return os.path.join(root_real, datetime.now().strftime("%Y-%m-%d"))
    return os.path.join(root_real, *normalized.split("/"))


def get_locked_output_dirs(outputs_root, *, active_task_fn=None, queued_tasks_fn=None, designated_dir_fn=None, task_snapshot_fn=None) -> list[dict]:
    """Directories that must not be edited: running/queued task targets (hard) and the designated UI folder.

    Each item is ``{"dir": <normalised path>, "reason": running|queued|designated, "detail": str}``.
    ``designated_dir_fn`` is called as ``designated_dir_fn(outputs_root)``.

    Tasks come from ``task_snapshot_fn() -> (active, queued)`` when given. With no task injection at all, the
    default is one atomic worker snapshot, so a task being promoted from the queue to active is never missed.
    Injecting ``active_task_fn`` and/or ``queued_tasks_fn`` keeps the separate-accessor behaviour for tests.
    """
    root_real = os.path.realpath(str(outputs_root))
    if task_snapshot_fn is not None:
        active, queued = task_snapshot_fn()
    elif active_task_fn is None and queued_tasks_fn is None:
        active, queued = _default_task_snapshot()
    else:
        # Separate accessors cannot be made atomic here. Tasks only ever move queue -> active, so reading the
        # queue first and the active slot second may see a task twice but never zero times.
        queued = (queued_tasks_fn or _default_queued_tasks)()
        active = (active_task_fn or _default_active_task)()
    designated_dir_fn = designated_dir_fn or _default_designated_dir

    locked: list[dict] = []

    def add(directory, reason, detail):
        if directory:
            locked.append({"dir": _norm(directory), "reason": reason, "detail": detail})

    if active is not None:
        add(
            _output_dir_for(root_real, _task_output_folder(active)),
            "running",
            f"Output folder is in use by running task {getattr(active, 'task_id', '')}".strip(),
        )
    for task in list(queued or []):
        add(
            _output_dir_for(root_real, _task_output_folder(task)),
            "queued",
            f"Output folder is targeted by queued task {getattr(task, 'task_id', '')}".strip(),
        )
    designated = designated_dir_fn(root_real)
    if designated is not None:
        add(designated, "designated", "Output folder is currently selected in the UI")
    return locked


def get_folder_lock_state(outputs_root, target_dir, *, locked_dirs: list[dict] | None = None, **resolvers) -> dict:
    """Lock state of ``target_dir``: locked when it is, or contains, a locked directory."""
    if locked_dirs is None:
        locked_dirs = get_locked_output_dirs(outputs_root, **resolvers)
    target_cmp = _norm(target_dir)
    best = None
    for item in locked_dirs:
        if _is_inside_or_equal(target_cmp, item["dir"]):  # target equals or is an ancestor of the locked dir
            if best is None or _LOCK_PRIORITY[item["reason"]] < _LOCK_PRIORITY[best["reason"]]:
                best = item
    if best is None:
        return {"locked": False, "reason": None, "detail": ""}
    detail = best["detail"]
    if target_cmp != best["dir"]:
        detail += " (inside this folder)"
    return {"locked": True, "reason": best["reason"], "detail": detail}


def _make_lock_resolver(outputs_root, lock_resolver, **resolvers):
    if lock_resolver is not None:
        return lock_resolver
    locked_dirs = get_locked_output_dirs(outputs_root, **resolvers)
    return lambda target_dir: get_folder_lock_state(outputs_root, target_dir, locked_dirs=locked_dirs)


# ---------------------------------------------------------------------------
# Discovery and entry reading
# ---------------------------------------------------------------------------

def _is_link_like(path: str) -> bool:
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def _iter_log_files(root_real: str):
    """Yield html paths under the root, pruning excluded subfolders and links that leave the root."""
    root_cmp = os.path.normcase(root_real)
    for dirpath, dirnames, filenames in os.walk(root_real):
        kept = []
        for name in dirnames:
            if is_excluded_subdir_name(name):
                continue
            full = os.path.join(dirpath, name)
            if _is_link_like(full) and not _is_inside_or_equal(root_cmp, _norm(full)):
                continue
            kept.append(name)
        dirnames[:] = sorted(kept)
        for name in sorted(filenames):
            if name.lower().endswith(".html") and name.lower() != "index.html":
                yield os.path.join(dirpath, name)


class _FolderPreviewCache:
    """Request-scoped image/preview lookup that costs O(folders) path resolutions instead of O(images).

    One ``realpath`` per image folder and per ``previews/`` folder, one ``scandir`` of each, and ``stat`` only for
    images that have a preview. Created fresh per call, so new or deleted files are always seen. Anything that is a
    link (the image, or its preview) falls back to the exact per-file canonical checks, and a ``previews/`` folder
    that is a link leaving its image folder marks every preview in that folder stale (W03a F01).
    """

    def __init__(self, root_real: str):
        self.root_real = root_real
        self.root_cmp = os.path.normcase(root_real)
        self._dirs: dict[str, dict | None] = {}

    def _folder(self, dir_key: str) -> dict | None:
        if dir_key in self._dirs:
            return self._dirs[dir_key]
        info = None
        try:
            dir_real = os.path.realpath(dir_key)
            dir_cmp = os.path.normcase(dir_real)
            if _is_inside_or_equal(self.root_cmp, dir_cmp) and not _has_excluded_component(self.root_real, os.path.join(dir_real, "_")):
                files: dict[str, tuple[str, bool, bool]] = {}
                with os.scandir(dir_real) as it:
                    for e in it:
                        try:
                            link = e.is_symlink()
                            files[os.path.normcase(e.name)] = (e.name, link, (not link) and e.is_file(follow_symlinks=False))
                        except OSError:
                            continue
                info = {"real": dir_real, "cmp": dir_cmp, "files": files, "previews": self._previews(dir_real, dir_cmp)}
        except OSError:
            info = None
        self._dirs[dir_key] = info
        return info

    @staticmethod
    def _previews(dir_real: str, dir_cmp: str) -> dict | None:
        """Preview entries by name, or None when ``previews/`` is absent or resolves outside its image folder."""
        prev_dir = os.path.join(dir_real, PREVIEW_SUBDIR)
        try:
            prev_real = os.path.realpath(prev_dir)
            prev_cmp = os.path.normcase(prev_real)
            if prev_cmp == dir_cmp or not _is_inside_or_equal(dir_cmp, prev_cmp) or not os.path.isdir(prev_real):
                return None
            found = {}
            with os.scandir(prev_real) as it:
                for e in it:
                    try:
                        link = e.is_symlink()
                        found[os.path.normcase(e.name)] = (e.path, link, (not link) and e.is_file(follow_symlinks=False))
                    except OSError:
                        continue
            return found
        except OSError:
            return None

    def _slow(self, entry: LogEntry) -> tuple[Path | None, bool, bool]:
        image_path = entry.image_path
        exists = bool(image_path is not None and image_path.is_file())
        return image_path, exists, bool(exists and is_preview_fresh(image_path))

    def resolve(self, entry: LogEntry) -> tuple[Path | None, bool, bool]:
        """Return ``(image_path, image_exists, preview_is_fresh)`` for one entry."""
        if not entry.image_rel:
            return None, False, False
        unquoted = urllib.parse.unquote(entry.image_rel)
        if unquoted.lower().startswith("file:") or _CONTROL_CHARS_RE.search(unquoted):
            return None, False, False
        dir_part, name = os.path.split(unquoted)
        if name in ("", ".", ".."):
            return self._slow(entry)
        folder = self._folder(os.path.join(str(entry.source_dir), dir_part) if dir_part else str(entry.source_dir))
        if folder is None:
            return None, False, False
        hit = folder["files"].get(os.path.normcase(name))
        if hit is None:
            return None, False, False
        exact, is_link, is_file = hit
        if is_link:
            return self._slow(entry)
        image_path = Path(folder["real"]) / exact
        if not is_file:
            return image_path, False, False
        previews = folder["previews"]
        if previews is None:
            return image_path, True, False
        prev = previews.get(os.path.normcase(f"{exact}{PREVIEW_EXTENSION}"))
        if prev is None:
            return image_path, True, False
        prev_path, prev_link, prev_is_file = prev
        if prev_link:
            return image_path, True, is_preview_fresh(image_path)
        if not prev_is_file:
            return image_path, True, False
        try:
            prev_stat = os.stat(prev_path)
            return image_path, True, prev_stat.st_size > 0 and prev_stat.st_mtime >= os.stat(image_path).st_mtime
        except OSError:
            return image_path, True, False


def _preview_counts(entries: list[LogEntry], cache: _FolderPreviewCache) -> tuple[int, int, int]:
    present = fresh = 0
    for entry in entries:
        _, exists, is_fresh = cache.resolve(entry)
        if not exists:
            continue
        present += 1
        if is_fresh:
            fresh += 1
    return present, fresh, present - fresh


def _walk_root(root_real: str):
    """One ``os.walk`` pass: ``(html_paths, image_dirs)`` with the same pruning as ``_iter_log_files``.

    ``image_dirs`` maps each directory that directly holds image-named files to those names, so logless image folders
    cost no second walk (Colab / Drive).
    """
    root_cmp = os.path.normcase(root_real)
    htmls: list[str] = []
    image_dirs: dict[str, list[str]] = {}
    for dirpath, dirnames, filenames in os.walk(root_real):
        kept = []
        for name in dirnames:
            if is_excluded_subdir_name(name):
                continue
            full = os.path.join(dirpath, name)
            if _is_link_like(full) and not _is_inside_or_equal(root_cmp, _norm(full)):
                continue
            kept.append(name)
        dirnames[:] = sorted(kept)
        names = sorted(filenames)
        for name in names:
            if name.lower().endswith(".html") and name.lower() != "index.html":
                htmls.append(os.path.join(dirpath, name))
        images = [n for n in names if os.path.splitext(n)[1].lower() in IMAGE_EXTENSIONS]
        if images:
            image_dirs[dirpath] = images
    return htmls, image_dirs


def _discover_all(outputs_root, lock_resolver=None, *, with_unlogged: bool = True) -> tuple[list[dict], list[dict]]:
    root_real = os.path.realpath(str(outputs_root))
    root_path = Path(root_real)
    root_cmp = os.path.normcase(root_real)
    resolver = _make_lock_resolver(outputs_root, lock_resolver)

    cache = _FolderPreviewCache(root_real)
    found = []
    html_paths, image_dirs = _walk_root(root_real)
    for html_path in html_paths:
        path = Path(html_path)
        try:
            text = _read_text(path)
        except OSError:
            continue
        if not _is_log_text(text):
            continue
        label, is_marked, entries = _parse_log_text(text, path, root_path)
        found.append((path, label, is_marked, entries))

    per_dir: dict[str, int] = {}
    for path, *_ in found:
        per_dir[os.path.normcase(str(path.parent))] = per_dir.get(os.path.normcase(str(path.parent)), 0) + 1

    folder_cmps: dict[str, str] = {}
    referenced: dict[str, set[str]] = {}  # folder -> normcased names of images some log in that folder shows
    folder_dir: dict[str, str] = {}
    counted = []
    for path, label, is_marked, entries in found:
        folder_key = os.path.normcase(str(path.parent))
        folder_dir.setdefault(folder_key, str(path.parent))
        names = referenced.setdefault(folder_key, set())
        info = cache._folder(str(path.parent))
        folder_cmp = info["cmp"] if info else folder_key
        folder_cmps[folder_key] = folder_cmp
        present = fresh = 0
        thumb = None
        for entry in entries:
            image_path, exists, is_fresh = cache.resolve(entry)
            if not exists:
                continue
            present += 1
            if is_fresh:
                fresh += 1
                if thumb is None and image_path is not None:
                    thumb = _rel_posix(root_real, image_path)  # the first image with a fresh preview stands for the log
            if image_path is not None and os.path.normcase(str(image_path.parent)) == folder_cmp:
                names.add(os.path.normcase(image_path.name))
        counted.append((path, label, is_marked, entries, present, fresh, thumb))

    unlogged_by_folder: dict[str, int] = {}
    for folder_key, names in referenced.items():
        info = cache._folder(folder_dir[folder_key])  # already scanned above: no extra realpath or scandir
        count = 0
        if info:
            for exact, is_link, is_file in info["files"].values():
                if (not is_link and is_file and os.path.splitext(exact)[1].lower() in IMAGE_EXTENSIONS
                        and os.path.normcase(exact) not in names):
                    count += 1
        unlogged_by_folder[folder_key] = count

    results = []
    for path, label, is_marked, entries, present, fresh, thumb in counted:
        rel_log = _rel_posix(root_real, path)
        rel_dir = _rel_posix(root_real, path.parent)
        folder_key = os.path.normcase(str(path.parent))
        sole = path.name.lower() == "log.html" and per_dir[folder_key] == 1
        models = {model for model in (entry.field("Base Model") for entry in entries) if model}
        results.append(
            {
                "rel_log": rel_log,
                "rel_dir": "" if rel_dir == "." else rel_dir,
                "display": (path.parent.name or rel_log) if sole else rel_log,
                "label": label,
                "entries_count": len(entries),
                "models_count": len(models),
                "chronological": bool(is_marked and is_chronologically_sorted(entries)),
                "images_present": present,
                "images_missing": len(entries) - present,
                "previews_fresh": fresh,
                "previews_missing": present - fresh,
                "unlogged_images": unlogged_by_folder.get(folder_key, 0),
                "thumb": thumb,
                "lock": resolver(path.parent),
            }
        )
    results.sort(key=lambda item: item["rel_log"], reverse=True)

    unlogged: list[dict] = []
    if not with_unlogged:
        return results, unlogged
    logged_dirs = set(folder_cmps.values())
    seen: set[str] = set()
    for dirpath, names in image_dirs.items():
        if os.path.normcase(dirpath) in folder_cmps:  # a folder that holds a log: no realpath needed
            continue
        dir_real = os.path.realpath(dirpath)
        dir_cmp = os.path.normcase(dir_real)
        if dir_cmp in logged_dirs or dir_cmp in seen or not _is_inside_or_equal(root_cmp, dir_cmp):
            continue
        if _has_excluded_component(root_real, os.path.join(dir_real, "_")):
            continue
        seen.add(dir_cmp)
        count = 0
        for name in names:
            full = os.path.join(dir_real, name)
            if not os.path.islink(full) and os.path.isfile(full):
                count += 1
        if not count:
            continue
        rel_dir = _rel_posix(root_real, dir_real)
        unlogged.append(
            {
                "rel_dir": "" if rel_dir == "." else rel_dir,
                "display_path": rel_dir if rel_dir != "." else (Path(root_real).name or "outputs"),
                "images_count": count,
                "lock": resolver(Path(dir_real)),
            }
        )
    unlogged.sort(key=lambda item: item["rel_dir"], reverse=True)
    return results, unlogged


def discover_logs(outputs_root, *, lock_resolver=None) -> list[dict]:
    """Find Nexfocus logs under ``outputs_root`` (newest folders first) with counts and lock state."""
    return _discover_all(outputs_root, lock_resolver, with_unlogged=False)[0]


def discover_logs_and_unlogged(outputs_root, *, lock_resolver=None) -> tuple[list[dict], list[dict]]:
    """``(logs, unlogged_folders)`` from a single walk of the root."""
    return _discover_all(outputs_root, lock_resolver)


def discover_unlogged_folders(outputs_root, *, lock_resolver=None) -> list[dict]:
    """Image folders that hold no Nexfocus log, with how many regular images each holds."""
    return _discover_all(outputs_root, lock_resolver)[1]


def read_log_entries(outputs_root, rel_log: str, *, preserve_order: bool = True, probe_headers: bool = True, lock_resolver=None) -> dict:
    """Parse one log into entry dicts. ``preserve_order=False`` sorts entries by timestamp."""
    root_real = os.path.realpath(str(outputs_root))
    log_path = resolve_under_outputs_root(root_real, rel_log)
    if not is_nexfocus_log(log_path):
        raise ValueError("Not a Nexfocus log.")
    label, is_marked, entries = parse_log(log_path, Path(root_real))
    if not preserve_order:
        entries = sorted(entries, key=lambda e: e.sort_key())

    rel_log_posix = _rel_posix(root_real, log_path)
    rel_dir = _rel_posix(root_real, log_path.parent)
    resolver = _make_lock_resolver(outputs_root, lock_resolver)

    cache = _FolderPreviewCache(root_real)
    out_entries = []
    for entry in entries:
        meta = entry.metadata_map()
        image_path, image_exists, has_preview = cache.resolve(entry)
        width, height = resolve_entry_dimensions(entry, probe_header=probe_headers, image_path=image_path)
        out_entries.append(
            {
                "entry_id": entry.entry_id,
                "entry_index": entry.chrono_seq,
                "source_log": rel_log_posix,
                "filename": entry.filename,
                "timestamp": entry.timestamp,
                "model": meta.get("Base Model", ""),
                "sampler": meta.get("Sampler", ""),
                "scheduler": meta.get("Scheduler", ""),
                "steps": meta.get("Steps", ""),
                "seed": meta.get("Seed", ""),
                "workflow": meta.get("Workflow", ""),
                "prompt": meta.get("Prompt", ""),
                "negative_prompt": meta.get("Negative Prompt", ""),
                "metadata": [[k, v] for k, v in meta.items()],
                "width": width,
                "height": height,
                "image_exists": image_exists,
                "has_preview": bool(has_preview),
                "image_rel": _rel_posix(root_real, image_path) if image_exists else None,
            }
        )
    return {
        "rel_log": rel_log_posix,
        "rel_dir": "" if rel_dir == "." else rel_dir,
        "label": label,
        "chronological": bool(is_marked and is_chronologically_sorted(entries)),
        "lock": resolver(log_path.parent),
        "entries": out_entries,
    }


def stat_log_file(outputs_root, rel_log: str) -> dict:
    """Cheap change probe for one loaded log: a single ``os.stat`` (never walks a directory, never reads the file).

    Raises ValueError for paths outside the root, previews/staging paths or non-HTML files.
    """
    root_real = os.path.realpath(str(outputs_root))
    log_path = resolve_under_outputs_root(root_real, rel_log)
    if _has_excluded_component(root_real, log_path):
        raise PermissionError("Previews and staging folders are not served here.")
    if log_path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Unsupported file type.")
    try:
        st = os.stat(str(log_path))
    except OSError:
        return {"exists": False, "mtime_ns": None, "size": None}
    if not stat.S_ISREG(st.st_mode):
        return {"exists": False, "mtime_ns": None, "size": None}
    return {"exists": True, "mtime_ns": st.st_mtime_ns, "size": st.st_size}


# ---------------------------------------------------------------------------
# Missing-image cleanup (UF-03)
# ---------------------------------------------------------------------------

def _write_backup(log_path: Path, data: bytes) -> str:
    """Write the original bytes next to the log under a name nothing else owns; never overwrites. Returns the name."""
    base = log_path.name
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    names = [f"{base}.bak", f"{base}.{stamp}.bak"] + [f"{base}.{stamp}_{n}.bak" for n in range(2, 1000)]
    for name in names:
        target = log_path.with_name(name)
        try:
            handle = open(target, "xb")
        except FileExistsError:
            continue
        try:
            with handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            try:
                os.unlink(target)
            except OSError:
                pass
            raise
        return name
    raise OSError("Could not find a free backup file name.")


def _orphan_preview_paths(cache: "_FolderPreviewCache", folder) -> list[str]:
    """Regular ``<image>.webp`` previews whose source image is gone, only when ``previews/`` stays inside ``folder``.

    ``cache._folder`` returns no previews for a ``previews/`` that is a link leaving its image folder (W03a F01), so
    nothing outside the folder can be listed, let alone deleted. Links and non-files are never candidates.
    """
    info = cache._folder(str(folder))
    if not info or not info["previews"]:
        return []
    orphans = []
    for path, is_link, is_file in info["previews"].values():
        if is_link or not is_file:
            continue
        name = os.path.basename(path)
        if not name.lower().endswith(PREVIEW_EXTENSION):
            continue
        source = name[: -len(PREVIEW_EXTENSION)]
        if os.path.splitext(source)[1].lower() not in IMAGE_EXTENSIONS:
            continue
        if os.path.normcase(source) in info["files"]:
            continue
        orphans.append(path)
    return orphans


def _image_container_spans(text: str) -> list[tuple[int, int]]:
    """Exact outer-container spans; leave all text between/after entries outside the removable spans."""
    line_offsets = [0] + [m.end() for m in re.finditer("\n", text)]

    class Containers(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.depth, self.start, self.spans = 0, 0, []

        def _source_offset(self):
            line, column = self.getpos()
            return line_offsets[line - 1] + column

        def handle_starttag(self, tag, attrs):
            if tag == "div":
                if self.depth:
                    self.depth += 1
                elif dict(attrs).get("class") == "image-container":
                    self.start, self.depth = self._source_offset(), 1

        def handle_endtag(self, tag):
            if tag == "div" and self.depth:
                self.depth -= 1
                if not self.depth:
                    self.spans.append((self.start, text.index(">", self._source_offset()) + 1))

    parser = Containers()
    parser.feed(text)
    parser.close()
    if parser.depth or [start for start, _ in parser.spans] != [m.start() for m in _IMAGE_CONTAINER_START_RE.finditer(text)]:
        raise ValueError("Unrecognised image-container structure; nothing was changed.")
    return parser.spans


def clean_missing_entries(outputs_root, rel_log: str, *, dry_run: bool = True, create_backup: bool = True,
                          clean_orphan_previews: bool = False, lock_resolver=None) -> dict:
    """Remove the entries of ``rel_log`` whose image file is gone. Dry run by default; changes nothing then.

    Raises ValueError for a path outside the root, inside previews/staging, or not a Nexfocus log, and
    PermissionError (apply only) when the log's folder is, or contains, a running, queued or designated output folder.
    The surviving entries, the header and the footer are kept verbatim; the original is saved as a non-clobbering
    ``.bak`` first and the new text replaces the log atomically.
    """
    root_real = os.path.realpath(str(outputs_root))
    log_path = resolve_under_outputs_root(root_real, rel_log)
    if _has_excluded_component(root_real, log_path):
        raise ValueError("Previews and staging folders are not served here.")
    if not is_nexfocus_log(log_path):
        raise ValueError("Not a Nexfocus log.")
    resolver = _make_lock_resolver(outputs_root, lock_resolver)
    lock = resolver(log_path.parent)
    locked = bool(lock.get("locked"))
    if locked and not dry_run:
        raise PermissionError(lock.get("detail") or "This log's folder is in use.")

    original = log_path.read_bytes()
    text = original.decode("utf-8")  # strict: bytes we cannot round-trip are never rewritten
    root_path = Path(root_real)
    source_dir = Path(os.path.realpath(str(log_path.parent)))
    cache = _FolderPreviewCache(root_real)
    parts = text.split(LOG_SPLIT_MARKER)
    removed_entries: list[LogEntry] = []
    kept_count = 0

    if len(parts) == 3:
        before, middle, after = parts
        pieces, cursor = [], 0
        for seq, (start, end) in enumerate(_image_container_spans(middle)):
            pieces.append(middle[cursor:start])
            raw = middle[start:end]
            entry = _make_entry(raw, seq, source_dir, root_path)
            if cache.resolve(entry)[1]:
                pieces.append(raw)
                kept_count += 1
            else:
                removed_entries.append(entry)
            cursor = end
        pieces.append(middle[cursor:])
        new_text = before + LOG_SPLIT_MARKER + "".join(pieces) + LOG_SPLIT_MARKER + after
    elif len(parts) == 1:  # no split marker: rebuild a standard chronological log from the surviving blocks
        label, _, entries = _parse_log_text(text, log_path, root_path)
        kept = []
        for entry in entries:
            if cache.resolve(entry)[1]:
                kept.append(entry)
            else:
                removed_entries.append(entry)
        kept_count = len(kept)
        new_text = render_log_html(label, [e.block_html for e in kept])
    else:
        raise ValueError("Unrecognised log structure; nothing was changed.")

    own_dir = os.path.normcase(os.path.realpath(str(log_path.parent)))
    cross_folder = 0
    for entry in removed_entries:
        try:
            target = os.path.realpath(os.path.join(str(source_dir), urllib.parse.unquote(entry.image_rel or "")))
        except (OSError, ValueError):
            continue
        if entry.image_rel and os.path.normcase(os.path.dirname(target)) != own_dir:
            cross_folder += 1

    orphans = _orphan_preview_paths(cache, log_path.parent)
    result = {
        "rel_log": _rel_posix(root_real, log_path),
        "dry_run": bool(dry_run),
        "removed": len(removed_entries),
        "kept": kept_count,
        "cross_folder_missing": cross_folder,
        "orphan_previews": len(orphans),
        "orphan_previews_removed": 0,
        "locked": locked,
        "lock": lock,
        "can_clean": bool(not locked and removed_entries),
        "backup": None,
        "rewritten": False,
    }
    if dry_run:
        return result

    if removed_entries:
        tmp_path = log_path.with_name(f".tmp_clean_{os.getpid()}_{uuid.uuid4().hex}.html")
        try:
            if create_backup:
                result["backup"] = _write_backup(log_path, original)
            with open(tmp_path, "wb") as handle:
                handle.write(new_text.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, log_path)
            result["rewritten"] = True
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    if clean_orphan_previews:
        for path in orphans:
            try:
                if os.path.islink(path):
                    continue
                os.unlink(path)
                result["orphan_previews_removed"] += 1
            except OSError:
                continue
    return result


# ---------------------------------------------------------------------------
# Embedded image metadata (import-cheap: PIL + stdlib only) and unlogged-image sync
# ---------------------------------------------------------------------------

_A1111_SETTING_RE = re.compile(r"\s*([A-Za-z][A-Za-z0-9 _/-]*?):\s*((?:\"[^\"]*\"|[^,])*)(?:,|$)")


def _decode_exif_user_text(value) -> str | None:
    """Text of an EXIF UserComment/MakerNote value (``UNICODE\\0``/``ASCII\\0`` prefixed or plain)."""
    if value is None:
        return None
    if isinstance(value, str):
        return value.replace("\x00", "") or None
    if not isinstance(value, (bytes, bytearray)):
        return None
    data = bytes(value)
    text = None
    head = data[:8]
    if head.startswith(b"UNICODE"):
        body = data[8:]
        for encoding in (("utf-16-be", "utf-16-le") if body[:1] == b"\x00" else ("utf-16-le", "utf-16-be")):
            try:
                text = body.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
    elif head.startswith((b"ASCII", b"JIS")):
        text = data[8:].decode("utf-8", errors="replace")
    if text is None:
        for encoding in ("utf-8", "utf-16"):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
    if text is None:
        text = data.decode("latin-1")
    return text.replace("\x00", "").strip() or None


def _first_value(record: dict, *keys):
    for key in keys:
        value = record.get(key)
        if value is not None and str(value) not in ("", "None"):
            return value
    return None


def _json_rows(record: dict) -> list[tuple[str, str]]:
    """Fooocus/Nexfocus v1 or v2 JSON as ordered ``(Label, value)`` rows in the labels ``private_logger`` writes."""
    rows: list[tuple[str, str]] = []

    def add(label, *keys, fmt=None):
        value = _first_value(record, *keys)
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            value = fmt(value) if fmt else ", ".join(str(v) for v in value)
        rows.append((label, str(value)))

    add("Prompt", "prompt", "Prompt", "inpaint_prompt", "outpaint_prompt")
    add("Negative Prompt", "negative_prompt", "Negative Prompt")
    add("Prompt Presets", "prompt_presets", "Prompt Presets", "styles", "Styles")
    add("Base Model", "base_model", "Base Model")
    add("VAE", "vae", "VAE")
    add("Sampler", "sampler", "Sampler")
    add("Scheduler", "scheduler", "Scheduler")
    add("Steps", "steps", "Steps")
    add("Guidance Scale", "cfg_scale", "guidance_scale", "Guidance Scale")
    add("Sharpness", "sharpness", "Sharpness")
    add("CLIP Skip", "clip_skip", "CLIP Skip")
    add("Seed", "seed", "Seed", "task_seed")
    add("Resolution", "resolution", "Resolution")
    add("Workflow", "workflow", "Workflow")
    add("Denoising Strength", "denoising_strength")
    if isinstance(record.get("reference_guidance"), dict):
        from modules.reference_guidance import build_reference_guidance_log_rows
        rows.extend((label, str(value)) for label, _key, value in build_reference_guidance_log_rows(record["reference_guidance"]))
    loras = record.get("loras")
    index = 0
    if isinstance(loras, list):
        for item in loras:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                index += 1
                rows.append((f"LoRA {index}", f"{item[0]} : {item[1]}"))
    else:
        for n in range(1, 10):
            value = record.get(f"lora_combined_{n}") or record.get(f"LoRA {n}")
            if value and str(value) != "None":
                index += 1
                rows.append((f"LoRA {index}", str(value)))
    rows.append(("Metadata Scheme", str(record.get("metadata_scheme") or record.get("fooocus_scheme") or "fooocus_nex")))
    add("Version", "version", "Version")
    return rows


def _a1111_rows(text: str) -> list[tuple[str, str]] | None:
    lines = text.strip().splitlines()
    settings_at = None
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"\s*Steps:\s*\d+", lines[i]):
            settings_at = i
            break
    if settings_at is None:
        return None
    prompt_lines, negative_lines, in_negative = [], [], False
    for line in lines[:settings_at]:
        if line.startswith("Negative prompt:"):
            in_negative = True
            negative_lines.append(line[len("Negative prompt:"):].strip())
        elif in_negative:
            negative_lines.append(line)
        else:
            prompt_lines.append(line)
    settings = {m.group(1).strip().lower(): m.group(2).strip().strip('"')
                for m in _A1111_SETTING_RE.finditer(lines[settings_at])}
    rows = [("Prompt", "\n".join(prompt_lines).strip())]
    if negative_lines:
        rows.append(("Negative Prompt", "\n".join(negative_lines).strip()))
    for label, key in (("Base Model", "model"), ("Sampler", "sampler"), ("Scheduler", "schedule type"),
                       ("Steps", "steps"), ("Guidance Scale", "cfg scale"), ("Seed", "seed"), ("Resolution", "size")):
        if settings.get(key):
            rows.append((label, settings[key].replace("x", "*") if key == "size" else settings[key]))
    rows.append(("Metadata Scheme", "a1111"))
    return rows


def read_embedded_image_metadata(image_path) -> tuple[dict | None, tuple[int | None, int | None]]:
    """``(record, (width, height))`` for one image, read in a single open.

    ``record`` is ``{"rows": [(label, value), ...], "raw": str}`` or None when nothing readable is embedded. Never raises:
    an unreadable or corrupt image gives ``(None, (None, None))``. Imports nothing heavier than PIL.
    """
    width = height = None
    try:
        with open(image_path, "rb") as handle, Image.open(handle) as img:
            width, height = int(img.size[0]), int(img.size[1])
            parameters = (img.info or {}).get("parameters")
            scheme = (img.info or {}).get("fooocus_scheme")
            if parameters is None:
                try:
                    exif = img.getexif()
                except Exception:
                    exif = None
                if exif:
                    parameters = _decode_exif_user_text(exif.get(0x9286))
                    if scheme is None:
                        scheme = _decode_exif_user_text(exif.get(0x927C))
    except Exception:
        return None, (width, height)
    if isinstance(parameters, bytes):
        parameters = _decode_exif_user_text(parameters)
    if not isinstance(parameters, str) or not parameters.strip():
        return None, (width, height)
    try:
        record = json.loads(parameters)
    except (ValueError, RecursionError):
        try:
            record = ast.literal_eval(parameters) if parameters.lstrip().startswith("{") else None
        except (ValueError, SyntaxError, RecursionError):
            record = None
    if isinstance(record, dict):
        if scheme and "metadata_scheme" not in record:
            record = dict(record, metadata_scheme=str(scheme))
        try:
            rows = _json_rows(record)
        except RecursionError:
            return None, (width, height)
        if len(rows) > 1:
            return {"rows": rows, "raw": parameters}, (width, height)
        return None, (width, height)
    rows = _a1111_rows(parameters)
    if rows:
        return {"rows": rows, "raw": parameters}, (width, height)
    return None, (width, height)


def _render_entry_block(name: str, rows: list[tuple[str, str]], raw: str) -> str:
    """One ``image-container`` block in the exact shape ``private_logger.log`` writes."""
    div_name = name.replace(".", "_")
    href = urllib.parse.quote(name)
    item = f'<div id="{html.escape(div_name)}" class="image-container"><hr><table><tr>\n'
    item += (f"<td><a href=\"{href}\" target=\"_blank\"><img src='{href}' "
             "onerror=\"this.closest('.image-container').style.display='none';\" loading='lazy'/></a>"
             f"<div>{html.escape(name)}</div></td>")
    item += "<td><table class='metadata'>"
    for label, value in rows:
        value_txt = html.escape(str(value)).replace("\n", " <br> ")
        item += f"<tr><td class='label'>{html.escape(str(label))}</td><td class='value'>{value_txt}</td></tr>\n"
    item += "</table>"
    item += f"</br><button onclick=\"to_clipboard(this, '{urllib.parse.quote(raw, safe='')}')\">Copy to Clipboard</button>"
    item += "</td></tr></table></div>\n\n"
    return item


def _log_names_in_folder(root_real: str, folder: Path) -> list[Path]:
    """Retained Nexfocus ``.html`` logs sitting directly in ``folder`` (canonical, outside previews/staging)."""
    found = []
    try:
        with os.scandir(folder) as it:
            names = sorted(e.name for e in it if e.name.lower().endswith(".html") and e.name.lower() != "index.html")
    except OSError:
        return found
    for name in names:
        try:
            candidate = resolve_under_outputs_root(root_real, _rel_posix(root_real, folder / name))
        except ValueError:
            continue
        if os.path.normcase(str(candidate.parent)) != os.path.normcase(str(folder)):
            continue
        if _has_excluded_component(root_real, candidate) or not is_nexfocus_log(candidate):
            continue
        found.append(candidate)
    return found


def _same_folder_names(entries: list[LogEntry], folder: Path) -> set[str]:
    """Normcased names of the images in ``folder`` that ``entries`` show."""
    folder_cmp = os.path.normcase(str(folder))
    names: set[str] = set()
    for entry in entries:
        if not entry.image_rel:
            continue
        unquoted = urllib.parse.unquote(entry.image_rel).replace("\\", "/")
        if unquoted.lower().startswith("file:") or _CONTROL_CHARS_RE.search(unquoted):
            continue
        if "/" not in unquoted:
            names.add(os.path.normcase(unquoted))
            continue
        image_path = entry.image_path
        if image_path is not None and os.path.normcase(str(image_path.parent)) == folder_cmp:
            names.add(os.path.normcase(image_path.name))
    return names


def _free_log_name(folder: Path) -> str:
    for name in ["log.html", "log_recovered.html"] + [f"log_recovered_{n}.html" for n in range(2, 1000)]:
        if not os.path.lexists(folder / name):
            return name
    raise OSError("Could not find a free log file name.")


def _atomic_write_text(target: Path, text: str, *, exclusive: bool) -> None:
    """Temp file + fsync + replace. ``exclusive`` reserves ``target`` first so an existing file is never clobbered."""
    tmp_path = target.with_name(f".tmp_sync_{os.getpid()}_{uuid.uuid4().hex}.html")
    reserved = False
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        if exclusive:
            open(target, "xb").close()
            reserved = True
        os.replace(tmp_path, target)
        reserved = False
    except BaseException:
        if reserved:
            try:
                os.unlink(target)
            except OSError:
                pass
        raise
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def sync_unlogged_images(outputs_root, rel_dir: str = "", *, target_log: str | None = None, dry_run: bool = True,
                         include_no_metadata: bool = False, create_backup: bool = True, lock_resolver=None) -> dict:
    """Add the images of ``rel_dir`` that no log in that folder shows, from their embedded metadata.

    A folder without a log gets a new chronological ``log.html`` (never over an existing file); a folder with one log
    gets the new entries merged in chronological order after the original is saved as a non-clobbering ``.bak``. With
    several logs, ``target_log`` (a log of that folder, or ``"__new__"``) picks the destination. Dry run (the default)
    reports and changes nothing. Raises ValueError for a bad path/target or an undecodable log, PermissionError (apply
    only) when the folder is in use.
    """
    root_real = os.path.realpath(str(outputs_root))
    folder = resolve_under_outputs_root(root_real, rel_dir, allow_root=True)
    if not folder.is_dir():
        raise ValueError("Folder not found.")
    if _has_excluded_component(root_real, os.path.join(str(folder), "_")):
        raise ValueError("Previews and staging folders are not served here.")
    resolver = _make_lock_resolver(outputs_root, lock_resolver)
    lock = resolver(folder)
    locked = bool(lock.get("locked"))
    if locked and not dry_run:
        raise PermissionError(lock.get("detail") or "This folder is in use.")

    folder_cmp = os.path.normcase(str(folder))
    root_path = Path(root_real)
    images: dict[str, str] = {}
    with os.scandir(folder) as it:
        for e in it:
            try:
                if (os.path.splitext(e.name)[1].lower() in IMAGE_EXTENSIONS and not e.is_symlink()
                        and e.is_file(follow_symlinks=False)):
                    images[os.path.normcase(e.name)] = e.name
            except OSError:
                continue
    logs = _log_names_in_folder(root_real, folder)
    parsed = {}
    referenced: set[str] = set()
    for log_path in logs:
        text = log_path.read_bytes().decode("utf-8")  # strict: bytes we cannot round-trip are never rewritten
        parsed[log_path] = (text, _parse_log_text(text, log_path, root_path))
        referenced |= _same_folder_names(parsed[log_path][1][2], folder)
    unlogged = sorted((name for key, name in images.items() if key not in referenced), key=str.lower)

    available = [_rel_posix(root_real, p) for p in logs]
    chosen: Path | None = None
    if target_log == "__new__":
        mode = "create"
    elif target_log:
        chosen = resolve_under_outputs_root(root_real, target_log)
        if (os.path.normcase(str(chosen.parent)) != folder_cmp or _has_excluded_component(root_real, chosen)
                or chosen not in logs):
            raise ValueError("The chosen log is not a log of this folder.")
        mode = "append"
    elif not logs:
        mode = "create"
    elif len(logs) == 1:
        mode, chosen = "append", logs[0]
    elif dry_run:
        mode = "choose"
    else:
        raise ValueError("Multiple logs exist in this folder; specify target_log or '__new__'.")

    built = []  # (name, rows, raw)
    skipped: list[str] = []
    with_metadata = without_metadata = 0
    for name in unlogged:
        record, (width, height) = read_embedded_image_metadata(folder / name)
        if record is not None:
            with_metadata += 1
            rows = list(record["rows"])
            if not any(label == "Resolution" for label, _ in rows) and width and height:
                rows.append(("Resolution", f"({width}, {height})"))
            built.append((name, rows, record["raw"]))
            continue
        without_metadata += 1
        if include_no_metadata:
            stamp = _TIMESTAMP_RE.search(name)
            when = stamp.group(1) if stamp else datetime.fromtimestamp(os.stat(folder / name).st_mtime).strftime("%Y-%m-%d_%H-%M-%S")
            rows = [("Resolution", f"({width}, {height})")] if width and height else []
            rows += [("Timestamp", when), ("Metadata", "(none embedded)")]
            built.append((name, rows, json.dumps({k: v for k, v in rows}, indent=2)))
        else:
            skipped.append(name)

    new_log = _free_log_name(folder) if mode == "create" else None
    to_add = len(built)
    result = {
        "folder": "" if _rel_posix(root_real, folder) == "." else _rel_posix(root_real, folder),
        "dry_run": bool(dry_run),
        "mode": mode,
        "target_log": _rel_posix(root_real, chosen) if chosen else (
            _rel_posix(root_real, folder / new_log) if new_log else None),
        "available_logs": available,
        "unlogged_total": len(unlogged),
        "with_metadata": with_metadata,
        "without_metadata": without_metadata,
        "skipped_files": skipped[:20],
        "to_add": to_add,
        "locked": locked,
        "lock": lock,
        "can_apply": bool(not locked and mode != "choose" and to_add),
        "backup": None,
        "written": False,
        "rel_log": None,
    }
    if dry_run or not to_add or mode == "choose":
        return result

    new_blocks = [_render_entry_block(name, rows, raw) for name, rows, raw in built]
    if mode == "append":
        text, (label, _, existing) = parsed[chosen]
        all_entries = list(existing) + [_make_entry(b.strip(), len(existing) + i, folder, root_path)
                                        for i, b in enumerate(new_blocks)]
        ordered = sorted(all_entries, key=lambda e: e.sort_key())
        if create_backup:
            result["backup"] = _write_backup(chosen, chosen.read_bytes())
        _atomic_write_text(chosen, render_log_html(label, [e.block_html for e in ordered]), exclusive=False)
        result["rel_log"] = _rel_posix(root_real, chosen)
    else:
        label = folder.name or Path(root_real).name or "log"
        entries = [_make_entry(b.strip(), i, folder, root_path) for i, b in enumerate(new_blocks)]
        ordered = sorted(entries, key=lambda e: e.sort_key())
        text = render_log_html(label, [e.block_html for e in ordered])
        for attempt in range(50):
            name = _free_log_name(folder)
            try:
                _atomic_write_text(folder / name, text, exclusive=True)
            except FileExistsError:
                continue
            result["rel_log"] = _rel_posix(root_real, folder / name)
            result["target_log"] = result["rel_log"]
            break
        else:
            raise OSError("Could not reserve a free log file name.")
    result["written"] = True
    return result


def fix_log_chronological(outputs_root, rel_log: str, *, dry_run: bool = True, create_backup: bool = True,
                          lock_resolver=None) -> dict:
    """Rewrite a legacy newest-first or out-of-order log in chronological order. Dry run by default; changes nothing then.

    Entries are kept verbatim; the original is saved as a non-clobbering ``.bak`` first and the rewrite is atomic.
    """
    root_real = os.path.realpath(str(outputs_root))
    log_path = resolve_under_outputs_root(root_real, rel_log)
    if _has_excluded_component(root_real, log_path):
        raise ValueError("Previews and staging folders are not served here.")
    if not is_nexfocus_log(log_path):
        raise ValueError("Not a Nexfocus log.")
    resolver = _make_lock_resolver(outputs_root, lock_resolver)
    lock = resolver(log_path.parent)
    locked = bool(lock.get("locked"))
    if locked and not dry_run:
        raise PermissionError(lock.get("detail") or "This log's folder is in use.")

    original = log_path.read_bytes()
    text = original.decode("utf-8")
    label, is_marked, entries = _parse_log_text(text, log_path, Path(root_real))
    already = bool(is_marked and is_chronologically_sorted(entries))
    needs_fix = not already
    result = {
        "rel_log": _rel_posix(root_real, log_path),
        "dry_run": bool(dry_run),
        "entries_count": len(entries),
        "already_chronological": already,
        "needs_fix": needs_fix,
        "locked": locked,
        "lock": lock,
        "can_fix": bool(not locked and needs_fix),
        "backup": None,
        "rewritten": False,
    }
    if dry_run or not needs_fix:
        return result
    ordered = sorted(entries, key=lambda e: e.sort_key())
    if create_backup:
        result["backup"] = _write_backup(log_path, original)
    _atomic_write_text(log_path, render_log_html(label, [e.block_html for e in ordered]), exclusive=False)
    result["rewritten"] = True
    return result


# ---------------------------------------------------------------------------
# Preview backfill (single sequential pass, resumable, cancelable)
# ---------------------------------------------------------------------------

def _direct_images(folder: Path) -> list[Path]:
    images = []
    try:
        with os.scandir(folder) as it:
            for item in it:
                if os.path.splitext(item.name)[1].lower() in IMAGE_EXTENSIONS:
                    images.append(Path(item.path))
    except OSError:
        pass
    return sorted(images)


def _has_excluded_component(root_real: str, path) -> bool:
    """True when any directory between the root and the file ``path`` is ``previews`` or ``staging`` (case-insensitive)."""
    parts = os.path.relpath(str(path), root_real).replace(os.sep, "/").split("/")
    return any(is_excluded_subdir_name(part) for part in parts[:-1])


def _resolve_backfill_target(root_real: str, rel: str) -> Path:
    """Canonical selected target, strictly inside the root and not inside (or equal to) an excluded subtree."""
    target = resolve_under_outputs_root(root_real, rel)
    parts = os.path.relpath(str(target), root_real).replace(os.sep, "/").split("/")
    checked = parts if target.is_dir() else parts[:-1]
    if any(is_excluded_subdir_name(part) for part in checked):
        raise ValueError(f"Target is inside an excluded folder (previews/staging): {rel}")
    return target


def collect_folder_backfill_images(outputs_root, rel_targets) -> list[tuple[str, Path]]:
    """Existing full images referenced by the target logs plus images sitting directly in the target folders.

    Targets are a log ``.html`` path or a folder path, strictly inside the root and outside ``previews/`` and
    ``staging/``. Every candidate is canonicalised (links followed) and must stay strictly inside the root with no
    ``previews``/``staging`` directory component. Returns unique ``(rel_posix, real_path)`` pairs.
    """
    root_real = os.path.realpath(str(outputs_root))
    root_cmp = os.path.normcase(root_real)
    root_path = Path(root_real)
    seen: set[str] = set()
    collected: list[tuple[str, Path]] = []

    def add(path):
        try:
            real = os.path.realpath(str(path))
        except (OSError, ValueError):
            return
        real_cmp = os.path.normcase(real)
        if real_cmp == root_cmp or not _is_inside_or_equal(root_cmp, real_cmp):
            return
        if os.path.splitext(real)[1].lower() not in IMAGE_EXTENSIONS or not os.path.isfile(real):
            return
        if _has_excluded_component(root_real, real) or real_cmp in seen:
            return
        seen.add(real_cmp)
        collected.append((_rel_posix(root_real, real), Path(real)))

    for rel in _as_target_tuple(rel_targets):
        target = _resolve_backfill_target(root_real, rel)
        if target.is_dir():
            folder = target
            log_paths = [p for p in sorted(folder.glob("*.html")) if p.name.lower() != "index.html" and is_nexfocus_log(p)]
        elif target.is_file():
            if not is_nexfocus_log(target):
                raise ValueError(f"Not a Nexfocus log: {rel}")
            folder = target.parent
            log_paths = [target]
        else:
            raise ValueError(f"Target not found: {rel}")
        for log_path in log_paths:
            _, _, entries = parse_log(log_path, root_path)
            for entry in entries:
                if entry.image_path is not None:
                    add(entry.image_path)
        for image_path in _direct_images(folder):
            add(image_path)
    return collected


def _as_target_tuple(rel_targets) -> tuple[str, ...]:
    """Owned, immutable copy of the caller's targets (a bare string is one target)."""
    if isinstance(rel_targets, (str, os.PathLike)):
        return (os.fspath(rel_targets),)
    return tuple(os.fspath(t) if isinstance(t, os.PathLike) else str(t) for t in rel_targets)


def _detached(status: dict) -> dict:
    """Copy of a status dict that shares no mutable list with the original."""
    return dict(status, targets=list(status.get("targets", ())), errors=list(status.get("errors", ())))


def backfill_targets_sync(outputs_root, rel_targets, *, force: bool = False, cancel_event: threading.Event | None = None, progress_cb=None) -> dict:
    """One sequential pass creating missing/stale previews. Returns the final status dict."""
    return backfill_groups_sync([(outputs_root, rel_targets)], force=force, cancel_event=cancel_event, progress_cb=progress_cb)


def backfill_groups_sync(groups, *, force: bool = False, cancel_event: threading.Event | None = None, progress_cb=None,
                         targets_display=None) -> dict:
    """``backfill_targets_sync`` over several workspace folders: ``groups`` is ``[(outputs_root, rel_targets), ...]``.

    Every group is canonicalised and contained against its own root exactly as a single root is. ``targets_display``
    is what the status reports as ``targets`` (the caller's own, possibly folder-scoped, names).
    """
    started = time.monotonic()
    groups = [(os.path.realpath(str(root)), _as_target_tuple(rels)) for root, rels in groups]
    shown = list(targets_display) if targets_display is not None else [rel for _, rels in groups for rel in rels]
    status = {
        "state": "running",
        "targets": shown,
        "current_folder": "",
        "current_file": "",
        "done": 0,
        "total": 0,
        "created": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
        "elapsed_sec": 0.0,
        "cancel_requested": False,
    }

    def notify():
        status["elapsed_sec"] = round(time.monotonic() - started, 3)
        status["cancel_requested"] = bool(cancel_event is not None and cancel_event.is_set())
        if progress_cb is not None:
            progress_cb(_detached(status))

    images: list[tuple[str, str, Path]] = []
    for root_real, rels in groups:
        images.extend((root_real, rel, path) for rel, path in collect_folder_backfill_images(root_real, rels))
    status["total"] = len(images)
    notify()

    for root_real, rel, path in images:
        if cancel_event is not None and cancel_event.is_set():
            status["state"] = "cancelled"
            notify()
            return _detached(status)
        status["current_folder"] = _rel_posix(root_real, path.parent)
        status["current_file"] = path.name
        try:
            if not force and is_preview_fresh(path):
                status["skipped"] += 1
            else:
                write_preview_for_image(path, force=force)
                status["created"] += 1
        except Exception as exc:
            status["failed"] += 1
            if len(status["errors"]) < 20:
                status["errors"].append(f"{rel}: {exc}")
        status["done"] += 1
        notify()

    status["state"] = "completed"
    status["current_file"] = ""
    notify()
    return _detached(status)


class PreviewBackfillManager:
    """Runs one background backfill at a time and exposes its live progress."""

    def __init__(self):
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._status: dict = {"state": "idle", "targets": [], "done": 0, "total": 0, "created": 0, "skipped": 0,
                              "failed": 0, "errors": [], "current_folder": "", "current_file": "",
                              "elapsed_sec": 0.0, "cancel_requested": False}

    def _is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, outputs_root, rel_targets, force: bool = False) -> dict:
        """Start a backfill. Returns ``{"started": bool, "already_running": bool, **status}``.

        The job owns an immutable snapshot of ``rel_targets`` taken before validation; later changes to the
        caller's list, or to returned status dicts, cannot affect it.
        """
        return self.start_scoped([(outputs_root, rel_targets)], force=force)

    def start_scoped(self, groups, force: bool = False, targets_display=None) -> dict:
        """``start`` for targets spread over several workspace folders: ``groups`` is ``[(root, rel_targets), ...]``.

        Same single-job lock, upfront validation of every target against its own root, cancellation and detached
        snapshots as ``start``; ``targets_display`` is what the status reports as ``targets``.
        """
        snapshot = [(os.fspath(root), _as_target_tuple(rels)) for root, rels in groups]
        shown = list(targets_display) if targets_display is not None else [rel for _, rels in snapshot for rel in rels]
        with self._lock:
            if self._is_running():
                return dict(self.status(), started=False, already_running=True)
            snapshot = [(os.path.realpath(root), rels) for root, rels in snapshot]
            for root_real, rels in snapshot:  # reject bad targets before any thread starts
                for rel in rels:
                    _resolve_backfill_target(root_real, rel)
            self._cancel_event = threading.Event()
            cancel_event = self._cancel_event
            self._status = {"state": "running", "targets": list(shown), "done": 0, "total": 0, "created": 0,
                            "skipped": 0, "failed": 0, "errors": [], "current_folder": "", "current_file": "",
                            "elapsed_sec": 0.0, "cancel_requested": False}

            def on_progress(progress):
                with self._lock:
                    self._status = progress

            def run():
                try:
                    if len(snapshot) == 1 and targets_display is None:  # the original single-folder call, kept as the audited seam
                        final = backfill_targets_sync(snapshot[0][0], snapshot[0][1], force=force,
                                                      cancel_event=cancel_event, progress_cb=on_progress)
                    else:
                        final = backfill_groups_sync(snapshot, force=force, cancel_event=cancel_event,
                                                     progress_cb=on_progress, targets_display=shown)
                    with self._lock:
                        self._status = final
                except Exception as exc:
                    with self._lock:
                        self._status = dict(self._status, state="error", errors=[str(exc)])

            self._thread = threading.Thread(target=run, name="nex-preview-backfill", daemon=True)
            self._thread.start()
            return dict(self.status(), started=True, already_running=False)

    def cancel(self) -> bool:
        with self._lock:
            if not self._is_running():
                return False
            self._cancel_event.set()
            self._status = dict(self._status, cancel_requested=True)
            return True

    def status(self) -> dict:
        with self._lock:
            return _detached(self._status)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the running job; True when no job is running afterwards."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self._is_running()


# ---------------------------------------------------------------------------
# Organize (W03c2): name checks, preview-aware move, rename, delete
# ---------------------------------------------------------------------------

_WIN_RESERVED_NAMES = frozenset(["con", "prn", "aux", "nul"] + [f"com{i}" for i in range(1, 10)] + [f"lpt{i}" for i in range(1, 10)])
_WIN_FORBIDDEN_CHARS = frozenset('<>:"|?*')


def _validate_single_name(raw, *, is_log: bool = False) -> str:
    """One safe file or folder name (never a path). With ``is_log`` ``.html`` is appended when missing."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("A name is required.")
    if _CONTROL_CHARS_RE.search(raw):
        raise ValueError("Names must not contain control characters.")
    if "/" in raw or "\\" in raw:
        raise ValueError("Use a single name without slashes; this never moves anything.")
    if raw in (".", "..") or raw[0] in ". " or raw[-1] in ". ":
        raise ValueError("A name must not start or end with a dot or a space.")
    if any(ch in _WIN_FORBIDDEN_CHARS for ch in raw):
        raise ValueError('A name must not contain any of < > : " | ? *')
    if is_log and raw.lower().endswith(".bak"):
        raise ValueError("That log name is reserved.")
    name = raw
    if is_log and not name.lower().endswith(".html"):
        name += ".html"
    if len(name) > 200:
        raise ValueError("That name is too long.")
    if name.split(".", 1)[0].strip().lower() in _WIN_RESERVED_NAMES:
        raise ValueError("That name is reserved by Windows.")
    if is_excluded_subdir_name(name):
        raise ValueError("'previews' and 'staging' are reserved folder names.")
    if is_log and (name.lower() == "index.html" or name.lower().endswith(".bak")):
        raise ValueError("That log name is reserved.")
    return name


def _resolve_dest_dir(root_real: str, rel_dir, *, allow_create: bool = True) -> tuple[Path, list[str]]:
    """Canonical destination folder inside the root and the missing folders that would be created (none made here)."""
    raw = str(rel_dir or "")
    if _CONTROL_CHARS_RE.search(raw):
        raise ValueError("Path must not contain control characters.")
    raw = raw.strip().replace("\\", "/")
    root_cmp = os.path.normcase(root_real)
    if os.path.isabs(raw) or re.match(r"^[A-Za-z]:", raw):
        try:
            raw = os.path.relpath(os.path.realpath(raw), root_real).replace("\\", "/")
        except ValueError:
            raise ValueError("The folder must stay inside its workspace folder.") from None
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError("The folder must stay inside its workspace folder.")
    current, create = root_real, []
    for part in parts:
        if is_excluded_subdir_name(part):
            raise ValueError("Previews and staging folders cannot be a destination.")
        nxt = os.path.join(current, part)
        if os.path.lexists(nxt):
            if _is_link_like(nxt):
                nxt = os.path.realpath(nxt)
                if not _is_inside_or_equal(root_cmp, os.path.normcase(nxt)):
                    raise ValueError("A folder on that path is a link leaving the workspace folder.")
            if not os.path.isdir(nxt):
                raise ValueError(f"'{part}' is not a folder.")
        else:
            if not allow_create:
                raise ValueError(f"Folder not found: {part}")
            _validate_single_name(part)
            create.append(nxt)
        current = nxt
    if _has_excluded_component(root_real, os.path.join(current, "_")):
        raise ValueError("Previews and staging folders cannot be a destination.")
    return Path(current), create


class _SrcLog:
    """One validated Nexfocus log, parsed from strictly decoded bytes."""

    def __init__(self, root_real: str, path: Path):
        self.root = root_real
        self.path = path
        self.original = path.read_bytes()
        self.text = self.original.decode("utf-8")  # strict: bytes we cannot round-trip are never rewritten
        self.label, self.marked, self.entries = _parse_log_text(self.text, path, Path(root_real))
        self.remove: set[int] = set()

    @property
    def key(self) -> str:
        return os.path.normcase(str(self.path))

    @property
    def rel(self) -> str:
        return _rel_posix(self.root, self.path)


def _load_src(root_real: str, rel_log: str, cache: dict | None = None) -> _SrcLog:
    path = resolve_under_outputs_root(root_real, rel_log)
    if _has_excluded_component(root_real, path):
        raise ValueError("Previews and staging folders are not served here.")
    key = os.path.normcase(str(path))
    if cache is not None and key in cache:
        return cache[key]
    if not is_nexfocus_log(path):
        raise ValueError("Not a Nexfocus log.")
    src = _SrcLog(root_real, path)
    if cache is not None:
        cache[key] = src
    return src


def _removal_text(src: _SrcLog) -> str:
    """Source log text without the entries in ``src.remove``; everything else is kept byte for byte."""
    n = len(src.entries)
    parts = src.text.split(LOG_SPLIT_MARKER)
    if len(parts) == 3:
        before, middle, after = parts
        spans = _image_container_spans(middle)
        if len(spans) != n:
            raise ValueError("Unrecognised image-container structure; nothing was changed.")
        pieces, cursor = [], 0
        for i, (start, end) in enumerate(spans):
            seq = i if src.marked else n - 1 - i
            pieces.append(middle[cursor:start])
            if seq not in src.remove:
                pieces.append(middle[start:end])
            cursor = end
        pieces.append(middle[cursor:])
        return before + LOG_SPLIT_MARKER + "".join(pieces) + LOG_SPLIT_MARKER + after
    if len(parts) == 1:
        return render_log_html(src.label, [e.block_html for e in src.entries if e.chrono_seq not in src.remove])
    raise ValueError("Unrecognised log structure; nothing was changed.")


def _safe_source_image(entry: LogEntry, src_root: str) -> Path | None:
    """The entry's image when it is a regular, non-link file strictly inside its workspace folder (not previews/staging)."""
    if not entry.image_rel:
        return None
    img = entry.image_path
    if img is None or img.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    if not _is_inside_or_equal(os.path.normcase(src_root), os.path.normcase(str(img))) or _has_excluded_component(src_root, img):
        return None
    lexical = os.path.normpath(os.path.join(str(entry.source_dir), urllib.parse.unquote(entry.image_rel)))
    if _is_link_like(lexical) or _is_link_like(str(img)) or not os.path.isfile(img):
        return None
    return img


def _safe_source_preview(img: Path) -> Path | None:
    """``<image folder>/previews/<name>.webp`` when ``previews`` is a real folder inside the image folder (W03a F01)."""
    folder = str(img.parent)
    pdir = os.path.join(folder, PREVIEW_SUBDIR)
    try:
        if _is_link_like(pdir) or not os.path.isdir(pdir):
            return None
        if os.path.normcase(os.path.realpath(pdir)) != os.path.normcase(pdir):
            return None
        preview = os.path.join(pdir, img.name + PREVIEW_EXTENSION)
        if _is_link_like(preview) or not os.path.isfile(preview):
            return None
    except OSError:
        return None
    return Path(preview)


def _dest_previews_ok(dest_dir: Path) -> bool:
    """False when ``<dest>/previews`` exists but is a link or not a real folder inside ``dest`` (never write through it)."""
    pdir = os.path.join(str(dest_dir), PREVIEW_SUBDIR)
    if not os.path.lexists(pdir):
        return True
    return (not _is_link_like(pdir) and os.path.isdir(pdir)
            and os.path.normcase(os.path.realpath(pdir)) == os.path.normcase(os.path.join(os.path.realpath(str(dest_dir)), PREVIEW_SUBDIR)))


def _unique_dest_name(dest_dir: Path, name: str, reserved: set[str]) -> str:
    stem, ext = os.path.splitext(name)
    candidate, n = name, 1
    while (os.path.normcase(candidate) in reserved or os.path.lexists(os.path.join(str(dest_dir), candidate))
           or os.path.lexists(os.path.join(str(dest_dir), PREVIEW_SUBDIR, candidate + PREVIEW_EXTENSION))):
        n += 1
        candidate = f"{stem}_{n}{ext}"
    reserved.add(os.path.normcase(candidate))
    return candidate


def _rewrite_block(block: str, href: str, *, old_name: str | None = None, new_name: str | None = None) -> str:
    """Point the entry's link and thumbnail at ``href``; on a rename also fix the visible file name and the container id."""
    out = _LINK_IMG_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{href}{m.group(4)}{m.group(5)}{href}{m.group(7)}", block, count=1)
    if old_name and new_name and old_name != new_name:
        out = out.replace(f"<div>{html.escape(old_name)}</div>", f"<div>{html.escape(new_name)}</div>", 1)
        id_match = _DIV_ID_RE.search(out)
        if id_match:
            for convert in (lambda n: n.replace(".", "_"), lambda n: re.sub(r"[^\w]", "_", n)):
                if html.unescape(id_match.group(1)) == convert(old_name):
                    start, end = id_match.span(1)
                    out = out[:start] + html.escape(convert(new_name)) + out[end:]
                    break
    return out


class _Dest:
    """One destination log: where it goes and which entries (``(_SrcLog, LogEntry)``) travel into it."""

    def __init__(self, root_real: str, dest_dir: Path, create: list[str], name: str, label: str, items: list, image_mode: str,
                 *, must_be_new: bool = False):
        self.root, self.dir, self.create, self.name = root_real, dest_dir, create, name
        self.label, self.items, self.image_mode, self.must_be_new = label, items, image_mode, must_be_new
        self.path = dest_dir / name
        self.existing: _SrcLog | None = None
        self.actions: list[dict] = []
        self.text = ""
        self.final_paths: list[str] = []

    @property
    def rel(self) -> str:
        return _rel_posix(self.root, self.path)


def _resolver_for(root_real: str, cache: dict, lock_resolver_for_root, lock_resolver=None):
    key = os.path.normcase(root_real)
    if key not in cache:
        given = lock_resolver_for_root(root_real) if lock_resolver_for_root else lock_resolver
        cache[key] = _make_lock_resolver(root_real, given)
    return cache[key]


def _plan_dest(dest: _Dest, srcs: dict, reserved: dict, stats: dict) -> None:
    root_path = Path(dest.root)
    dir_real = os.path.realpath(str(dest.dir))
    dir_cmp = os.path.normcase(dir_real)
    taken = reserved.setdefault(dir_cmp, set())
    copied: dict[str, str] = {}
    if os.path.lexists(dest.path):
        if dest.must_be_new:
            raise FileExistsError(f"A log named '{dest.name}' already exists here; nothing was changed.")
        if _has_excluded_component(dest.root, dest.path) or not is_nexfocus_log(dest.path):
            raise ValueError(f"'{dest.name}' already exists and is not a Nexfocus log; choose another log name.")
        dest.existing = _SrcLog(dest.root, dest.path)
    new_entries: list[LogEntry] = []
    previews_to_check = False
    for seq, (src, entry) in enumerate(dest.items):
        action = {"src": src, "entry": entry, "copy": None, "preview": None, "delete": None}
        img = _safe_source_image(entry, src.root) if entry.image_rel else None
        if dest.image_mode == "link":
            target = entry.image_path
            if target is None:
                stats["missing"] += 1
                block = entry.block_html
            else:
                if img is None:
                    stats["missing"] += 1
                href = urllib.parse.quote(os.path.relpath(str(target), dir_real).replace(os.sep, "/"), safe="/")
                block = _rewrite_block(entry.block_html, href)
        elif img is None:
            if entry.image_rel:
                stats["missing"] += 1
            block = entry.block_html
        else:
            img_cmp = os.path.normcase(str(img))
            if os.path.normcase(str(img.parent)) == dir_cmp:
                name, action["same_dir"] = img.name, True
                taken.add(os.path.normcase(name))
            elif img_cmp in copied:
                name = copied[img_cmp]
            else:
                name = _unique_dest_name(dest.dir, img.name, taken)
                copied[img_cmp] = name
                preview = _safe_source_preview(img)
                action["copy"] = (img, dest.dir / name)
                stats["images"] += 1
                if preview is not None and not os.path.lexists(os.path.join(dir_real, PREVIEW_SUBDIR, name + PREVIEW_EXTENSION)):
                    action["preview"] = (preview, name + PREVIEW_EXTENSION)
                    stats["previews"] += 1
                    previews_to_check = True
            if dest.image_mode == "move" and not action.get("same_dir"):
                action["delete"] = img
            block = _rewrite_block(entry.block_html, urllib.parse.quote(name), old_name=entry.filename, new_name=name)
        action["block"] = block
        dest.actions.append(action)
        new_entries.append(_make_entry(block, seq, dest.dir, root_path))
    if previews_to_check and not _dest_previews_ok(dest.dir):
        raise ValueError("The destination's previews folder is a link or not a normal folder; refusing to write through it.")
    all_entries = (list(dest.existing.entries) if dest.existing else []) + new_entries
    ordered = sorted(all_entries, key=lambda e: e.sort_key())
    label = dest.existing.label if dest.existing else dest.label
    dest.text = render_log_html(label, [e.block_html for e in ordered])
    dest.final_paths = [os.path.normcase(str(e.image_path)) for e in ordered if e.image_path is not None]


class _Run:
    """Everything this run created, so a fault removes only that and restores only what it overwrote."""

    def __init__(self):
        self.files: list[str] = []
        self.dirs: list[str] = []
        self.restores: list[tuple[Path, str]] = []

    def rollback(self) -> None:
        for path, text in reversed(self.restores):
            try:
                _atomic_write_text(path, text, exclusive=False)
            except Exception:
                pass
        for path in reversed(self.files):
            try:
                os.unlink(path)
            except OSError:
                pass
        for path in reversed(self.dirs):
            try:
                os.rmdir(path)
            except OSError:
                pass

    def copy_new(self, src, dst) -> None:
        with open(src, "rb") as fin, open(dst, "xb") as fout:  # 'x': a file that is already there is never touched
            self.files.append(str(dst))
            shutil.copyfileobj(fin, fout)
            fout.flush()
            os.fsync(fout.fileno())
        try:
            shutil.copystat(src, dst)
        except OSError:
            pass


def _organize(srcs: dict, dests: list, *, dry_run: bool, lock_resolver_for_root=None, lock_resolver=None,
              base: dict | None = None, delete_empty: bool = False) -> dict:
    """Engine behind move/copy of entries. Validates everything first; on apply: copy images and
    previews, write destination logs, rewrite moved-from source logs, then delete only unreferenced source files."""
    stats = {"missing": 0, "images": 0, "previews": 0}
    reserved: dict[str, set[str]] = {}
    for dest in dests:
        _plan_dest(dest, srcs, reserved, stats)
    moving = any(d.image_mode == "move" for d in dests)
    changed_sources: list[_SrcLog] = []
    if moving:
        for dest in dests:
            if dest.image_mode == "move":
                for src, entry in dest.items:
                    src.remove.add(entry.chrono_seq)
        changed_sources = [s for s in srcs.values() if s.remove]
    doomed = [s for s in changed_sources if len(s.remove) >= len(s.entries)] if delete_empty else []
    doomed_keys = {s.key for s in doomed}
    for src in changed_sources:
        if src.key not in doomed_keys:
            src.new_text = _removal_text(src)

    resolvers: dict = {}
    locked_dest = None
    for dest in dests:
        lock = _resolver_for(dest.root, resolvers, lock_resolver_for_root, lock_resolver)(dest.dir)
        if lock.get("locked") and locked_dest is None:
            locked_dest = lock
    locked_sources = []
    for src in list(changed_sources) + [s for s in doomed if s not in changed_sources]:
        lock = _resolver_for(src.root, resolvers, lock_resolver_for_root, lock_resolver)(src.path.parent)
        if lock.get("locked"):
            locked_sources.append({"root": src.root, "rel_log": src.rel, "lock": lock})

    # images a surviving entry anywhere in the same folder still shows are never deleted
    overrides: dict[str, tuple[str, list[str]]] = {}
    for src in changed_sources:
        overrides[src.key] = (os.path.normcase(str(src.path.parent)),
                              [os.path.normcase(str(e.image_path)) for e in src.entries if e.chrono_seq not in src.remove and e.image_path is not None])
    for src in doomed:
        overrides[src.key] = (os.path.normcase(str(src.path.parent)), [])
    for dest in dests:
        overrides[os.path.normcase(str(dest.path))] = (os.path.normcase(os.path.realpath(str(dest.dir))), dest.final_paths)
    refs_cache: dict[str, set[str]] = {}

    def references(root_real: str, folder: Path) -> set[str]:
        fkey = os.path.normcase(str(folder))
        if fkey not in refs_cache:
            refs: set[str] = set()
            seen = set()
            for log in _log_names_in_folder(root_real, folder):
                lkey = os.path.normcase(str(log))
                seen.add(lkey)
                if lkey in overrides:
                    refs.update(overrides[lkey][1])
                    continue
                try:
                    parsed = _parse_log_text(log.read_bytes().decode("utf-8"), log, Path(root_real))[2]
                except (OSError, ValueError):
                    continue
                refs.update(os.path.normcase(str(e.image_path)) for e in parsed if e.image_path is not None)
            for lkey, (parent, paths) in overrides.items():
                if lkey not in seen and parent == fkey:
                    refs.update(paths)
            refs_cache[fkey] = refs
        return refs_cache[fkey]

    kept = 0
    deletions: list[Path] = []
    for dest in dests:
        for action in dest.actions:
            img = action.get("delete")
            if img is None:
                continue
            if os.path.normcase(str(img)) in references(action["src"].root, img.parent):
                kept += 1
            elif img not in deletions:
                deletions.append(img)

    entries_count = sum(len(d.items) for d in dests)
    result = dict(base or {})
    result.update({
        "dry_run": bool(dry_run),
        "entries_count": entries_count,
        "images_count": stats["images"],
        "previews_count": stats["previews"],
        "missing_images": stats["missing"],
        "kept_referenced_files": kept,
        "dests": [{"root": d.root, "rel_log": d.rel, "created": d.existing is None, "entries": len(d.items),
                   "folder_created": bool(d.create)} for d in dests],
        "source_logs_updated": [{"root": s.root, "rel_log": s.rel, "removed": len(s.remove)}
                                for s in changed_sources if s.key not in doomed_keys],
        "source_logs_deleted": [{"root": s.root, "rel_log": s.rel} for s in doomed],
        "locked": locked_dest is not None or bool(locked_sources),
        "lock": locked_dest or {"locked": False, "reason": None, "detail": ""},
        "locked_sources": locked_sources,
        "can_apply": bool(entries_count and locked_dest is None and not locked_sources),
        "applied": False,
        "_invalidate": [],
    })
    if dry_run:
        return result
    if locked_dest is not None or locked_sources:
        detail = (locked_dest or locked_sources[0]["lock"]).get("detail") or "A folder involved is in use."
        raise PermissionError(detail)
    if not entries_count:
        return result

    run = _Run()
    try:
        for dest in dests:  # Phase 2: folders, images, previews, destination logs
            for folder in dest.create:
                if folder in run.dirs:  # an earlier part of this run made the shared parent
                    continue
                os.mkdir(folder)
                run.dirs.append(folder)
            for action in dest.actions:
                if action["copy"]:
                    run.copy_new(*action["copy"])
                if action["preview"]:
                    pdir = os.path.join(str(dest.dir), PREVIEW_SUBDIR)
                    if not _dest_previews_ok(dest.dir):
                        raise ValueError("The destination's previews folder is a link or not a normal folder.")
                    if not os.path.isdir(pdir):
                        os.mkdir(pdir)
                        run.dirs.append(pdir)
                    run.copy_new(action["preview"][0], os.path.join(pdir, action["preview"][1]))
            info = result["dests"][dests.index(dest)]
            if dest.existing is not None:
                run.restores.append((dest.path, dest.existing.text))
                _atomic_write_text(dest.path, dest.text, exclusive=False)
            else:
                _atomic_write_text(dest.path, dest.text, exclusive=True)
                run.files.append(str(dest.path))
            result["_invalidate"].append(str(dest.path))
        rewrites = [s for s in changed_sources if s.key not in doomed_keys]
        for src in rewrites:  # Phase 3: remove the moved entries from their source logs
            info = result["source_logs_updated"][rewrites.index(src)]
            run.restores.append((src.path, src.text))
            _atomic_write_text(src.path, src.new_text, exclusive=False)
            result["_invalidate"].append(str(src.path))
    except BaseException:
        run.rollback()
        raise
    for src in doomed:  # last, so only after everything else succeeded
        try:
            os.unlink(src.path)
            result["_invalidate"].append(str(src.path))
        except OSError:
            result["source_logs_deleted"][doomed.index(src)]["failed"] = True
    removed_files = 0
    for img in deletions:  # Phase 4: only after everything above succeeded
        for victim in (_safe_source_preview(img), img):
            if victim is None:
                continue
            try:
                os.unlink(victim)
                removed_files += 1 if victim is img else 0
            except OSError:
                continue
    result["images_removed"] = removed_files
    for folder in {os.path.normcase(str(s.path.parent)): s.path.parent for s in list(srcs.values())}.values():
        _remove_empty_previews(folder)
    result["applied"] = True
    return result


def _remove_empty_previews(folder) -> bool:
    """Remove ``folder/previews`` when it is a plain empty folder, so an emptied folder does not look occupied."""
    pdir = os.path.join(str(folder), PREVIEW_SUBDIR)
    try:
        if os.path.isdir(pdir) and not _is_link_like(pdir) and not os.listdir(pdir):
            os.rmdir(pdir)
            return True
    except OSError:
        pass
    return False


def _default_label(dest_dir: Path, root_real: str) -> str:
    return dest_dir.name or Path(root_real).name or "log"


def transfer_log_entries(selections, dest_root, dest_rel_dir: str = "", *, dest_log_name: str = "log.html", mode: str = "copy",
                         dry_run: bool = True, lock_resolver_for_root=None, delete_empty: bool = False) -> dict:
    """Copy or move chosen entries (``(src_root, rel_log, entry_id, entry_index)``) with their images and previews."""
    if mode not in ("copy", "move"):
        raise ValueError("mode must be 'copy' or 'move'.")
    name = _validate_single_name(dest_log_name, is_log=True)
    root_real = os.path.realpath(str(dest_root))
    dest_dir, create = _resolve_dest_dir(root_real, dest_rel_dir)
    cache: dict = {}
    picked, seen = [], set()
    for sel in selections or []:
        try:
            src_root, rel_log, entry_id, entry_index = sel
            entry_index = int(entry_index)
        except (TypeError, ValueError):
            raise ValueError("Each selection needs a log, an entry id and an entry index.") from None
        src_root = os.path.realpath(str(src_root))
        src = _load_src(src_root, rel_log, cache)
        if not 0 <= entry_index < len(src.entries) or src.entries[entry_index].entry_id != entry_id:
            raise LookupError(f"{src.rel} changed since it was loaded; reload the gallery and select again.")
        if (src.key, entry_index) in seen:
            continue
        seen.add((src.key, entry_index))
        picked.append((src, src.entries[entry_index]))
    if not picked:
        raise ValueError("Select at least one entry.")
    dest_path = dest_dir / name
    if any(os.path.normcase(str(dest_path)) == src.key for src, _ in picked):
        raise ValueError("The destination log is one of the source logs; choose another log name or folder.")
    picked.sort(key=lambda item: item[1].sort_key())
    dest = _Dest(root_real, dest_dir, create, name, _default_label(dest_dir, root_real), picked, mode)
    result = _organize(cache, [dest], dry_run=dry_run, lock_resolver_for_root=lock_resolver_for_root,
                       base={"mode": mode}, delete_empty=bool(delete_empty))
    info = result["dests"][0]
    result.update(dest_rel_log=info["rel_log"], dest_created=info["created"], dest_root=root_real)
    result["mode"] = mode
    return result


def _clean_alias_check(root_real: str, raw_rel: str, path: Path) -> None:
    lexical = os.path.normpath(os.path.join(root_real, str(raw_rel or "").strip()))
    if _is_link_like(lexical) or os.path.normcase(os.path.realpath(lexical)) != os.path.normcase(lexical):
        raise ValueError("Links and junctions are never renamed or deleted.")


def _rename_in_place(old: Path, new: Path) -> None:
    if os.path.normcase(str(old)) == os.path.normcase(str(new)):  # case-only rename: go through a free sibling name
        tmp = old.with_name(f".tmp_rename_{os.getpid()}_{uuid.uuid4().hex}")
        os.rename(old, tmp)
        try:
            os.rename(tmp, new)
        except BaseException:
            os.rename(tmp, old)
            raise
    else:
        os.rename(old, new)


def _rename_common(kind: str, root_real: str, old: Path, clean: str, resolver, dry_run: bool) -> dict:
    target = old.with_name(clean)
    if target.name == old.name:
        return {"dry_run": bool(dry_run), "no_change": True, "can_rename": False, "renamed": False,
                "locked": False, "lock": {"locked": False, "reason": None, "detail": ""}, "target": target}
    if os.path.lexists(target) and os.path.normcase(str(target)) != os.path.normcase(str(old)):
        raise FileExistsError(f"'{clean}' already exists here; choose another name.")
    lock = resolver(old if kind == "folder" else old.parent)
    if not lock.get("locked") and kind == "folder":
        lock = resolver(target)
    locked = bool(lock.get("locked"))
    if locked and not dry_run:
        raise PermissionError(lock.get("detail") or "This folder is in use.")
    return {"dry_run": bool(dry_run), "no_change": False, "locked": locked, "lock": lock, "can_rename": not locked,
            "renamed": False, "target": target}


def rename_log_file(outputs_root, rel_log: str, new_name: str, *, dry_run: bool = True, lock_resolver=None) -> dict:
    """Rename one Nexfocus log in place (same folder, never a move)."""
    root_real = os.path.realpath(str(outputs_root))
    log_path = resolve_under_outputs_root(root_real, rel_log)
    _clean_alias_check(root_real, rel_log, log_path)
    if _has_excluded_component(root_real, log_path):
        raise ValueError("Previews and staging folders are not served here.")
    if not is_nexfocus_log(log_path):
        raise ValueError("Not a Nexfocus log.")
    clean = _validate_single_name(new_name, is_log=True)
    resolver = _make_lock_resolver(root_real, lock_resolver)
    plan = _rename_common("log", root_real, log_path, clean, resolver, dry_run)
    target = plan.pop("target")
    result = {"old_rel_log": _rel_posix(root_real, log_path), "new_rel_log": _rel_posix(root_real, target)}
    result.update(plan)
    if dry_run or plan["no_change"]:
        return result
    _rename_in_place(log_path, target)
    result["renamed"] = True
    return result


def rename_log_folder(outputs_root, rel_dir: str, new_name: str, *, dry_run: bool = True, lock_resolver=None) -> dict:
    """Rename one sub-folder in place (same parent, never a move). The workspace folder itself is never renamed."""
    root_real = os.path.realpath(str(outputs_root))
    folder = resolve_under_outputs_root(root_real, rel_dir)
    _clean_alias_check(root_real, rel_dir, folder)
    if not folder.is_dir():
        raise ValueError("Folder not found.")
    if is_excluded_subdir_name(folder.name) or _has_excluded_component(root_real, folder / "_"):
        raise ValueError("Previews and staging folders cannot be renamed here.")
    clean = _validate_single_name(new_name)
    resolver = _make_lock_resolver(root_real, lock_resolver)
    plan = _rename_common("folder", root_real, folder, clean, resolver, dry_run)
    target = plan.pop("target")
    affected = 0
    if not plan["no_change"]:
        affected = sum(1 for p in _iter_log_files(str(folder)) if is_nexfocus_log(Path(p)))
    result = {"old_rel_dir": _rel_posix(root_real, folder), "new_rel_dir": _rel_posix(root_real, target), "affected_logs": affected}
    result.update(plan)
    if dry_run or plan["no_change"]:
        return result
    _rename_in_place(folder, target)
    result["renamed"] = True
    return result


def delete_empty_log(outputs_root, rel_log: str, *, dry_run: bool = True, lock_resolver=None, any_log: bool = False) -> dict:
    """Delete one Nexfocus log. Only a log with no entries unless ``any_log``; image files are never touched either way."""
    root_real = os.path.realpath(str(outputs_root))
    log_path = resolve_under_outputs_root(root_real, rel_log)
    _clean_alias_check(root_real, rel_log, log_path)
    if _has_excluded_component(root_real, log_path):
        raise ValueError("Previews and staging folders are not served here.")
    if not is_nexfocus_log(log_path):
        raise ValueError("Not a Nexfocus log.")
    src = _SrcLog(root_real, log_path)
    lock = _make_lock_resolver(root_real, lock_resolver)(log_path.parent)
    locked = bool(lock.get("locked"))
    empty = not src.entries
    result = {"rel_log": src.rel, "dry_run": bool(dry_run), "entries_count": len(src.entries), "empty": empty, "locked": locked,
              "lock": lock, "can_delete": bool((empty or any_log) and not locked), "deleted": False}
    if dry_run:
        return result
    if not empty and not any_log:
        raise ValueError("This log still has images; only empty logs are deleted.")
    if locked:
        raise PermissionError(lock.get("detail") or "This log's folder is in use.")
    os.unlink(log_path)
    if empty:
        _remove_empty_previews(log_path.parent)
    result["deleted"] = True
    return result


def delete_log_folder(outputs_root, rel_dir: str, *, dry_run: bool = True, confirm: bool = False, lock_resolver=None) -> dict:
    """Delete one sub-folder and everything in it. This is the one operation that deletes images, so applying needs ``confirm``."""
    root_real = os.path.realpath(str(outputs_root))
    folder = resolve_under_outputs_root(root_real, rel_dir)
    _clean_alias_check(root_real, rel_dir, folder)
    if not folder.is_dir():
        raise ValueError("Folder not found.")
    if os.path.normcase(str(folder)) == os.path.normcase(root_real):
        raise ValueError("The workspace folder itself is never deleted.")
    if is_excluded_subdir_name(folder.name) or _has_excluded_component(root_real, folder / "_"):
        raise ValueError("Previews and staging folders cannot be deleted here.")
    files = images = logs = 0
    for dirpath, dirnames, filenames in os.walk(str(folder)):
        for name in list(dirnames):
            if _is_link_like(os.path.join(dirpath, name)):
                raise ValueError("This folder contains a link or junction; remove that by hand first.")
        for name in filenames:
            full = os.path.join(dirpath, name)
            if _is_link_like(full):
                raise ValueError("This folder contains a link; remove that by hand first.")
            files += 1
            if any(is_excluded_subdir_name(part) for part in Path(dirpath).relative_to(folder).parts):
                continue  # previews and staging copies are not the images
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                images += 1
            elif name.lower().endswith(".html") and is_nexfocus_log(Path(full)):
                logs += 1
    lock = _make_lock_resolver(root_real, lock_resolver)(folder)
    locked = bool(lock.get("locked"))
    result = {"rel_dir": _rel_posix(root_real, folder), "dry_run": bool(dry_run), "files": files, "images": images, "logs": logs,
              "locked": locked, "lock": lock, "can_delete": not locked, "deleted": False}
    if dry_run:
        return result
    if locked:
        raise PermissionError(lock.get("detail") or "This folder is in use.")
    if not confirm:
        raise ValueError("Deleting a folder needs confirmation.")
    import shutil
    shutil.rmtree(str(folder))
    result["deleted"] = True
    return result
