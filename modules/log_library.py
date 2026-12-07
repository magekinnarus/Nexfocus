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

import html
import os
import re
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


def discover_logs(outputs_root, *, lock_resolver=None) -> list[dict]:
    """Find Nexfocus logs under ``outputs_root`` (newest folders first) with counts and lock state."""
    root_real = os.path.realpath(str(outputs_root))
    root_path = Path(root_real)
    resolver = _make_lock_resolver(outputs_root, lock_resolver)

    cache = _FolderPreviewCache(root_real)
    found = []
    for html_path in _iter_log_files(root_real):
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

    results = []
    for path, label, is_marked, entries in found:
        rel_log = _rel_posix(root_real, path)
        rel_dir = _rel_posix(root_real, path.parent)
        sole = path.name.lower() == "log.html" and per_dir[os.path.normcase(str(path.parent))] == 1
        present, fresh, missing = _preview_counts(entries, cache)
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
                "previews_missing": missing,
                "lock": resolver(path.parent),
            }
        )
    results.sort(key=lambda item: item["rel_log"], reverse=True)
    return results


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
