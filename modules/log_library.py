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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

from modules.image_previews import (
    IMAGE_EXTENSIONS,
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
        id_m = _DIV_ID_RE.search(block)
        entry_id = id_m.group(1) if id_m else f"entry_{seq + 1}"
        img_m = _LINK_IMG_RE.search(block)
        image_rel = img_m.group(3) if img_m else None
        ts_m = _TIMESTAMP_RE.search(image_rel or entry_id)
        entries.append(
            LogEntry(
                entry_id=entry_id,
                block_html=block,
                source_dir=source_dir,
                image_rel=image_rel,
                timestamp=ts_m.group(1) if ts_m else None,
                chrono_seq=seq,
                outputs_root=outputs_root,
            )
        )
    return label, is_marked, entries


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


def resolve_entry_dimensions(entry: LogEntry, *, probe_header: bool = True) -> tuple[int | None, int | None]:
    """Width/height from the entry's Resolution metadata, else (optionally) the image header."""
    width, height = parse_resolution_text(entry.field("Resolution"))
    if width and height:
        return width, height
    if not probe_header:
        return None, None
    image_path = entry.image_path
    if image_path is None or not image_path.is_file():
        return None, None
    try:
        with Image.open(image_path) as img:  # header only; pixel data is not decoded
            return int(img.size[0]), int(img.size[1])
    except Exception:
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


def _preview_counts(entries: list[LogEntry]) -> tuple[int, int, int]:
    present = fresh = 0
    for entry in entries:
        image_path = entry.image_path
        if image_path is None or not image_path.is_file():
            continue
        present += 1
        if is_preview_fresh(image_path):
            fresh += 1
    return present, fresh, present - fresh


def discover_logs(outputs_root, *, lock_resolver=None) -> list[dict]:
    """Find Nexfocus logs under ``outputs_root`` (newest folders first) with counts and lock state."""
    root_real = os.path.realpath(str(outputs_root))
    root_path = Path(root_real)
    resolver = _make_lock_resolver(outputs_root, lock_resolver)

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
        present, fresh, missing = _preview_counts(entries)
        models = {entry.field("Base Model") for entry in entries if entry.field("Base Model")}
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

    out_entries = []
    for entry in entries:
        meta = entry.metadata_map()
        image_path = entry.image_path
        image_exists = bool(image_path is not None and image_path.is_file())
        width, height = resolve_entry_dimensions(entry, probe_header=probe_headers)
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
                "has_preview": bool(image_exists and is_preview_fresh(image_path)),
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
    started = time.monotonic()
    rel_targets = _as_target_tuple(rel_targets)
    status = {
        "state": "running",
        "targets": list(rel_targets),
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

    images = collect_folder_backfill_images(outputs_root, rel_targets)
    status["total"] = len(images)
    notify()

    for rel, path in images:
        if cancel_event is not None and cancel_event.is_set():
            status["state"] = "cancelled"
            notify()
            return _detached(status)
        status["current_folder"] = _rel_posix(os.path.realpath(str(outputs_root)), path.parent)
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
        targets = _as_target_tuple(rel_targets)
        with self._lock:
            if self._is_running():
                return dict(self.status(), started=False, already_running=True)
            root_real = os.path.realpath(str(outputs_root))
            for rel in targets:  # reject bad targets before any thread starts
                _resolve_backfill_target(root_real, rel)
            self._cancel_event = threading.Event()
            cancel_event = self._cancel_event
            self._status = {"state": "running", "targets": list(targets), "done": 0, "total": 0, "created": 0,
                            "skipped": 0, "failed": 0, "errors": [], "current_folder": "", "current_file": "",
                            "elapsed_sec": 0.0, "cancel_requested": False}

            def on_progress(snapshot):
                with self._lock:
                    self._status = snapshot

            def run():
                try:
                    final = backfill_targets_sync(outputs_root, targets, force=force,
                                                  cancel_event=cancel_event, progress_cb=on_progress)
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
