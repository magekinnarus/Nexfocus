"""FastAPI routes behind the main-panel ``Logs`` tab.

Every path the client sends is resolved with ``log_library.resolve_under_outputs_root`` (canonical
containment) and refused when any directory component is ``previews`` or ``staging``. Heavy imports
(``modules.config``, ``modules.staging_api``) are lazy so a router built with injected roots stays cheap.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse

from modules.image_previews import IMAGE_EXTENSIONS, resolve_display_image_path
from modules.log_library import (
    PreviewBackfillManager,
    _CONTROL_CHARS_RE,
    _has_excluded_component,
    _is_inside_or_equal,
    _make_lock_resolver,
    clean_missing_entries,
    delete_empty_log,
    delete_log_folder,
    discover_logs_and_unlogged,
    fix_log_chronological,
    is_nexfocus_log,
    read_log_entries,
    rename_log_file,
    rename_log_folder,
    resolve_under_outputs_root,
    stat_log_file,
    sync_unlogged_images,
    transfer_log_entries,
)


_ROOT_ID_RE = re.compile(r"^r_[0-9a-f]{8}$")
_DEFAULT_ROOTS_FILE = Path(__file__).resolve().parents[1] / "user_data" / "log_panel_roots.json"


def _default_outputs_root() -> str:
    import modules.config
    return modules.config.path_outputs


def _default_staging_dir() -> str:
    from modules.staging_api import get_staging_dir
    return get_staging_dir()


def _quote(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


def _positive_int(value) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _string_list(value, field: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise HTTPException(status_code=400, detail=f"'{field}' must be a non-empty list of paths.")
    cleaned = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise HTTPException(status_code=400, detail=f"'{field}' must contain non-empty path strings.")
        cleaned.append(item)
    return cleaned


def _with_display_paths(items: list[dict]) -> list[dict]:
    """Add ``display_path``: the folder when it holds one ``log.html`` (``rel_dir or rel_log``), else the log path."""
    per_dir: dict[str, int] = {}
    for item in items:
        per_dir[item["rel_dir"]] = per_dir.get(item["rel_dir"], 0) + 1
    for item in items:
        sole = os.path.basename(item["rel_log"]).lower() == "log.html" and per_dir[item["rel_dir"]] == 1
        item["display_path"] = (item["rel_dir"] or item["rel_log"]) if sole else item["rel_log"]
    return items


def _preflight_decodable(files: list[tuple[str, Path]]) -> None:
    """Reject the whole batch if any member is unreadable or not a decodable image (bounded memory: one at a time)."""
    from PIL import Image

    for rel, full in files:
        try:
            with Image.open(full) as img:
                img.verify()
        except OSError as exc:
            if not full.is_file():
                raise HTTPException(status_code=404, detail=f"File not readable: {rel}") from exc
            raise HTTPException(status_code=400, detail=f"Invalid image payload for {rel}: {exc}") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload for {rel}: {exc}") from exc


def _rollback(promoted: list[str], tmp_dir: str | None) -> list[str]:
    """Remove only what this request created (reserved final names and its own temp folder); return any failures."""
    errors: list[str] = []
    for path in promoted:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            errors.append(f"{os.path.basename(path)}: {exc}")
    if tmp_dir:
        try:
            shutil.rmtree(tmp_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            errors.append(f"{os.path.basename(tmp_dir)}: {exc}")
    return errors


def _promote(staging_dir: str, filename: str, tmp_path: str, promoted: list[str]) -> str:
    """Move ``tmp_path`` to a final name in ``staging_dir`` that this request reserved exclusively."""
    stem, ext = os.path.splitext(filename)
    candidate = filename
    while True:
        dst = os.path.join(staging_dir, candidate)
        try:
            os.close(os.open(dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:  # another request owns this name: never overwrite it
            candidate = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
            continue
        break
    promoted.append(dst)  # owned from the moment it is reserved, so a failed replace is still cleaned up
    os.replace(tmp_path, dst)
    return os.path.basename(dst)


def _display_path_for_log(root: str, rel_log: str, rel_dir: str, folder_cache: dict[str, bool]) -> str:
    """``display_path`` for one log, scanning only its own folder (same rule as ``_with_display_paths``)."""
    if os.path.basename(rel_log).lower() != "log.html":
        return rel_log
    parent = os.path.dirname(os.path.join(root, rel_log))
    if parent not in folder_cache:
        folder_cache[parent] = False
        own = os.path.basename(rel_log)
        try:
            with os.scandir(parent) as it:
                names = sorted(e.name for e in it if e.name != own and e.name.lower().endswith(".html")
                               and e.name.lower() != "index.html")
        except OSError:
            names = []
        for name in names:
            rel_other = f"{rel_dir}/{name}" if rel_dir else name
            try:
                other = resolve_under_outputs_root(root, rel_other)
            except ValueError:
                continue
            if not _has_excluded_component(root, other) and other.is_file() and is_nexfocus_log(other):
                folder_cache[parent] = True
                break
    return rel_log if folder_cache[parent] else (rel_dir or rel_log)


class _RootsStore:
    """The extra workspace folders (never the primary outputs folder), kept in a small JSON file or in memory only."""

    def __init__(self, path: str | Path | None = None):
        self.lock = threading.RLock()
        self._path = Path(path) if path is not None else None
        self._roots: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if self._path is None:
            return []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        roots, seen = [], set()
        for item in data.get("roots", []) if isinstance(data, dict) else []:
            if (isinstance(item, dict) and isinstance(item.get("id"), str) and _ROOT_ID_RE.match(item["id"])
                    and isinstance(item.get("path"), str) and item["path"] and item["id"] not in seen):
                seen.add(item["id"])
                roots.append({"id": item["id"], "path": item["path"], "label": str(item.get("label") or "")})
        return roots

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(f".{self._path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps({"roots": self._roots}, indent=2), encoding="utf-8")
            os.replace(tmp, self._path)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def items(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self._roots]

    def add(self, path: str, label: str) -> dict:
        with self.lock:
            used = {r["id"] for r in self._roots}
            root_id = "r_" + uuid.uuid4().hex[:8]
            while root_id in used:
                root_id = "r_" + uuid.uuid4().hex[:8]
            item = {"id": root_id, "path": path, "label": label}
            self._roots.append(item)
            try:
                self._save()
            except OSError:
                self._roots.pop()
                raise
            return dict(item)

    def remove(self, root_id: str) -> bool:
        with self.lock:
            kept = [r for r in self._roots if r["id"] != root_id]
            if len(kept) == len(self._roots):
                return False
            previous, self._roots = self._roots, kept
            try:
                self._save()
            except OSError:
                self._roots = previous
                raise
            return True


_PICK_FOLDER_SCRIPT = """
import sys
try:
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
except Exception:
    print("NOTK")
    sys.exit(0)
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update()
options = {"title": "Add a folder of logs", "mustexist": True}
if len(sys.argv) > 1 and sys.argv[1]:
    options["initialdir"] = sys.argv[1]
chosen = filedialog.askdirectory(parent=root, **options)
root.destroy()
print("PATH:" + (chosen or ""))
"""


def _run_native_folder_dialog(initial: str | None = None) -> dict:
    """Open the operating system's own folder dialog on this computer (a separate process, so Tk never shares
    this server's threads) and return ``{"available": bool, "path": str | None}``. Not available without a screen
    (Colab, a Linux server) or without tkinter; the panel then falls back to its in-page folder list."""
    if os.name != "nt" and sys.platform != "darwin" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return {"available": False, "path": None}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run([sys.executable, "-c", _PICK_FOLDER_SCRIPT, initial or ""], capture_output=True, text=True,
                              timeout=600, creationflags=flags)
    except subprocess.TimeoutExpired:
        return {"available": True, "path": None}
    except OSError:
        return {"available": False, "path": None}
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    if not last.startswith("PATH:"):
        return {"available": False, "path": None}
    chosen = last[len("PATH:"):].strip()
    return {"available": True, "path": os.path.normpath(chosen) if chosen else None}


_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


def _host_of(value: str, *, url: bool = False, bare_ip: bool = False) -> str:
    """Hostname of a Host header, Forwarded host, or origin URL (``host:port``, ``[::1]:port``, ``scheme://host/..``)."""
    text = (value or "").strip().lower()
    if _CONTROL_CHARS_RE.search(text):
        return ""
    if bare_ip and text == "::1":
        return text
    try:
        parsed = urllib.parse.urlsplit(text if url else "//" + text)
        if (url and parsed.scheme not in ("http", "https")) or (not url and (parsed.path or parsed.query or parsed.fragment)):
            return ""
        if not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?", parsed.netloc):
            return ""
        parsed.port  # validate numeric port range, including authorities inside Origin/Referer URLs
        return parsed.hostname or ""
    except ValueError:
        return ""


def _is_local_picker_request(request: Request) -> bool:
    """True only for a request made on the computer itself: loopback peer, loopback Host, and no sign of a proxy
    forwarding someone else (a tunnel to a loopback server presents a loopback peer but a public Host)."""
    peer = (request.client.host if request.client else "").strip().lower()
    if peer not in _LOOPBACK_HOSTS:
        return False
    headers = request.headers
    hosts = headers.getlist("host")
    if len(hosts) != 1 or _host_of(hosts[0]) not in _LOOPBACK_HOSTS:
        return False
    for name in ("x-forwarded-for", "x-real-ip", "x-forwarded-host"):
        if name in headers:
            parts = [p for value in headers.getlist(name) for p in value.split(",")]
            if not parts or any(_host_of(p, bare_ip=name != "x-forwarded-host") not in _LOOPBACK_HOSTS for p in parts):
                return False
    for value in headers.getlist("forwarded"):
        for part in value.replace(";", ",").split(","):
            key, separator, val = part.strip().partition("=")
            if not separator or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9a-zA-Z-]+", key) or not re.fullmatch(r'[^"\s,;=]+|"[^"\\]+"', val.strip()):
                return False
            if key.lower() in ("for", "host") and _host_of(val.strip().strip('"'), bare_ip=key.lower() == "for") not in _LOOPBACK_HOSTS:
                return False
    for name in ("origin", "referer"):
        if any(_host_of(value, url=True) not in _LOOPBACK_HOSTS for value in headers.getlist(name)):
            return False
    return True


def _not_locked(_target_dir) -> dict:
    return {"locked": False, "reason": None, "detail": ""}


def _invalidate_logger_cache(log_path: Path) -> None:
    """Forget a rewritten log in the running app's log writer, so a later image cannot bring removed entries back."""
    logger = sys.modules.get("modules.private_logger")
    if logger is not None:
        try:
            logger.invalidate_log_cache(log_path)
        except Exception:
            pass


def _invalidate_logger_cache_under(folder_path: Path | str) -> None:
    """Forget every cached log inside a renamed folder in the running app's log writer."""
    logger = sys.modules.get("modules.private_logger")
    if logger is not None:
        try:
            logger.invalidate_log_cache_under(folder_path)
        except Exception:
            pass


def create_log_panel_router(
    outputs_root_fn: Callable[[], Any] | None = None,
    backfill_manager: PreviewBackfillManager | None = None,
    lock_resolver=None,
    staging_dir_fn: Callable[[], str] | None = None,
    roots_store_path: str | Path | None = None,
    native_picker_fn: Callable[[str | None], dict] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/logs", tags=["logs"])
    manager = backfill_manager if backfill_manager is not None else PreviewBackfillManager()
    # Test isolation: an injected outputs root without a store path keeps the extra folders in memory only, so a
    # router built for a test never reads or writes the real user_data/log_panel_roots.json.
    if roots_store_path is not None:
        store = _RootsStore(roots_store_path)
    elif outputs_root_fn is not None:
        store = _RootsStore(None)
    else:
        store = _RootsStore(_DEFAULT_ROOTS_FILE)

    def _root() -> str:
        return os.path.realpath(str((outputs_root_fn or _default_outputs_root)()))

    def _roots_table() -> list[dict]:
        main = _root()
        table = [{"id": "main", "label": os.path.basename(main.rstrip("\\/")) or "outputs", "path": main,
                  "is_primary": True, "removable": False}]
        # A saved folder can come to overlap the primary folder (the Output Folder changed after it was saved) or an
        # earlier saved folder. Such a folder is shadowed at runtime: it lists nothing and every scoped route refuses it,
        # so no log appears twice and no lock can be bypassed. The saved entry stays until the user removes it.
        active = [os.path.normcase(main)]
        for item in store.items():
            cmp = os.path.normcase(os.path.realpath(item["path"]))
            overlap = next((i for i, other in enumerate(active) if _is_inside_or_equal(other, cmp) or _is_inside_or_equal(cmp, other)), None)
            entry = {"id": item["id"], "label": item["label"] or os.path.basename(item["path"].rstrip("\\/")) or item["path"],
                     "path": item["path"], "is_primary": False, "removable": True, "conflict": overlap is not None}
            if overlap is None:
                active.append(cmp)
            elif overlap == 0:
                entry["conflict_error"] = "Overlaps the primary outputs folder; disabled until removed or the output path changes."
            else:
                entry["conflict_error"] = "Overlaps another workspace folder; disabled until removed."
            table.append(entry)
        return table

    def _root_info(item: dict, count: int = 0) -> dict:
        info = dict(item)
        conflict = bool(info.pop("conflict_error", None)) or bool(info.get("conflict"))
        error = item.get("conflict_error")
        exists = os.path.isdir(item["path"])
        if not conflict:
            error = None if exists else "Folder not found"
        info.update(exists=exists, conflict=conflict, error=error, count=count)
        return info

    def _lookup(root_id: str, *, allow_conflict: bool = False) -> dict:
        for item in _roots_table():
            if item["id"] == root_id:
                if item.get("conflict") and not allow_conflict:
                    raise HTTPException(status_code=409, detail=item.get("conflict_error") or "This workspace folder is disabled.")
                return item
        raise HTTPException(status_code=400, detail="Unknown workspace folder.")

    def _split(spec: str) -> tuple[str, str]:
        """``(root_id, rel)``: an unprefixed path is the primary folder; ``id::rel`` must name a registered folder."""
        if "::" in spec:
            root_id, rel = spec.split("::", 1)
            _lookup(root_id)
            return root_id, rel
        return "main", spec

    def _root_path(root_id: str) -> str:
        item = _lookup(root_id)
        return item["path"] if item["is_primary"] else os.path.realpath(item["path"])

    def _scope(root_id: str, rel: str) -> str:
        return rel if root_id == "main" else f"{root_id}::{rel}"

    def _lock_for(root_id: str):
        """An injected resolver applies to every folder. Otherwise only the primary outputs folder can be locked:
        the generator and the Output Folder box never write anywhere else, so extra folders are never in use."""
        if lock_resolver is not None:
            return lock_resolver
        if root_id == "main":
            return None
        _lookup(root_id)  # independently refuse conflicting/unknown roots, even if an earlier route check is missed
        return _not_locked

    def _checked_file(root: str, rel_path: str, *, extensions=None) -> Path:
        """Canonical existing file inside the root, outside previews/staging, with an allowed extension."""
        try:
            path = resolve_under_outputs_root(root, rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if _has_excluded_component(root, path):
            raise HTTPException(status_code=403, detail="Previews and staging folders are not served here.")
        if extensions is not None and path.suffix.lower() not in extensions:
            raise HTTPException(status_code=400, detail="Unsupported file type.")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        return path

    def _discover(root: str, resolver=None) -> tuple[list[dict], list[dict]]:
        """Discovered logs that pass the same canonical policy as the file routes.

        ``discover_logs`` prunes ``previews``/``staging`` by directory name only, so an in-root junction with an
        ordinary name (or a file link leaving the root) can still surface a candidate the direct routes refuse.
        Drop those before ``display_path`` is computed so the names stay unambiguous for what is retained.
        """
        retained = []
        logs, unlogged = discover_logs_and_unlogged(root, lock_resolver=resolver)  # one walk of the root
        for item in logs:
            try:
                canonical = resolve_under_outputs_root(root, item["rel_log"])
            except ValueError:
                continue
            if _has_excluded_component(root, canonical) or not canonical.is_file():
                continue
            retained.append(item)
        return _with_display_paths(retained), unlogged

    @router.get("/list")
    def list_logs() -> dict[str, Any]:
        roots_out: list[dict] = []
        logs: list[dict] = []
        unlogged_folders: list[dict] = []
        for item in _roots_table():
            info = _root_info(item)
            if info["exists"] and not info["conflict"]:
                try:
                    found, bare = _discover(os.path.realpath(item["path"]), _lock_for(item["id"]))
                except OSError as exc:
                    info["exists"], info["error"] = False, f"Folder not readable: {exc}"
                    found, bare = [], []
                for folder in bare:
                    folder["root_id"], folder["root_label"] = item["id"], item["label"]
                    folder["folder"] = _scope(item["id"], folder["rel_dir"])
                    unlogged_folders.append(folder)
                for log in found:
                    log["root_id"], log["root_label"] = item["id"], item["label"]
                    log["rel_log"] = _scope(item["id"], log["rel_log"])
                    thumb = log.pop("thumb", None)
                    log["thumb_url"] = f"/api/logs/image?path={_quote(_scope(item['id'], thumb))}&preview=1" if thumb else None
                    if log["rel_dir"]:
                        log["rel_dir"] = _scope(item["id"], log["rel_dir"])
                    logs.append(log)
                info["count"] = len(found)
            roots_out.append(info)
        return {"roots": roots_out, "logs": logs, "count": len(logs), "unlogged_folders": unlogged_folders,
                "backfill": manager.status()}

    @router.get("/roots")
    def get_roots() -> dict[str, Any]:
        return {"roots": [_root_info(item) for item in _roots_table()]}

    @router.post("/roots")
    def add_root(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        raw = payload.get("path")
        if not isinstance(raw, str) or not raw.strip():
            raise HTTPException(status_code=400, detail="A folder path is required.")
        if _CONTROL_CHARS_RE.search(raw):
            raise HTTPException(status_code=400, detail="Path must not contain control characters.")
        path = raw.strip().strip('"')
        if not os.path.isabs(path):
            raise HTTPException(status_code=400, detail="Use the full path of the folder.")
        if not os.path.isdir(path):
            raise HTTPException(status_code=400, detail="Folder not found.")
        real = os.path.realpath(path)
        new_cmp = os.path.normcase(real)
        label_raw = payload.get("label")
        label = _CONTROL_CHARS_RE.sub("", label_raw).strip()[:60] if isinstance(label_raw, str) else ""
        with store.lock:
            for item in _roots_table():
                other = os.path.normcase(os.path.realpath(item["path"]))
                if _is_inside_or_equal(other, new_cmp) or _is_inside_or_equal(new_cmp, other):
                    raise HTTPException(status_code=400, detail=f"That folder overlaps '{item['label']}', which is already in the workspace.")
            try:
                added = store.add(real, label or os.path.basename(real.rstrip("\\/")) or real)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"Could not save the workspace folders: {exc}") from exc
        return {"root": _root_info(dict(added, is_primary=False, removable=True)), "roots": [_root_info(i) for i in _roots_table()]}

    @router.delete("/roots/{root_id}")
    def remove_root(root_id: str) -> dict[str, Any]:
        if root_id == "main":
            raise HTTPException(status_code=400, detail="The outputs folder cannot be removed.")
        try:
            removed = store.remove(root_id)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not save the workspace folders: {exc}") from exc
        if not removed:
            raise HTTPException(status_code=404, detail="Unknown workspace folder.")
        return {"removed": root_id, "roots": [_root_info(i) for i in _roots_table()]}  # never touches files on disk

    @router.get("/browse")
    def browse(path: str | None = Query(default=None)) -> dict[str, Any]:
        """Read-only folder-name browser for the Add Folder dialog; lists immediate subfolders only, never files."""
        if path is None or not path.strip():
            starts: list[dict] = []
            seen: set[str] = set()

            def offer(name: str, where: str) -> None:
                key = os.path.normcase(where)
                if key not in seen and os.path.isdir(where):
                    seen.add(key)
                    starts.append({"name": name, "path": where})

            main = _root()
            offer("Above outputs", os.path.dirname(main))
            if os.name == "nt":
                for letter in string.ascii_uppercase:
                    offer(f"{letter}:\\", f"{letter}:\\")
            else:
                for where in ("/content/drive/MyDrive", "/content/drive", "/content", "/"):
                    offer(where, where)
            for item in store.items():
                offer(item["label"] or item["path"], item["path"])
            return {"path": None, "parent": None, "dirs": starts}
        if _CONTROL_CHARS_RE.search(path):
            raise HTTPException(status_code=400, detail="Path must not contain control characters.")
        cleaned = path.strip().strip('"')
        if not os.path.isabs(cleaned) or not os.path.isdir(cleaned):
            raise HTTPException(status_code=400, detail="Folder not found.")
        real = os.path.realpath(cleaned)
        dirs: list[dict] = []
        try:
            with os.scandir(real) as it:
                for entry in it:
                    try:
                        if entry.is_dir():
                            dirs.append({"name": entry.name, "path": os.path.join(real, entry.name)})
                    except OSError:
                        continue
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Folder not readable: {exc}") from exc
        dirs.sort(key=lambda d: d["name"].casefold())
        above = os.path.dirname(real)  # a drive root is its own dirname: no parent, the panel goes back to the places list
        parent = above if above and os.path.normcase(above) != os.path.normcase(real) else None
        return {"path": real, "parent": parent, "dirs": dirs}

    @router.post("/pick-folder")
    def pick_folder(request: Request, payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Show the computer's own folder dialog and return the chosen path (Add still validates it).

        Only the computer the server runs on can answer it, so a request from anywhere else is refused.
        """
        if native_picker_fn is None and not _is_local_picker_request(request):
            raise HTTPException(status_code=403, detail="The folder dialog is only available on the computer running Nexfocus.")
        initial = (payload or {}).get("initial")
        initial = initial.strip().strip('"') if isinstance(initial, str) and not _CONTROL_CHARS_RE.search(initial) else ""
        if not (initial and os.path.isabs(initial) and os.path.isdir(initial)):
            initial = ""
        result = (native_picker_fn or _run_native_folder_dialog)(initial or None)
        return {"available": bool(result.get("available")), "path": result.get("path")}

    @router.post("/entries")
    def load_entries(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        requested = payload.get("logs", payload.get("rel_log"))
        specs = _string_list(requested, "logs")
        preserve_order = bool(payload.get("preserve_order", True))
        probe_headers = bool(payload.get("probe_headers", True))
        folder_cache: dict[str, bool] = {}  # parent folder -> "holds another retained log", one scan per folder
        has_extras = bool(store.items())

        summaries: list[dict] = []
        entries: list[dict] = []
        seen: set[str] = set()
        for spec in specs:
            root_id, rel_log = _split(spec)
            root = _root_path(root_id)
            root_label = _lookup(root_id)["label"]
            try:
                if _has_excluded_component(root, resolve_under_outputs_root(root, rel_log)):
                    raise HTTPException(status_code=403, detail="Previews and staging folders are not served here.")
                stat_before = stat_log_file(root, rel_log)  # taken before the read: a write in between shows up as a change on the next poll
                loaded = read_log_entries(root, rel_log, preserve_order=preserve_order,
                                          probe_headers=probe_headers, lock_resolver=_lock_for(root_id))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(status_code=404, detail=f"Log not readable: {exc}") from exc
            canonical = _scope(root_id, loaded["rel_log"])
            if canonical in seen:
                continue
            seen.add(canonical)
            display = _display_path_for_log(root, loaded["rel_log"], loaded["rel_dir"], folder_cache)
            shown = f"{root_label} / {display}" if has_extras else display
            raw_log_url = (f"/api/logs/raw/{_quote(loaded['rel_log'])}" if root_id == "main"
                           else f"/api/logs/raw-root/{root_id}/{_quote(loaded['rel_log'])}")
            missing = 0
            for entry in loaded["entries"]:
                entry["source_log"] = canonical
                entry["source_display"] = shown
                entry["raw_log_url"] = raw_log_url
                width, height = _positive_int(entry.get("width")), _positive_int(entry.get("height"))
                entry["resolution_key"] = f"{width}x{height}" if width and height else "unknown"
                image_rel = entry.get("image_rel")
                if entry.get("image_exists") and image_rel:
                    image_rel = entry["image_rel"] = _scope(root_id, image_rel)
                    entry["preview_url"] = f"/api/logs/image?path={_quote(image_rel)}&preview=1"
                    entry["full_url"] = f"/api/logs/image?path={_quote(image_rel)}&preview=0"
                else:
                    missing += 1
                    entry["preview_url"] = None
                    entry["full_url"] = None
                entries.append(entry)
            summaries.append({
                "rel_log": canonical,
                "rel_dir": _scope(root_id, loaded["rel_dir"]) if loaded["rel_dir"] else "",
                "root_id": root_id,
                "root_label": root_label,
                "display_path": display,
                "label": loaded["label"],
                "chronological": loaded["chronological"],
                "lock": loaded["lock"],
                "stat": stat_before,
                "entries_count": len(loaded["entries"]),
                "images_missing": missing,
                "raw_log_url": raw_log_url,
            })

        buckets: dict[str, dict] = {}
        for entry in entries:
            key = entry["resolution_key"]
            bucket = buckets.get(key)
            if bucket is None:
                bucket = buckets[key] = {"key": key, "width": entry["width"] if key != "unknown" else None,
                                         "height": entry["height"] if key != "unknown" else None, "count": 0}
            bucket["count"] += 1
        resolutions = sorted(buckets.values(), key=lambda b: (b["key"] == "unknown", -b["count"], b["key"]))
        return {"logs": summaries, "entries": entries, "total": len(entries), "resolutions": resolutions}

    @router.post("/stat")
    def stat_logs(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Drive-safe change probe for loaded logs: one ``os.stat`` per log, no directory walk, no file read."""
        payload = payload or {}
        specs = _string_list(payload.get("logs"), "logs")
        out: dict[str, dict] = {}
        resolvers: dict[str, Any] = {}
        for spec in specs:
            root_id, rel_log = _split(spec)
            root = _root_path(root_id)
            try:
                info = stat_log_file(root, rel_log)
                log_path = resolve_under_outputs_root(root, rel_log)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if root_id not in resolvers:
                resolvers[root_id] = _make_lock_resolver(root, _lock_for(root_id))
            info["lock"] = resolvers[root_id](log_path.parent)
            canonical_rel = os.path.relpath(str(log_path), os.path.realpath(root)).replace(os.sep, "/")
            out[_scope(root_id, canonical_rel)] = info
        return {"logs": out}

    @router.get("/image")
    def get_image(path: str = Query(...), preview: bool = Query(default=True), root: str | None = Query(default=None)):
        spec = f"{root}::{path}" if root and "::" not in path else path
        root_id, rel = _split(spec)
        full = _checked_file(_root_path(root_id), rel, extensions=IMAGE_EXTENSIONS)
        resolved, is_preview = resolve_display_image_path(full, prefer_preview=preview)
        if resolved is None:
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(resolved, headers={"X-Nex-Is-Preview": "1" if is_preview else "0",
                                               "Cache-Control": "no-cache"})

    def _serve_raw(root: str, rel_path: str):
        try:
            candidate = resolve_under_outputs_root(root, rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        suffix = candidate.suffix.lower()
        if suffix == ".html":
            path = _checked_file(root, rel_path, extensions={".html"})
            if not is_nexfocus_log(path):
                raise HTTPException(status_code=400, detail="Not a Nexfocus log.")
            return FileResponse(path, media_type="text/html", headers={"Cache-Control": "no-cache",
                                                                       "X-Content-Type-Options": "nosniff"})
        path = _checked_file(root, rel_path, extensions=IMAGE_EXTENSIONS)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    @router.get("/raw/{rel_path:path}")
    def get_raw(rel_path: str):
        return _serve_raw(_root(), rel_path)

    @router.get("/raw-root/{root_id}/{rel_path:path}")
    def get_raw_root(root_id: str, rel_path: str):
        return _serve_raw(_root_path(root_id), rel_path)

    @router.post("/backfill")
    def start_backfill(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        targets = _string_list(payload.get("targets"), "targets")
        force = bool(payload.get("force", False))
        groups: dict[str, tuple[str, list[str]]] = {}
        try:
            for spec in targets:
                root_id, rel = _split(spec)
                root = _root_path(root_id)
                if not resolve_under_outputs_root(root, rel).exists():
                    raise ValueError(f"Target not found: {spec}")
                groups.setdefault(root_id, (root, []))[1].append(rel)
            if list(groups) == ["main"] and not any("::" in t for t in targets):
                return manager.start(groups["main"][0], targets, force=force)
            return manager.start_scoped(list(groups.values()), force=force, targets_display=targets)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/backfill/status")
    def backfill_status() -> dict[str, Any]:
        return manager.status()

    @router.post("/backfill/cancel")
    def backfill_cancel() -> dict[str, Any]:
        cancelled = manager.cancel()
        return {"cancelled": cancelled, "status": manager.status()}

    @router.post("/clean-missing")
    def clean_missing(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Remove the entries whose image file is gone. ``dry_run`` (the default) reports and changes nothing."""
        payload = payload or {}
        specs = list(dict.fromkeys(_string_list(payload.get("logs"), "logs")))
        dry_run = bool(payload.get("dry_run", True))
        orphans = bool(payload.get("clean_orphan_previews", False))
        backup = bool(payload.get("create_backup", True))
        plan: list[tuple[str, str, str]] = []
        for spec in specs:
            root_id, rel = _split(spec)
            plan.append((spec, root_id, rel))

        def run(root_id: str, rel: str, *, dry: bool) -> dict:
            root = _root_path(root_id)
            try:
                result = clean_missing_entries(root, rel, dry_run=dry, create_backup=backup, clean_orphan_previews=orphans,
                                               lock_resolver=_lock_for(root_id))
            except PermissionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(status_code=404, detail=f"Log not readable: {exc}") from exc
            if result["rewritten"]:
                _invalidate_logger_cache(resolve_under_outputs_root(root, rel))
            return result

        previews = [(spec, root_id, run(root_id, rel, dry=True)) for spec, root_id, rel in plan]  # validates every path first
        if not dry_run:
            busy = [spec for spec, _, result in previews if result["locked"]]
            if busy:  # nothing has been changed yet: one locked log refuses the whole request
                raise HTTPException(status_code=409, detail="These logs are in use by the current Output Folder or a queued or running task: "
                                    + ", ".join(busy))
            previews = [(spec, root_id, run(root_id, rel, dry=False)) for spec, root_id, rel in plan]
        results = []
        totals = {"removed": 0, "kept": 0, "cross_folder_missing": 0, "orphan_previews": 0, "orphan_previews_removed": 0, "locked_logs": 0}
        for spec, root_id, result in previews:
            result["rel_log"] = _scope(root_id, result["rel_log"])
            results.append(result)
            for key in ("removed", "kept", "cross_folder_missing", "orphan_previews", "orphan_previews_removed"):
                totals[key] += result[key]
            totals["locked_logs"] += 1 if result["locked"] else 0
        return {"dry_run": dry_run, "results": results, "totals": totals}

    @router.post("/sync-unlogged")
    def sync_unlogged(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Add images no log shows to a log (new or existing) from their embedded metadata. ``dry_run`` is the default."""
        payload = payload or {}
        folder_spec = payload.get("folder", "")
        if not isinstance(folder_spec, str):
            raise HTTPException(status_code=400, detail="'folder' must be a path string.")
        root_id, rel = _split(folder_spec)
        root = _root_path(root_id)
        target = payload.get("target_log")
        if target is not None and target != "__new__":
            if not isinstance(target, str) or not target.strip():
                raise HTTPException(status_code=400, detail="'target_log' must be a log path or '__new__'.")
            target_root, target = _split(target)
            if target_root != root_id:
                raise HTTPException(status_code=400, detail="The chosen log is in a different workspace folder.")
        dry_run = bool(payload.get("dry_run", True))
        try:
            result = sync_unlogged_images(root, rel, target_log=target, dry_run=dry_run,
                                          include_no_metadata=bool(payload.get("include_no_metadata", False)),
                                          create_backup=bool(payload.get("create_backup", True)),
                                          lock_resolver=_lock_for(root_id))
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=404, detail=f"Folder not readable: {exc}") from exc
        if result["written"] and result.get("rel_log"):
            _invalidate_logger_cache(resolve_under_outputs_root(root, result["rel_log"]))
        result["folder"] = _scope(root_id, result["folder"])
        result["root_id"] = root_id
        result["available_logs"] = [_scope(root_id, name) for name in result["available_logs"]]
        for key in ("target_log", "rel_log"):
            if result.get(key):
                result[key] = _scope(root_id, result[key])
        return result

    @router.post("/fix-chronological")
    def fix_chronological(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Rewrite legacy newest-first or out-of-order logs chronologically. ``dry_run`` (the default) changes nothing."""
        payload = payload or {}
        specs = list(dict.fromkeys(_string_list(payload.get("logs"), "logs")))
        dry_run = bool(payload.get("dry_run", True))
        backup = bool(payload.get("create_backup", True))
        plan = [(spec, *_split(spec)) for spec in specs]

        def run(root_id: str, rel: str, *, dry: bool) -> dict:
            root = _root_path(root_id)
            try:
                result = fix_log_chronological(root, rel, dry_run=dry, create_backup=backup, lock_resolver=_lock_for(root_id))
            except PermissionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:  # includes a log that is not strict UTF-8
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(status_code=404, detail=f"Log not readable: {exc}") from exc
            if result["rewritten"]:
                _invalidate_logger_cache(resolve_under_outputs_root(root, rel))
            return result

        previews = [(root_id, run(root_id, rel, dry=True)) for _, root_id, rel in plan]  # validates every log first
        if not dry_run:
            busy = [spec for (spec, _, _), (_, result) in zip(plan, previews) if result["locked"]]
            if busy:  # nothing has been changed yet: one locked log refuses the whole request
                raise HTTPException(status_code=409, detail="These logs are in use by the current Output Folder or a queued or running task: "
                                    + ", ".join(busy))
            previews = [(root_id, run(root_id, rel, dry=False)) for _, root_id, rel in plan]
        results = []
        totals = {"fixed": 0, "already_chronological": 0, "locked_logs": 0}
        for root_id, result in previews:
            result["rel_log"] = _scope(root_id, result["rel_log"])
            results.append(result)
            totals["fixed"] += 1 if result["rewritten"] else 0
            totals["already_chronological"] += 1 if result["already_chronological"] else 0
            totals["locked_logs"] += 1 if result["locked"] else 0
        return {"dry_run": dry_run, "results": results, "totals": totals}

    # ---- organize: move entries, rename in place, delete (W03c2) ----

    def _lock_factory():
        """``root path -> lock resolver`` for the engine; refuses shadowed roots the same way as every scoped route."""
        by_path = {}
        for item in _roots_table():
            if not item.get("conflict"):
                by_path[os.path.normcase(os.path.realpath(item["path"]))] = item["id"]

        def for_root(root_real: str):
            root_id = by_path.get(os.path.normcase(os.path.realpath(root_real)))
            return _lock_for(root_id) if root_id else _not_locked
        return for_root

    def _scoped_roots() -> dict[str, str]:
        return {os.path.normcase(os.path.realpath(i["path"])): i["id"] for i in _roots_table() if not i.get("conflict")}

    def _guard(fn):
        try:
            return fn()
        except HTTPException:
            raise
        except (PermissionError, FileExistsError, LookupError) as exc:
            raise HTTPException(status_code=409, detail=str(exc.args[0] if isinstance(exc, KeyError) else exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Not found: {exc}") from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not complete the change: {exc}") from exc

    def _finish(result: dict) -> dict:
        """Scope every path in an engine result, drop internals and tell the running logger what changed."""
        ids = _scoped_roots()

        def scope(root_real: str, rel: str) -> str:
            return _scope(ids.get(os.path.normcase(os.path.realpath(root_real)), "main"), rel)

        for path in result.pop("_invalidate", []):
            _invalidate_logger_cache(Path(path))
        for key in ("dests", "source_logs_updated", "source_logs_deleted", "locked_sources", "parts"):
            for item in result.get(key, []) or []:
                item["rel_log"] = scope(item.pop("root"), item["rel_log"])
        if result.get("dest_root") is not None:
            result["dest_rel_log"] = scope(result.pop("dest_root"), result["dest_rel_log"])
        if result.get("source_root") is not None:
            result["source_rel_log"] = scope(result.pop("source_root"), result["source_rel_log"])
        return result

    def _dest_of(spec) -> tuple[str, str, str]:
        if spec is None:
            spec = ""
        if not isinstance(spec, str):
            raise HTTPException(status_code=400, detail="'dest_folder' must be a folder path string.")
        root_id, rel = _split(spec)
        _lock_for(root_id)
        return root_id, _root_path(root_id), rel

    @router.post("/transfer")
    def transfer(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Move chosen entries, with their images and previews, into a folder/log of any workspace folder."""
        payload = payload or {}
        raw = payload.get("entries")
        if not isinstance(raw, list) or not raw:
            raise HTTPException(status_code=400, detail="'entries' must be a non-empty list.")
        selections = []
        for item in raw:
            if not isinstance(item, dict) or not isinstance(item.get("log"), str) or not isinstance(item.get("entry_id"), str):
                raise HTTPException(status_code=400, detail="Each entry needs 'log', 'entry_id' and 'entry_index'.")
            root_id, rel = _split(item["log"])
            _lock_for(root_id)
            selections.append((_root_path(root_id), rel, item["entry_id"], item.get("entry_index")))
        _, dest_root, dest_rel = _dest_of(payload.get("dest_folder"))
        mode = payload.get("mode", "copy")
        name = payload.get("dest_log_name") or "log.html"
        return _finish(_guard(lambda: transfer_log_entries(
            selections, dest_root, dest_rel, dest_log_name=name, mode=mode, dry_run=bool(payload.get("dry_run", True)),
            lock_resolver_for_root=_lock_factory(), delete_empty=bool(payload.get("delete_empty", False)))))

    @router.post("/delete-empty")
    def delete_empty(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Delete logs that have no entries. ``dry_run`` (the default) changes nothing."""
        payload = payload or {}
        specs = list(dict.fromkeys(_string_list(payload.get("logs"), "logs")))
        dry_run = bool(payload.get("dry_run", True))
        plan = [(spec, *_split(spec)) for spec in specs]

        def run(root_id: str, rel: str, *, dry: bool) -> dict:
            root = _root_path(root_id)
            result = _guard(lambda: delete_empty_log(root, rel, dry_run=dry, lock_resolver=_lock_for(root_id)))
            if result["deleted"]:
                _invalidate_logger_cache(Path(root) / rel)
            return result

        previews = [(root_id, run(root_id, rel, dry=True)) for _, root_id, rel in plan]
        if not dry_run:
            busy = [spec for (spec, _, _), (_, r) in zip(plan, previews) if r["locked"] and r["empty"]]
            if busy:
                raise HTTPException(status_code=409, detail="These logs are in use by the current Output Folder or a queued or running task: " + ", ".join(busy))
            previews = [(root_id, run(root_id, rel, dry=False) if r["can_delete"] else r) for (_, root_id, rel), (_, r) in zip(plan, previews)]
        results = []
        for root_id, r in previews:
            r["rel_log"] = _scope(root_id, r["rel_log"])
            results.append(r)
        deletable = [r for r in results if r["can_delete"] or r["deleted"]]
        return {"dry_run": dry_run, "results": results, "can_apply": bool(deletable and dry_run), "locked": any(r["locked"] and r["empty"] for r in results),
                "source_logs_deleted": [{"rel_log": r["rel_log"]} for r in deletable],
                "totals": {"deleted": sum(1 for r in results if r["deleted"]), "deletable": len(deletable),
                           "skipped_with_images": sum(1 for r in results if not r["empty"])}}

    @router.post("/delete-log")
    def delete_log(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Delete one log file, whatever it holds. Image files are never touched."""
        payload = payload or {}
        spec = payload.get("log")
        if not isinstance(spec, str) or not spec.strip():
            raise HTTPException(status_code=400, detail="'log' must be a log path.")
        root_id, rel = _split(spec)
        root = _root_path(root_id)
        result = _guard(lambda: delete_empty_log(root, rel, dry_run=bool(payload.get("dry_run", True)), lock_resolver=_lock_for(root_id), any_log=True))
        if result["deleted"]:
            _invalidate_logger_cache(Path(root) / rel)
        result["rel_log"] = _scope(root_id, result["rel_log"])
        return result

    @router.post("/delete-folder")
    def delete_folder(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        """Delete a folder and everything in it (images too). Applying needs ``confirm: true`` after a dry run showed the counts."""
        payload = payload or {}
        spec = payload.get("folder")
        if not isinstance(spec, str) or not spec.strip():
            raise HTTPException(status_code=400, detail="'folder' must be a folder path.")
        root_id, rel = _split(spec)
        if not rel.strip().strip("/\\."):
            raise HTTPException(status_code=400, detail="The workspace folder itself cannot be deleted.")
        root = _root_path(root_id)
        result = _guard(lambda: delete_log_folder(root, rel, dry_run=bool(payload.get("dry_run", True)), confirm=bool(payload.get("confirm", False)),
                                                  lock_resolver=_lock_for(root_id)))
        if result["deleted"]:
            _invalidate_logger_cache_under(Path(root) / rel)
        result["rel_dir"] = _scope(root_id, result["rel_dir"])
        return result

    @router.post("/rename-log")
    def rename_log(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        spec = payload.get("log")
        if not isinstance(spec, str) or not spec.strip():
            raise HTTPException(status_code=400, detail="'log' must be a log path.")
        root_id, rel = _split(spec)
        root = _root_path(root_id)
        dry_run = bool(payload.get("dry_run", True))
        result = _guard(lambda: rename_log_file(root, rel, payload.get("new_name"), dry_run=dry_run, lock_resolver=_lock_for(root_id)))
        if result["renamed"]:
            _invalidate_logger_cache(Path(root) / result["old_rel_log"])
            _invalidate_logger_cache(Path(root) / result["new_rel_log"])
        result["old_rel_log"] = _scope(root_id, result["old_rel_log"])
        result["new_rel_log"] = _scope(root_id, result["new_rel_log"])
        return result

    @router.post("/rename-folder")
    def rename_folder(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        spec = payload.get("folder")
        if not isinstance(spec, str) or not spec.strip():
            raise HTTPException(status_code=400, detail="'folder' must be a folder path.")
        root_id, rel = _split(spec)
        if not rel.strip().strip("/\\.") :
            raise HTTPException(status_code=400, detail="The workspace folder itself cannot be renamed.")
        root = _root_path(root_id)
        dry_run = bool(payload.get("dry_run", True))
        result = _guard(lambda: rename_log_folder(root, rel, payload.get("new_name"), dry_run=dry_run, lock_resolver=_lock_for(root_id)))
        if result["renamed"]:
            _invalidate_logger_cache_under(Path(root) / result["old_rel_dir"])
            _invalidate_logger_cache_under(Path(root) / result["new_rel_dir"])
        result["old_rel_dir"] = _scope(root_id, result["old_rel_dir"])
        result["new_rel_dir"] = _scope(root_id, result["new_rel_dir"])
        return result

    @router.post("/stage")
    def stage_images(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        paths = _string_list(payload.get("paths", payload.get("path")), "paths")
        files = []
        for spec in paths:  # validate all first
            root_id, rel = _split(spec)
            files.append((spec, _checked_file(_root_path(root_id), rel, extensions=IMAGE_EXTENSIONS)))
        _preflight_decodable(files)  # a corrupt member rejects the batch before anything is created or written
        if staging_dir_fn is not None:
            staging_dir = staging_dir_fn()
            os.makedirs(staging_dir, exist_ok=True)
        else:
            staging_dir = _default_staging_dir()
        from modules.staging_api import _stage_bytes

        # Every file is first written inside a folder only this request knows, then promoted to a name this request
        # reserved exclusively. Rollback therefore touches nothing a concurrent request or an earlier upload owns.
        staged: list[dict] = []
        promoted: list[str] = []
        tmp_dir: str | None = None
        try:
            tmp_dir = tempfile.mkdtemp(prefix=".nex_stage_", dir=staging_dir)
            made: list[tuple[str, str, str]] = []
            for index, (rel, full) in enumerate(files):
                try:
                    contents = full.read_bytes()  # one full image at a time, never the preview
                except OSError as exc:
                    raise HTTPException(status_code=404, detail=f"File not readable: {exc}") from exc
                item_dir = os.path.join(tmp_dir, str(index))  # one folder per member: names can never collide here
                os.mkdir(item_dir)
                filename, tmp_path = _stage_bytes(item_dir, contents, full.name)
                made.append((rel, filename, tmp_path))
            for rel, filename, tmp_path in made:
                final_name = _promote(staging_dir, filename, tmp_path, promoted)
                staged.append({"source_path": rel, "file": final_name, "url": f"/staging_api/image/{final_name}"})
        except Exception as exc:
            problems = _rollback(promoted, tmp_dir)
            note = (f" Cleanup incomplete, leftovers may remain in the staging folder: {'; '.join(problems)}"
                    if problems else "")
            if isinstance(exc, HTTPException):
                if problems:
                    exc.detail = f"{exc.detail}.{note}"
                raise
            outcome = "rollback was incomplete" if problems else "the batch was rolled back"
            raise HTTPException(status_code=500, detail=f"Staging failed; {outcome}: {exc}.{note}") from exc
        result: dict[str, Any] = {"status": "success", "staged": staged, "count": len(staged)}
        try:
            shutil.rmtree(tmp_dir)
        except OSError as exc:  # the images are staged; only the empty work folder is left behind
            result["cleanup_warnings"] = [f"{os.path.basename(tmp_dir)}: {exc}"]
        return result

    return router


log_panel_router = create_log_panel_router()
