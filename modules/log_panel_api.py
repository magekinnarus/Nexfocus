"""FastAPI routes behind the main-panel ``Logs`` tab.

Every path the client sends is resolved with ``log_library.resolve_under_outputs_root`` (canonical
containment) and refused when any directory component is ``previews`` or ``staging``. Heavy imports
(``modules.config``, ``modules.staging_api``) are lazy so a router built with injected roots stays cheap.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse

from modules.image_previews import IMAGE_EXTENSIONS, resolve_display_image_path
from modules.log_library import (
    PreviewBackfillManager,
    _has_excluded_component,
    discover_logs,
    is_nexfocus_log,
    read_log_entries,
    resolve_under_outputs_root,
)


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


def create_log_panel_router(
    outputs_root_fn: Callable[[], Any] | None = None,
    backfill_manager: PreviewBackfillManager | None = None,
    lock_resolver=None,
    staging_dir_fn: Callable[[], str] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/logs", tags=["logs"])
    manager = backfill_manager if backfill_manager is not None else PreviewBackfillManager()

    def _root() -> str:
        return os.path.realpath(str((outputs_root_fn or _default_outputs_root)()))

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

    def _discover(root: str) -> list[dict]:
        """Discovered logs that pass the same canonical policy as the file routes.

        ``discover_logs`` prunes ``previews``/``staging`` by directory name only, so an in-root junction with an
        ordinary name (or a file link leaving the root) can still surface a candidate the direct routes refuse.
        Drop those before ``display_path`` is computed so the names stay unambiguous for what is retained.
        """
        retained = []
        for item in discover_logs(root, lock_resolver=lock_resolver):
            try:
                canonical = resolve_under_outputs_root(root, item["rel_log"])
            except ValueError:
                continue
            if _has_excluded_component(root, canonical) or not canonical.is_file():
                continue
            retained.append(item)
        return _with_display_paths(retained)

    @router.get("/list")
    def list_logs() -> dict[str, Any]:
        items = _discover(_root())
        return {"logs": items, "count": len(items), "backfill": manager.status()}

    @router.post("/entries")
    def load_entries(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        requested = payload.get("logs", payload.get("rel_log"))
        rel_logs = _string_list(requested, "logs")
        preserve_order = bool(payload.get("preserve_order", True))
        probe_headers = bool(payload.get("probe_headers", True))
        root = _root()
        display_by_log = {item["rel_log"]: item["display_path"] for item in _discover(root)}

        summaries: list[dict] = []
        entries: list[dict] = []
        seen: set[str] = set()
        for rel_log in rel_logs:
            try:
                if _has_excluded_component(root, resolve_under_outputs_root(root, rel_log)):
                    raise HTTPException(status_code=403, detail="Previews and staging folders are not served here.")
                loaded = read_log_entries(root, rel_log, preserve_order=preserve_order,
                                          probe_headers=probe_headers, lock_resolver=lock_resolver)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(status_code=404, detail=f"Log not readable: {exc}") from exc
            canonical = loaded["rel_log"]
            if canonical in seen:
                continue
            seen.add(canonical)
            display = display_by_log.get(canonical) or loaded["rel_dir"] or canonical
            raw_log_url = f"/api/logs/raw/{_quote(canonical)}"
            for entry in loaded["entries"]:
                entry["source_display"] = display
                entry["raw_log_url"] = raw_log_url
                width, height = _positive_int(entry.get("width")), _positive_int(entry.get("height"))
                entry["resolution_key"] = f"{width}x{height}" if width and height else "unknown"
                image_rel = entry.get("image_rel")
                if entry.get("image_exists") and image_rel:
                    entry["preview_url"] = f"/api/logs/image?path={_quote(image_rel)}&preview=1"
                    entry["full_url"] = f"/api/logs/image?path={_quote(image_rel)}&preview=0"
                else:
                    entry["preview_url"] = None
                    entry["full_url"] = None
                entries.append(entry)
            summaries.append({
                "rel_log": canonical,
                "rel_dir": loaded["rel_dir"],
                "display_path": display,
                "label": loaded["label"],
                "chronological": loaded["chronological"],
                "lock": loaded["lock"],
                "entries_count": len(loaded["entries"]),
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

    @router.get("/image")
    def get_image(path: str = Query(...), preview: bool = Query(default=True)):
        full = _checked_file(_root(), path, extensions=IMAGE_EXTENSIONS)
        resolved, is_preview = resolve_display_image_path(full, prefer_preview=preview)
        if resolved is None:
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(resolved, headers={"X-Nex-Is-Preview": "1" if is_preview else "0",
                                               "Cache-Control": "no-cache"})

    @router.get("/raw/{rel_path:path}")
    def get_raw(rel_path: str):
        root = _root()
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

    @router.post("/backfill")
    def start_backfill(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        targets = _string_list(payload.get("targets"), "targets")
        root = _root()
        try:
            for rel in targets:
                if not resolve_under_outputs_root(root, rel).exists():
                    raise ValueError(f"Target not found: {rel}")
            return manager.start(root, targets, force=bool(payload.get("force", False)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/backfill/status")
    def backfill_status() -> dict[str, Any]:
        return manager.status()

    @router.post("/backfill/cancel")
    def backfill_cancel() -> dict[str, Any]:
        cancelled = manager.cancel()
        return {"cancelled": cancelled, "status": manager.status()}

    @router.post("/stage")
    def stage_images(payload: dict | None = Body(default=None)) -> dict[str, Any]:
        payload = payload or {}
        paths = _string_list(payload.get("paths", payload.get("path")), "paths")
        root = _root()
        files = [(rel, _checked_file(root, rel, extensions=IMAGE_EXTENSIONS)) for rel in paths]  # validate all first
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
