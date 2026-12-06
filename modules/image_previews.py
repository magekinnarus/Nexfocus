"""Unified preview tier for generated images.

Every persisted output image gets one derived 1024px (long edge) WebP preview at
``<folder>/previews/<image_filename>.webp``. Previews are derived data: they are
regenerated when missing/empty/older than the source, ignored when the source
is gone, fall back to the full image, and never make generation fail.

This module imports only Pillow and the standard library so it stays cheap to
import (no ``modules.config``).
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

from PIL import Image

PREVIEW_SUBDIR = "previews"
PREVIEW_MAX_EDGE = 1024
PREVIEW_FORMAT = "WEBP"
PREVIEW_EXTENSION = ".webp"
PREVIEW_QUALITY = 82
PREVIEW_METHOD = 4
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def coerce_preview_bound(value) -> int:
    try:
        return max(0, int(value or 0))
    except Exception:
        return 0


def resolve_preview_target_size(width: int, height: int, *, max_width: int = 0, max_height: int = 0) -> tuple[int, int]:
    """Fit (width, height) inside the bounds; never upscale."""
    width = max(1, int(width or 1))
    height = max(1, int(height or 1))
    max_width = coerce_preview_bound(max_width)
    max_height = coerce_preview_bound(max_height)
    if max_width <= 0 and max_height <= 0:
        return width, height

    scale_candidates = [1.0]
    if max_width > 0:
        scale_candidates.append(float(max_width) / float(width))
    if max_height > 0:
        scale_candidates.append(float(max_height) / float(height))

    scale = min(scale_candidates)
    if scale >= 1.0:
        return width, height

    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def resize_pil_image_to_fit(image: Image.Image, *, max_width: int = 0, max_height: int = 0) -> Image.Image:
    target_width, target_height = resolve_preview_target_size(
        image.width, image.height, max_width=max_width, max_height=max_height
    )
    if (target_width, target_height) == (image.width, image.height):
        return image
    return image.resize((target_width, target_height), resample=_LANCZOS)


def get_preview_path(image_path: str | Path) -> Path:
    source = Path(image_path)
    return source.parent / PREVIEW_SUBDIR / f"{source.name}{PREVIEW_EXTENSION}"


def _preview_stays_with_source(source: Path, preview: Path) -> bool:
    """Refuse derived files redirected out of the source folder by links."""
    try:
        parent = os.path.normcase(os.path.realpath(source.parent))
        resolved = os.path.normcase(os.path.realpath(preview))
        return resolved != parent and os.path.commonpath([parent, resolved]) == parent
    except (OSError, ValueError):
        return False


def is_preview_fresh(image_path: str | Path, preview_path: str | Path | None = None) -> bool:
    """True iff source and preview are both regular files, preview is non-empty and not older than source."""
    source = Path(image_path)
    preview = Path(preview_path) if preview_path is not None else get_preview_path(source)
    if not _preview_stays_with_source(source, preview):
        return False
    try:
        if not source.is_file() or not preview.is_file():
            return False
        preview_stat = preview.stat()
        if preview_stat.st_size <= 0:
            return False
        return preview_stat.st_mtime >= source.stat().st_mtime
    except OSError:
        return False


def get_fresh_preview_path(image_path: str | Path) -> Path | None:
    preview = get_preview_path(image_path)
    return preview if is_preview_fresh(image_path, preview) else None


def resolve_display_image_path(image_path: str | Path, *, prefer_preview: bool = True) -> tuple[str | None, bool]:
    """Return (path to serve, is_preview). A missing source never serves an orphan preview."""
    source = Path(image_path)
    if not source.is_file():
        return None, False
    if prefer_preview:
        preview = get_fresh_preview_path(source)
        if preview is not None:
            return str(preview), True
    return str(source), False


def _prepare_for_webp(image: Image.Image) -> Image.Image:
    if image.mode in ("RGB", "RGBA"):
        return image
    has_alpha = image.mode in ("LA", "PA") or (image.mode == "P" and "transparency" in image.info)
    return image.convert("RGBA" if has_alpha else "RGB")


def write_preview_for_image(
    image_path: str | Path,
    *,
    pil_image: Image.Image | None = None,
    max_edge: int = PREVIEW_MAX_EDGE,
    quality: int = PREVIEW_QUALITY,
    force: bool = False,
) -> Path:
    """Write (or reuse) the preview for ``image_path`` and return its path.

    Raises FileNotFoundError when the source is missing. Uses ``pil_image``
    directly when supplied so the finish hook costs no extra disk read.
    """
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"Source image not found: {source}")

    preview_path = get_preview_path(source)
    if not _preview_stays_with_source(source, preview_path):
        raise ValueError("Preview path must stay inside the source image folder.")
    if not force and is_preview_fresh(source, preview_path):
        return preview_path

    if pil_image is not None:
        working = pil_image
    else:
        with Image.open(source) as opened:
            opened.load()
            working = opened.copy()

    working = _prepare_for_webp(working)
    working = resize_pil_image_to_fit(working, max_width=max_edge, max_height=max_edge)

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = preview_path.parent / f".tmp_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex}{PREVIEW_EXTENSION}"
    try:
        working.save(tmp_path, format=PREVIEW_FORMAT, quality=int(quality), method=PREVIEW_METHOD)
        os.replace(tmp_path, preview_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

    # Keep the freshness check deterministic on coarse clocks or copied metadata.
    try:
        src_mtime = source.stat().st_mtime
        if preview_path.stat().st_mtime < src_mtime:
            os.utime(preview_path, (src_mtime, src_mtime))
    except OSError:
        pass

    return preview_path


def try_write_preview_for_image(image_path: str | Path, **kwargs) -> Path | None:
    """Like write_preview_for_image but never raises: a failure logs a warning and returns None."""
    try:
        return write_preview_for_image(image_path, **kwargs)
    except Exception as exc:
        print(f"[Previews] Warning: failed to write preview for {image_path}: {exc}")
        return None
