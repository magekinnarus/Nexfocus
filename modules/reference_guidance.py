"""Reference Guidance (P5-M07-W04a): shared, import-cheap helpers.

Reference Guidance holds a BB-sized reference image's detail (Step A, pixel-space
wavelet target) and/or a per-step post-CFG pull toward the encoded target
(Step B) through an SDXL Inpaint or Outpaint run. Stdlib only at module level
so ``modules.log_library`` can import it without torch, gradio or config.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_REF_DETAIL_ENABLED = False
DEFAULT_REF_DETAIL_LEVELS = 4
DEFAULT_REF_DETAIL_STRENGTH = 1.0
DEFAULT_REF_PULL_ENABLED = False
DEFAULT_REF_PULL_STRENGTH = 0.5
DEFAULT_REF_PULL_FADE_EXPONENT = 2.0
DEFAULT_REF_PULL_STOP_AT = 0.5

_ROUTE_ALIASES = {
    "inpaint": "inpaint",
    "inpaint_sdxl": "inpaint",
    "inpaint_assembly": "inpaint",
    "outpaint": "outpaint",
    "outpaint_sdxl": "outpaint",
    "outpaint_assembly": "outpaint",
}


@dataclass(frozen=True)
class ReferenceGuidanceConfig:
    detail_enabled: bool = DEFAULT_REF_DETAIL_ENABLED
    detail_levels: int = DEFAULT_REF_DETAIL_LEVELS
    detail_strength: float = DEFAULT_REF_DETAIL_STRENGTH
    pull_enabled: bool = DEFAULT_REF_PULL_ENABLED
    pull_strength: float = DEFAULT_REF_PULL_STRENGTH
    pull_fade_exponent: float = DEFAULT_REF_PULL_FADE_EXPONENT
    pull_stop_at: float = DEFAULT_REF_PULL_STOP_AT
    control_image: Any = None
    control_image_name: str = ""  # basename only, never a private directory path

    @property
    def any_enabled(self) -> bool:
        return bool(self.detail_enabled or self.pull_enabled)


def normalize_reference_route(route_id: Any) -> str:
    """Map a route/workflow id to ``inpaint`` / ``outpaint``; anything else to ``""``."""
    return _ROUTE_ALIASES.get(str(route_id or "").strip().lower(), "")


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return not any(not _is_blank(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    size = getattr(value, "size", None)
    if size is not None and not callable(size):
        try:
            return int(size) == 0
        except (TypeError, ValueError):
            return False
    numel = getattr(value, "numel", None)
    if callable(numel):
        try:
            return int(numel()) == 0
        except Exception:
            return False
    return False


def has_reference_image_input(value: Any) -> bool:
    """True for a non-empty path, array, tensor, PIL image or image-bearing dict."""
    return not _is_blank(value)


def safe_control_image_label(value: Any) -> str:
    """Return a log-safe label: a basename for paths, ``uploaded`` for pixel data."""
    if _is_blank(value):
        return ""
    if isinstance(value, (str, os.PathLike)):
        return Path(str(value).replace("\\", "/")).name
    if isinstance(value, dict):
        for key in ("image", "background", "path", "name"):
            inner = value.get(key)
            if isinstance(inner, (str, os.PathLike)) and str(inner).strip():
                return Path(str(inner).replace("\\", "/")).name
        return "uploaded"
    return "uploaded"


def _read(source: Any, key: str, default: Any) -> Any:
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def _num(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def resolve_reference_guidance_config(source: Any, route_id: Any) -> ReferenceGuidanceConfig:
    """Read the route's ``inpaint_ref_*`` / ``outpaint_ref_*`` fields into a config."""
    route = normalize_reference_route(route_id)
    if not route or source is None:
        return ReferenceGuidanceConfig()
    prefix = f"{route}_ref_"

    def get(suffix: str, default: Any) -> Any:
        return _read(source, prefix + suffix, default)

    image = get("image", None)
    control_image = image if has_reference_image_input(image) else None
    return ReferenceGuidanceConfig(
        detail_enabled=_flag(get("detail_enabled", DEFAULT_REF_DETAIL_ENABLED)),
        detail_levels=max(1, int(round(_num(get("detail_levels", DEFAULT_REF_DETAIL_LEVELS), DEFAULT_REF_DETAIL_LEVELS)))),
        detail_strength=max(0.0, _num(get("detail_strength", DEFAULT_REF_DETAIL_STRENGTH), DEFAULT_REF_DETAIL_STRENGTH)),
        pull_enabled=_flag(get("pull_enabled", DEFAULT_REF_PULL_ENABLED)),
        pull_strength=min(1.0, max(0.0, _num(get("pull_strength", DEFAULT_REF_PULL_STRENGTH), DEFAULT_REF_PULL_STRENGTH))),
        pull_fade_exponent=max(0.0, _num(get("pull_fade_exponent", DEFAULT_REF_PULL_FADE_EXPONENT), DEFAULT_REF_PULL_FADE_EXPONENT)),
        pull_stop_at=min(1.0, max(0.0, _num(get("pull_stop_at", DEFAULT_REF_PULL_STOP_AT), DEFAULT_REF_PULL_STOP_AT))),
        control_image=control_image,
        control_image_name=safe_control_image_label(control_image),
    )


def build_reference_guidance_metadata(cfg: ReferenceGuidanceConfig) -> dict[str, Any] | None:
    """Canonical persisted dict, or ``None`` when Reference Guidance is off."""
    if not cfg.any_enabled:
        return None
    meta: dict[str, Any] = {
        "detail_enabled": bool(cfg.detail_enabled),
        "detail_levels": int(cfg.detail_levels),
        "detail_strength": float(cfg.detail_strength),
        "pull_enabled": bool(cfg.pull_enabled),
        "pull_strength": float(cfg.pull_strength),
        "pull_fade_exponent": float(cfg.pull_fade_exponent),
        "pull_stop_at": float(cfg.pull_stop_at),
    }
    if cfg.detail_enabled and cfg.control_image_name:
        meta["control_image"] = cfg.control_image_name
    return meta


def _fmt(value: Any) -> Any:
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, float):
        return f"{value:g}"
    return value


def build_reference_guidance_log_rows(cfg_or_dict: Any) -> list[tuple[str, str, Any]]:
    """``(Label, key, value)`` rows for log.html and the log library."""
    if isinstance(cfg_or_dict, ReferenceGuidanceConfig):
        data = build_reference_guidance_metadata(cfg_or_dict)
    elif isinstance(cfg_or_dict, dict):
        data = cfg_or_dict
    else:
        data = None
    if not data:
        return []

    rows: list[tuple[str, str, Any]] = []
    detail_on = bool(data.get("detail_enabled"))
    pull_on = bool(data.get("pull_enabled"))
    rows.append(("Reference Detail", "reference_detail", _fmt(detail_on)))
    if detail_on:
        rows.append(("Reference Detail Levels", "reference_detail_levels", data.get("detail_levels")))
        rows.append(("Reference Detail Strength", "reference_detail_strength", _fmt(data.get("detail_strength"))))
        name = data.get("control_image")
        if name:
            rows.append(("Reference Image", "reference_image", Path(str(name).replace("\\", "/")).name))
    rows.append(("Reference Pull", "reference_pull", _fmt(pull_on)))
    if pull_on:
        rows.append(("Reference Pull Strength", "reference_pull_strength", _fmt(data.get("pull_strength"))))
        rows.append(("Reference Pull Fade Exponent", "reference_pull_fade_exponent", _fmt(data.get("pull_fade_exponent"))))
        rows.append(("Reference Pull Stop At", "reference_pull_stop_at", _fmt(data.get("pull_stop_at"))))
    return rows
