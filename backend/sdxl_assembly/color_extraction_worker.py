from __future__ import annotations

import logging
import math
import torch
from backend.sdxl_assembly.contracts import ColorExtractionSpec
from backend.sdxl_assembly.progress import log_telemetry

logger = logging.getLogger(__name__)

class ColorExtractionWorker:
    """Run-bound parameter-correction overlay worker for the SDXL assembly.
    Owns x_center, sigma_max, and correction parameters.
    """
    def __init__(self, spec: ColorExtractionSpec) -> None:
        self.spec = spec
        self.x_center = None
        self.sigma_max = 0.0
        self.sigma_min = float(spec.restore_cfg_s_tmin)
        self._apply_count = 0

    @property
    def _extended(self) -> bool:
        """True when any Reference Guidance (Step B) option is active.

        The default spec (color_enhanced_upscale) takes the original code path
        unchanged, bit for bit.
        """
        spec = self.spec
        return bool(
            spec.use_start_sigma
            or spec.stop_at is not None
            or spec.mask_only
            or spec.allow_zero_exponent
            or float(spec.strength) != 1.0
        )

    @staticmethod
    def resolve_sigma_bounds(
        spec: ColorExtractionSpec,
        *,
        sigmas: torch.Tensor | None = None,
        model_sigma_max: float,
    ) -> tuple[float, float]:
        """Return (sigma_ref, sigma_min) for a run.

        sigma_ref is the sigma at which the fade ratio is 1.0: the run's starting
        sigma when ``use_start_sigma`` (so partial-denoise runs are not near zero),
        otherwise the model's maximum sigma. sigma_min is the sigma at or below
        which the pull is inactive, mapped from ``stop_at`` (fraction of steps).
        """
        if spec.use_start_sigma and sigmas is not None and sigmas.numel() > 0:
            sigma_ref = float(sigmas.reshape(-1)[0].item())
        else:
            sigma_ref = float(model_sigma_max)

        if spec.stop_at is None:
            sigma_min = float(spec.restore_cfg_s_tmin)
        else:
            stop_frac = float(spec.stop_at)
            total_steps = max(0, int(sigmas.numel()) - 1) if sigmas is not None else 0
            if not math.isfinite(stop_frac) or stop_frac <= 0.0 or total_steps <= 0:
                sigma_min = float("inf")
            elif stop_frac >= 1.0:
                sigma_min = 0.0
            else:
                stop_idx = int(round(stop_frac * total_steps))
                if stop_idx <= 0:
                    sigma_min = float("inf")
                elif stop_idx >= total_steps:
                    sigma_min = 0.0
                else:
                    sigma_min = float(sigmas.reshape(-1)[stop_idx].item())
        return sigma_ref, sigma_min

    def prepare(self, x_center: torch.Tensor, sigma_max: float, *, sigma_min: float | None = None) -> None:
        """Prepare the worker with the x_center latent tensor and the maximum sigma."""
        if not torch.isfinite(x_center).all():
            raise RuntimeError("Color enhancement received a non-finite center latent.")
        self.x_center = x_center
        self.sigma_max = float(sigma_max)
        self.sigma_min = float(self.spec.restore_cfg_s_tmin) if sigma_min is None else float(sigma_min)
        self._apply_count = 0
        log_telemetry("color_overlay_prepare", f"sigma_max={self.sigma_max:.4f}")

    def _correct_denoised_extended(
        self,
        denoised: torch.Tensor,
        sigma: float | torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Reference Guidance Step (B): configurable, optionally mask-limited pull."""
        if self.sigma_min == float("inf"):
            return denoised
        strength = float(self.spec.strength)
        if not math.isfinite(strength) or strength <= 0.0:
            return denoised
        restore_cfg = float(self.spec.restore_cfg)
        if not math.isfinite(restore_cfg):
            return denoised
        if restore_cfg < 0.0 or (restore_cfg == 0.0 and not self.spec.allow_zero_exponent):
            return denoised

        sigma_tensor = torch.as_tensor(sigma, device=denoised.device, dtype=torch.float32)
        if sigma_tensor.numel() == 0 or not torch.isfinite(sigma_tensor).all():
            return denoised
        batch_size = int(denoised.shape[0]) if denoised.ndim > 0 else 1
        if sigma_tensor.numel() not in (1, batch_size):
            return denoised
        sigma_tensor = sigma_tensor.reshape(-1)

        active = sigma_tensor > self.sigma_min
        if not bool(active.any()):
            return denoised

        ratio = torch.clamp(sigma_tensor / self.sigma_max, min=0.0, max=1.0)
        factor = torch.ones_like(ratio) if restore_cfg == 0.0 else ratio.pow(restore_cfg)
        if strength != 1.0:
            factor = factor * strength
        factor = torch.clamp(factor, min=0.0, max=1.0)
        factor = (factor * active.to(torch.float32)).reshape((-1,) + (1,) * (denoised.ndim - 1))
        if factor.shape[0] == 1 and batch_size != 1:
            factor = factor.expand((batch_size,) + factor.shape[1:])

        if mask is not None:
            mask_fp32 = mask.to(device=denoised.device, dtype=torch.float32)
            if mask_fp32.ndim == 3:
                mask_fp32 = mask_fp32.unsqueeze(1)
            if tuple(mask_fp32.shape[-2:]) != tuple(denoised.shape[-2:]):
                raise ValueError(
                    f"Reference pull mask size {tuple(mask_fp32.shape[-2:])} does not match "
                    f"latent size {tuple(denoised.shape[-2:])}."
                )
            mask_fp32 = torch.clamp(mask_fp32, min=0.0, max=1.0)
            factor = factor * mask_fp32
            if not bool((factor > 0).any()):
                return denoised

        denoised_fp32 = denoised.to(dtype=torch.float32)
        x_center_fp32 = self.x_center.to(device=denoised.device, dtype=torch.float32)
        corrected_fp32 = torch.lerp(denoised_fp32, x_center_fp32, factor)
        if not torch.isfinite(corrected_fp32).all():
            log_telemetry("color_overlay_nonfinite", "action=use_uncorrected_denoised")
            return denoised
        self._apply_count += 1
        if self._apply_count == 1:
            log_telemetry("color_overlay_apply")
        return corrected_fp32.to(dtype=denoised.dtype)

    def correct_denoised(
        self,
        denoised: torch.Tensor,
        sigma: float | torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Applies the x_center correction after CFG denoising."""
        if (
            not self.spec.enabled
            or self.x_center is None
            or not math.isfinite(self.sigma_max)
            or self.sigma_max <= 0
        ):
            return denoised

        if self._extended:
            return self._correct_denoised_extended(denoised, sigma, mask)

        restore_cfg = self.spec.restore_cfg
        restore_cfg_s_tmin = self.spec.restore_cfg_s_tmin

        if restore_cfg > 0:
            sigma_tensor = torch.as_tensor(sigma, device=denoised.device, dtype=denoised.dtype)
            if sigma_tensor.numel() == 0 or not torch.isfinite(sigma_tensor).all():
                return denoised

            batch_size = int(denoised.shape[0]) if denoised.ndim > 0 else 1
            if sigma_tensor.numel() not in (1, batch_size):
                return denoised

            if sigma_tensor.numel() == 1:
                sigma_tensor = sigma_tensor.reshape(1)
            else:
                sigma_tensor = sigma_tensor.reshape(batch_size)

            active = sigma_tensor > restore_cfg_s_tmin
            if not bool(active.any()):
                return denoised

            ratio = torch.clamp(sigma_tensor / self.sigma_max, min=0.0, max=1.0)
            factor = ratio.pow(restore_cfg).reshape((-1,) + (1,) * (denoised.ndim - 1))
            if factor.shape[0] == 1 and batch_size != 1:
                factor = factor.expand((batch_size,) + factor.shape[1:])
            factor = factor * active.reshape((-1,) + (1,) * (denoised.ndim - 1)).to(denoised.dtype)

            # Compute the convex blend in fp32. The algebraically equivalent
            # fp16 subtraction form can overflow when finite endpoints have
            # opposite large values, turning the entire sampled latent into
            # NaNs by decode time.
            denoised_fp32 = denoised.to(dtype=torch.float32)
            x_center_fp32 = self.x_center.to(device=denoised.device, dtype=torch.float32)
            factor_fp32 = factor.to(dtype=torch.float32)
            corrected_fp32 = torch.lerp(denoised_fp32, x_center_fp32, factor_fp32)
            if not torch.isfinite(corrected_fp32).all():
                log_telemetry("color_overlay_nonfinite", "action=use_uncorrected_denoised")
                return denoised
            denoised = corrected_fp32.to(dtype=denoised.dtype)
            self._apply_count += 1
            if self._apply_count == 1:
                log_telemetry("color_overlay_apply")

        return denoised

    def close(self) -> None:
        """Releases the run-bound x_center reference."""
        if self._apply_count:
            log_telemetry("color_overlay_apply_complete", f"count={self._apply_count}")
        self.x_center = None
        self.sigma_max = 0.0
        self.sigma_min = float(self.spec.restore_cfg_s_tmin)
        self._apply_count = 0
        log_telemetry("color_overlay_close")
