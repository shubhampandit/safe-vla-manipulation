"""Fast, deterministic GPU-friendly visual domain augmentation for dual-camera RGB batches."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class VisualAugmentConfig:
    """Configuration for training-time visual domain randomization."""

    brightness_jitter: float = 0.25
    contrast_jitter: float = 0.25
    color_channel_jitter: float = 0.0
    max_shift_px: int = 0
    cutout_prob: float = 0.25
    cutout_size: int = 12


def _random_shift_batch(
    images: torch.Tensor,
    max_shift_px: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if max_shift_px <= 0:
        return images
    bsz, _, height, width = images.shape
    pad = max_shift_px
    padded = F.pad(images, (pad, pad, pad, pad), mode="replicate")
    dx = torch.randint(
        0,
        2 * pad + 1,
        (bsz,),
        device=images.device,
        generator=generator,
    )
    dy = torch.randint(
        0,
        2 * pad + 1,
        (bsz,),
        device=images.device,
        generator=generator,
    )
    shifted = torch.empty_like(images)
    for idx in range(bsz):
        y0 = int(dy[idx].item())
        x0 = int(dx[idx].item())
        shifted[idx] = padded[idx, :, y0 : y0 + height, x0 : x0 + width]
    return shifted


def _apply_photometric_and_cutout(
    images: torch.Tensor,
    cfg: VisualAugmentConfig,
    generator: torch.Generator | None,
) -> torch.Tensor:
    bsz, channels, height, width = images.shape
    device = images.device
    dtype = images.dtype

    # Per-sample brightness & contrast + slight per-channel color tint
    bright = 1.0 + (
        torch.rand((bsz, 1, 1, 1), device=device, dtype=dtype, generator=generator) * 2.0 - 1.0
    ) * cfg.brightness_jitter
    contrast = 1.0 + (
        torch.rand((bsz, 1, 1, 1), device=device, dtype=dtype, generator=generator) * 2.0 - 1.0
    ) * cfg.contrast_jitter
    tint = 1.0 + (
        torch.rand((bsz, channels, 1, 1), device=device, dtype=dtype, generator=generator) * 2.0 - 1.0
    ) * cfg.color_channel_jitter

    mean = images.mean(dim=(-2, -1), keepdim=True)
    out = (images - mean) * contrast + mean
    out = out * bright * tint
    out = torch.clamp(out, 0.0, 1.0)

    if cfg.cutout_prob > 0.0 and cfg.cutout_size > 0:
        probs = torch.rand((bsz,), device=device, generator=generator)
        box = min(cfg.cutout_size, height, width)
        for idx in range(bsz):
            if float(probs[idx].item()) < cfg.cutout_prob:
                y0 = int(
                    torch.randint(
                        0, max(1, height - box + 1), (1,), device=device, generator=generator
                    ).item()
                )
                x0 = int(
                    torch.randint(
                        0, max(1, width - box + 1), (1,), device=device, generator=generator
                    ).item()
                )
                out[idx, :, y0 : y0 + box, x0 : x0 + box] = 0.0
    return out


def apply_batch_visual_augmentation(
    overhead_rgb: torch.Tensor,
    wrist_rgb: torch.Tensor,
    config: VisualAugmentConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply photometric jitter, spatial shift, and cutout to dual RGB camera batches."""
    cfg = config or VisualAugmentConfig()
    over_shifted = _random_shift_batch(overhead_rgb, cfg.max_shift_px, generator)
    wrist_shifted = _random_shift_batch(wrist_rgb, cfg.max_shift_px, generator)
    over_aug = _apply_photometric_and_cutout(over_shifted, cfg, generator)
    wrist_aug = _apply_photometric_and_cutout(wrist_shifted, cfg, generator)
    return over_aug, wrist_aug
