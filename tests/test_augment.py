"""TDD tests for GPU-friendly dual-camera visual domain augmentation."""

from __future__ import annotations

import torch

from safe_vla.data.augment import VisualAugmentConfig, apply_batch_visual_augmentation


def test_visual_augmentation_preserves_shape_range_and_determinism() -> None:
    """Augmented RGB tensors must stay in [0, 1], keep shape, and respect generator seed."""
    cfg = VisualAugmentConfig(
        brightness_jitter=0.25,
        contrast_jitter=0.25,
        max_shift_px=4,
        cutout_prob=0.5,
    )
    img_a = torch.rand(4, 3, 96, 96)
    img_b = torch.rand(4, 3, 96, 96)

    gen1 = torch.Generator().manual_seed(7)
    gen2 = torch.Generator().manual_seed(7)

    out_a1, out_b1 = apply_batch_visual_augmentation(img_a, img_b, cfg, generator=gen1)
    out_a2, out_b2 = apply_batch_visual_augmentation(img_a, img_b, cfg, generator=gen2)

    assert out_a1.shape == img_a.shape
    assert out_b1.shape == img_b.shape
    assert float(out_a1.min()) >= 0.0 and float(out_a1.max()) <= 1.0
    assert float(out_b1.min()) >= 0.0 and float(out_b1.max()) <= 1.0
    torch.testing.assert_close(out_a1, out_a2)
    torch.testing.assert_close(out_b1, out_b2)
    assert not torch.equal(out_a1, img_a)
