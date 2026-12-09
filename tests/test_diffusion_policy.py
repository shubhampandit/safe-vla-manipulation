"""TDD tests for the Language-Conditioned Visuomotor Diffusion Policy."""

from __future__ import annotations

import torch

from safe_vla.models.diffusion_policy import DiffusionPolicyConfig, VisuomotorDiffusionPolicy
from safe_vla.models.text_encoder import encode_instruction_batch


def test_diffusion_policy_loss_and_gradient_flow() -> None:
    """Loss must backpropagate through text encoder and both FiLM vision encoders."""
    cfg = DiffusionPolicyConfig(
        image_size=64,
        state_dim=10,
        action_dim=7,
        action_horizon=8,
        num_train_timesteps=20,
        num_inference_steps=5,
        vision_feature_dim=32,
        text_dim=32,
        hidden_dim=64,
        pretrained_vision=False,
    )
    model = VisuomotorDiffusionPolicy(cfg)
    batch_size = 4
    overhead = torch.rand(batch_size, 3, 64, 64)
    wrist = torch.rand(batch_size, 3, 64, 64)
    state = torch.randn(batch_size, 10)
    token_ids = encode_instruction_batch(
        [
            "pick the green cube and place it on the blue target",
            "pick the yellow block and place it on the blue target",
            "pick the green cube and place it on the blue target",
            "pick the yellow block and place it on the blue target",
        ]
    )
    actions = torch.randn(batch_size, 8, 7)

    loss = model.compute_loss(
        overhead_rgb=overhead,
        wrist_rgb=wrist,
        state=state,
        token_ids=token_ids,
        actions=actions,
    )
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    torch.autograd.backward(loss)
    for mod in (model.overhead_encoder, model.wrist_encoder, model.text_encoder):
        grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0


def test_diffusion_policy_language_grounding_and_determinism() -> None:
    """Different language prompts alter predicted actions, while fixed seed is deterministic."""
    cfg = DiffusionPolicyConfig(
        image_size=64,
        state_dim=10,
        action_dim=7,
        action_horizon=8,
        num_train_timesteps=20,
        num_inference_steps=5,
        vision_feature_dim=32,
        text_dim=32,
        hidden_dim=64,
        pretrained_vision=False,
    )
    model = VisuomotorDiffusionPolicy(cfg)
    model.eval()

    overhead = torch.rand(1, 3, 64, 64)
    wrist = torch.rand(1, 3, 64, 64)
    state = torch.randn(1, 10)
    tok_green = encode_instruction_batch(["pick the green cube and place it on the blue target"])
    tok_yellow = encode_instruction_batch(["pick the yellow block and place it on the blue target"])

    chunk_a = model.predict_action_chunk(
        overhead, wrist, state, tok_green, generator=torch.Generator().manual_seed(42)
    )
    chunk_b = model.predict_action_chunk(
        overhead, wrist, state, tok_green, generator=torch.Generator().manual_seed(42)
    )
    chunk_c = model.predict_action_chunk(
        overhead, wrist, state, tok_yellow, generator=torch.Generator().manual_seed(42)
    )

    assert chunk_a.shape == (1, 8, 7)
    assert torch.isfinite(chunk_a).all()
    torch.testing.assert_close(chunk_a, chunk_b)
    assert not torch.allclose(chunk_a, chunk_c)
