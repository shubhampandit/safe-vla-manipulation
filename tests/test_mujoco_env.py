"""Unit and integration tests for the MuJoCo tabletop manipulation environment."""

from __future__ import annotations

import numpy as np

from safe_vla.envs.tabletop_mujoco import EnvConfig, TabletopManipulationEnv


def test_env_reset_is_deterministic_given_seed() -> None:
    """Two resets with the same seed must produce identical state and visuals."""
    cfg = EnvConfig(render_cameras=True, image_size=64, seed=123)
    env_a = TabletopManipulationEnv(cfg)
    env_b = TabletopManipulationEnv(cfg)

    obs_a = env_a.reset(seed=99)
    obs_b = env_b.reset(seed=99)

    np.testing.assert_allclose(obs_a.qpos, obs_b.qpos)
    np.testing.assert_allclose(obs_a.target_pos, obs_b.target_pos)
    np.testing.assert_allclose(obs_a.obstacle_pos, obs_b.obstacle_pos)
    assert obs_a.overhead_rgb is not None and obs_b.overhead_rgb is not None
    assert obs_a.wrist_rgb is not None and obs_b.wrist_rgb is not None
    assert obs_a.overhead_rgb.shape == (64, 64, 3)
    assert obs_a.wrist_rgb.shape == (64, 64, 3)
    np.testing.assert_array_equal(obs_a.overhead_rgb, obs_b.overhead_rgb)


def test_env_step_updates_state_and_detects_ood_lighting_variation() -> None:
    """Stepping advances physics and OOD visual randomization changes rendered pixels."""
    env_id = TabletopManipulationEnv(EnvConfig(render_cameras=True, image_size=64, seed=5))
    obs_id = env_id.reset(seed=5, ood_visual=False)

    env_ood = TabletopManipulationEnv(EnvConfig(render_cameras=True, image_size=64, seed=5))
    obs_ood = env_ood.reset(seed=5, ood_visual=True)

    # Physical state should match for same seed, while camera pixels differ under OOD visuals
    np.testing.assert_allclose(obs_id.target_pos, obs_ood.target_pos)
    assert obs_id.overhead_rgb is not None and obs_ood.overhead_rgb is not None
    assert not np.array_equal(obs_id.overhead_rgb, obs_ood.overhead_rgb)

    action = np.array([0.2, -0.1, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    next_obs, reward, terminated, truncated, info = env_id.step(action)
    assert next_obs.qpos.shape == obs_id.qpos.shape
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "ee_target_dist" in info
    assert "obstacle_clearance" in info


def test_env_reset_guarantees_initial_obstacle_clearance() -> None:
    """Every episode reset must start with positive obstacle clearance."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=0))
    for seed in range(1000, 1040):
        obs = env.reset(seed=seed)
        dist = float(np.linalg.norm(obs.ee_pos - obs.obstacle_pos))
        assert dist >= 0.145, f"Overlapping initial spawn on seed={seed}: dist={dist:.4f}"


def test_env_multi_object_task_id_switches_instruction_and_target() -> None:
    """Switching task_id on the same seed selects the corresponding object and language prompt."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=0))
    obs0 = env.reset(seed=55, task_id=0)
    obs1 = env.reset(seed=55, task_id=1)

    assert "green cube" in obs0.instruction
    assert "yellow block" in obs1.instruction
    assert float(np.linalg.norm(obs0.target_pos - obs1.target_pos)) >= 0.08
