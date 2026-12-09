"""TDD tests for the CBF-safe scripted pick-and-place expert and dataset collector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from safe_vla.data.collector import SafeVLADataset, collect_demonstrations
from safe_vla.envs.tabletop_mujoco import EnvConfig, TabletopManipulationEnv
from safe_vla.experts.scripted_pick_place import ExpertConfig, ScriptedPickPlaceExpert
from safe_vla.kinematics import MuJoCoKinematicsBackend
from safe_vla.safety.cbf_qp import CBFQPConfig, CBFSafetyFilter


def test_scripted_expert_succeeds_without_obstacle_collision() -> None:
    """Expert with CBF safety filter must transport cube to goal with zero collisions."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, max_steps=180, seed=10))
    backend = MuJoCoKinematicsBackend(
        model=env.model,
        ee_site_name="ee_site",
        arm_joint_names=env.arm_joint_names,
    )
    cbf = CBFSafetyFilter(
        kinematics=backend,
        config=CBFQPConfig(
            obstacle_radius=0.06,
            ee_radius=0.04,
            safety_margin=0.024,
            z_min=0.020,
            alpha_obstacle=3.0,
            alpha_workspace=5.0,
            max_joint_vel=1.5,
        ),
    )
    expert = ScriptedPickPlaceExpert(kinematics=backend, cbf=cbf, config=ExpertConfig())

    successes = 0
    for seed in (10, 21, 32):
        obs = env.reset(seed=seed)
        expert.reset()
        done = False
        while not done:
            action = expert.act(obs)
            obs, _, terminated, truncated, info = env.step(action)
            assert not info["collision"], f"Collision occurred on seed={seed} at step={info['step']}"
            done = terminated or truncated
            if terminated:
                successes += 1

    assert successes >= 2, f"Expected at least 2/3 expert successes, got {successes}/3"


def test_collect_demonstrations_and_load_dataset(tmp_path: Path) -> None:
    """Collector saves episodes to disk and SafeVLADataset yields normalized action chunks."""
    out_dir = tmp_path / "demos"
    summary = collect_demonstrations(
        output_dir=out_dir,
        num_episodes=2,
        base_seed=100,
        image_size=64,
        only_successful=False,
    )
    assert summary.num_saved == 2
    npz_files = sorted(out_dir.glob("episode_*.npz"))
    assert len(npz_files) == 2

    dataset = SafeVLADataset(
        data_dir=out_dir,
        action_horizon=8,
        obs_horizon=1,
    )
    assert len(dataset) > 10
    sample = dataset[0]
    assert sample["overhead_rgb"].shape == (3, 64, 64)
    assert sample["wrist_rgb"].shape == (3, 64, 64)
    assert sample["state"].shape == (10,)
    assert sample["token_ids"].shape == (16,)
    assert sample["action_chunk"].shape == (8, 7)
    assert np.isfinite(sample["action_chunk"].numpy()).all()
