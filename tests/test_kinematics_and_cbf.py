"""Unit tests for kinematics backends and CBF-QP safety filter."""

from __future__ import annotations

import numpy as np
import pytest

from safe_vla.envs.tabletop_mujoco import EnvConfig, TabletopManipulationEnv
from safe_vla.kinematics import MuJoCoKinematicsBackend
from safe_vla.safety.cbf_qp import CBFQPConfig, CBFSafetyFilter


def test_mujoco_jacobian_matches_finite_differences() -> None:
    """Analytical position Jacobian must match central finite differences."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=42))
    env.reset(seed=42)
    backend = MuJoCoKinematicsBackend(
        model=env.model,
        ee_site_name="ee_site",
        arm_joint_names=env.arm_joint_names,
    )
    q = np.array([0.2, -0.5, 0.7, -0.3, 0.4, -0.2], dtype=np.float64)
    jac_analytical = backend.position_jacobian(q)

    eps = 1e-6
    jac_fd = np.zeros_like(jac_analytical)
    for idx in range(q.shape[0]):
        dq = np.zeros_like(q)
        dq[idx] = eps
        p_plus = backend.forward_kinematics(q + dq)
        p_minus = backend.forward_kinematics(q - dq)
        jac_fd[:, idx] = (p_plus - p_minus) / (2.0 * eps)

    np.testing.assert_allclose(jac_analytical, jac_fd, atol=1e-5)


def test_cbf_passes_safe_nominal_command_unchanged() -> None:
    """When well inside safe workspace and far from obstacle, nominal dq is preserved."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=7))
    obs = env.reset(seed=7)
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
            safety_margin=0.01,
            alpha_obstacle=5.0,
            alpha_workspace=5.0,
            alpha_joint=5.0,
            max_joint_vel=1.5,
        ),
    )

    q = obs.qpos[:6]
    far_obstacle = np.array([0.8, 0.8, 0.8], dtype=np.float64)
    nominal_dq = np.array([0.1, -0.05, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)

    result = cbf.filter_command(q=q, nominal_dq=nominal_dq, obstacle_pos=far_obstacle)

    assert result.qp_status == "solved"
    assert not result.was_modified
    np.testing.assert_allclose(result.safe_dq, nominal_dq, atol=1e-4)
    assert result.min_barrier_value > 0.0


def test_cbf_prevents_collision_when_nominal_command_drives_into_obstacle() -> None:
    """An adversarial velocity toward an obstacle must be redirected away from collision."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=11))
    env.reset(seed=11)
    backend = MuJoCoKinematicsBackend(
        model=env.model,
        ee_site_name="ee_site",
        arm_joint_names=env.arm_joint_names,
    )
    cbf_cfg = CBFQPConfig(
        obstacle_radius=0.06,
        ee_radius=0.04,
        safety_margin=0.015,
        alpha_obstacle=4.0,
        alpha_workspace=4.0,
        alpha_joint=4.0,
        max_joint_vel=1.5,
        z_min=0.04,
    )
    cbf = CBFSafetyFilter(kinematics=backend, config=cbf_cfg)

    q = np.array([0.0, 0.25, 0.35, 0.25, 0.0, 0.0], dtype=np.float64)
    ee_pos = backend.forward_kinematics(q)
    # Place obstacle directly +0.13 m along +X from EE (very close to safe radius 0.115 m)
    obstacle_pos = ee_pos + np.array([0.13, 0.0, 0.0], dtype=np.float64)

    # Compute a nominal command that explicitly pushes EE along +X into the obstacle
    jac = backend.position_jacobian(q)
    adversarial_ee_vel = np.array([0.5, 0.0, 0.0], dtype=np.float64)
    nominal_dq = np.linalg.pinv(jac) @ adversarial_ee_vel

    result = cbf.filter_command(q=q, nominal_dq=nominal_dq, obstacle_pos=obstacle_pos)

    assert result.qp_status == "solved"
    assert result.was_modified
    # Resulting EE velocity toward obstacle must satisfy CBF condition
    safe_ee_vel = jac @ result.safe_dq
    assert safe_ee_vel[0] < adversarial_ee_vel[0]
    # Simulate 20 small Euler steps using filtered commands: barrier must remain >= 0
    dt = 0.02
    q_curr = q.copy()
    safe_dist = cbf_cfg.obstacle_radius + cbf_cfg.ee_radius + cbf_cfg.safety_margin
    for _ in range(20):
        step_res = cbf.filter_command(q=q_curr, nominal_dq=nominal_dq, obstacle_pos=obstacle_pos)
        q_curr = q_curr + dt * step_res.safe_dq
        dist = float(np.linalg.norm(backend.forward_kinematics(q_curr) - obstacle_pos))
        assert dist >= safe_dist - 1e-3


def test_cbf_enforces_table_z_floor_constraint() -> None:
    """CBF must prevent the end-effector from crashing below z_min."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=3))
    env.reset(seed=3)
    backend = MuJoCoKinematicsBackend(
        model=env.model,
        ee_site_name="ee_site",
        arm_joint_names=env.arm_joint_names,
    )
    cbf_cfg = CBFQPConfig(z_min=0.10, alpha_workspace=4.0, max_joint_vel=1.5)
    cbf = CBFSafetyFilter(kinematics=backend, config=cbf_cfg)

    q = np.array([0.0, 0.25, 0.35, 0.25, 0.0, 0.0], dtype=np.float64)
    jac = backend.position_jacobian(q)
    # Drive straight downward (-Z)
    nominal_dq = np.linalg.pinv(jac) @ np.array([0.0, 0.0, -0.6], dtype=np.float64)

    q_curr = q.copy()
    for _ in range(30):
        res = cbf.filter_command(
            q=q_curr,
            nominal_dq=nominal_dq,
            obstacle_pos=np.array([2.0, 2.0, 2.0]),
        )
        q_curr = q_curr + 0.02 * res.safe_dq
        ee_z = float(backend.forward_kinematics(q_curr)[2])
        assert ee_z >= cbf_cfg.z_min - 2e-3


def test_cbf_rejects_mismatched_action_dimension() -> None:
    """Invalid joint vector dimensions must raise ValueError explicitly."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, seed=1))
    env.reset(seed=1)
    backend = MuJoCoKinematicsBackend(
        model=env.model,
        ee_site_name="ee_site",
        arm_joint_names=env.arm_joint_names,
    )
    cbf = CBFSafetyFilter(kinematics=backend, config=CBFQPConfig())

    with pytest.raises(ValueError, match="Expected"):
        cbf.filter_command(
            q=np.zeros(3),
            nominal_dq=np.zeros(6),
            obstacle_pos=np.zeros(3),
        )


def test_cbf_maintains_zero_collisions_in_closed_loop_mujoco_under_adversarial_policy() -> None:
    """In full MuJoCo PD dynamics, CBF must achieve 0 collisions even if nominal policy targets obstacle."""
    env = TabletopManipulationEnv(EnvConfig(render_cameras=False, max_steps=60, seed=17))
    obs = env.reset(seed=17)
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
            safety_margin=0.028,
            z_min=0.020,
            alpha_obstacle=2.5,
            alpha_workspace=4.0,
            max_joint_vel=1.5,
        ),
    )

    for _ in range(60):
        jac = backend.position_jacobian(obs.qpos)
        # Adversarial policy tries to drive EE directly into obstacle center at high speed
        v_adv = 1.2 * (obs.obstacle_pos - obs.ee_pos)
        dq_nom = np.linalg.pinv(jac) @ v_adv
        q_pred = obs.qpos + 0.03 * obs.qvel
        res = cbf.filter_command(q=q_pred, nominal_dq=dq_nom, obstacle_pos=obs.obstacle_pos)

        action = np.zeros(7, dtype=np.float64)
        action[:6] = res.safe_dq
        obs, _, _, _, info = env.step(action)
        assert not info["collision"], f"CBF failed to prevent collision: clearance={info['obstacle_clearance']:.4f}"

