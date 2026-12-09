"""CBF-safe scripted pick-and-place expert demonstrator using nullspace IK + CBF-QP."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from safe_vla.safety.cbf_qp import CBFSafetyFilter
from safe_vla.types import EnvObservation, FloatArray, KinematicsBackend


class _Phase(Enum):
    APPROACH_ABOVE = auto()
    DESCEND = auto()
    GRASP = auto()
    LIFT = auto()
    TRANSPORT = auto()
    LOWER_TO_GOAL = auto()
    RELEASE = auto()


@dataclass(frozen=True)
class ExpertConfig:
    """Hyperparameters for the scripted pick-and-place expert."""

    hover_height: float = 0.14
    grasp_z: float = 0.023
    lift_height: float = 0.16
    place_z: float = 0.036
    kp_pos: float = 5.5
    kp_null: float = 2.5
    max_ee_speed: float = 0.45
    pos_tol: float = 0.025
    grasp_steps: int = 12
    damping: float = 1e-2


class ScriptedPickPlaceExpert:
    """State-machine expert that tracks Cartesian waypoints through a CBF-QP safety filter."""

    def __init__(
        self,
        kinematics: KinematicsBackend,
        cbf: CBFSafetyFilter,
        config: ExpertConfig | None = None,
    ) -> None:
        self._kin = kinematics
        self._cbf = cbf
        self._cfg = config or ExpertConfig()
        self._phase = _Phase.APPROACH_ABOVE
        self._phase_steps = 0

    def reset(self) -> None:
        """Reset internal phase state at the start of an episode."""
        self._phase = _Phase.APPROACH_ABOVE
        self._phase_steps = 0

    def _compute_waypoint_and_gripper(self, obs: EnvObservation) -> tuple[FloatArray, float]:
        cube = obs.target_pos
        goal = obs.goal_pos
        ee = obs.ee_pos

        if self._phase == _Phase.APPROACH_ABOVE:
            target = np.array([cube[0], cube[1], self._cfg.hover_height], dtype=np.float64)
            if np.linalg.norm(ee - target) < self._cfg.pos_tol:
                self._phase = _Phase.DESCEND
                self._phase_steps = 0
            return target, 0.0

        if self._phase == _Phase.DESCEND:
            target = np.array([cube[0], cube[1], self._cfg.grasp_z], dtype=np.float64)
            if np.linalg.norm(ee - target) < self._cfg.pos_tol or self._phase_steps > 35:
                self._phase = _Phase.GRASP
                self._phase_steps = 0
            return target, 0.0

        if self._phase == _Phase.GRASP:
            target = np.array([cube[0], cube[1], self._cfg.grasp_z], dtype=np.float64)
            if self._phase_steps >= self._cfg.grasp_steps:
                self._phase = _Phase.LIFT
                self._phase_steps = 0
            return target, 1.0

        if self._phase == _Phase.LIFT:
            target = np.array([cube[0], cube[1], self._cfg.lift_height], dtype=np.float64)
            if ee[2] >= self._cfg.lift_height - 0.025 or self._phase_steps > 25:
                self._phase = _Phase.TRANSPORT
                self._phase_steps = 0
            return target, 1.0

        if self._phase == _Phase.TRANSPORT:
            # Bias intermediate transport above/around obstacle height if far from goal XY
            xy_dist = float(np.linalg.norm(ee[:2] - goal[:2]))
            waypoint_z = self._cfg.lift_height if xy_dist > 0.06 else self._cfg.hover_height
            target = np.array([goal[0], goal[1], waypoint_z], dtype=np.float64)
            if xy_dist < self._cfg.pos_tol:
                self._phase = _Phase.LOWER_TO_GOAL
                self._phase_steps = 0
            return target, 1.0

        if self._phase == _Phase.LOWER_TO_GOAL:
            target = np.array([goal[0], goal[1], self._cfg.place_z], dtype=np.float64)
            if np.linalg.norm(ee - target) < self._cfg.pos_tol or self._phase_steps > 30:
                self._phase = _Phase.RELEASE
                self._phase_steps = 0
            return target, 1.0

        # _Phase.RELEASE
        target = np.array([goal[0], goal[1], self._cfg.hover_height], dtype=np.float64)
        return target, 0.0

    def _compute_obstacle_detour_velocity(
        self,
        ee_pos: FloatArray,
        target_pos: FloatArray,
        obstacle_pos: FloatArray,
    ) -> FloatArray:
        """Compute smooth desired EE velocity with tangential obstacle guidance."""
        err = target_pos - ee_pos
        v_goal = self._cfg.kp_pos * err
        speed = float(np.linalg.norm(v_goal))
        if speed > self._cfg.max_ee_speed:
            v_goal = v_goal * (self._cfg.max_ee_speed / speed)

        # Add gentle tangential & upward guidance before CBF wall so arm glides around obstacle
        diff = ee_pos - obstacle_pos
        dist = float(np.linalg.norm(diff))
        safe_dist = (
            self._cbf.config.obstacle_radius
            + self._cbf.config.ee_radius
            + self._cbf.config.safety_margin
        )
        influence_dist = safe_dist + 0.045
        if dist < influence_dist and dist > 1e-5:
            normal = diff / dist
            # Prefer passing over (+Z) or laterally around obstacle rather than dead-stopping
            tangent = np.array([-normal[1], normal[0], 0.6], dtype=np.float64)
            tangent /= max(1e-5, float(np.linalg.norm(tangent)))
            weight = (influence_dist - dist) / 0.045
            goal_scale = min(1.0, float(np.linalg.norm(err)) / 0.04)
            v_goal = v_goal + 0.25 * weight * goal_scale * (normal + 0.7 * tangent)
            speed_total = float(np.linalg.norm(v_goal))
            if speed_total > self._cfg.max_ee_speed:
                v_goal = v_goal * (self._cfg.max_ee_speed / speed_total)
        return v_goal

    def act(self, obs: EnvObservation) -> FloatArray:
        """Compute a 7-D CBF-safe action ``[dq_0..dq_5, gripper]`` for the current observation."""
        self._phase_steps += 1
        waypoint, gripper_cmd = self._compute_waypoint_and_gripper(obs)

        q = obs.qpos
        jac = self._kin.position_jacobian(q)
        v_des = self._compute_obstacle_detour_velocity(obs.ee_pos, waypoint, obs.obstacle_pos)

        # Damped least-squares pseudoinverse
        jjt = jac @ jac.T + (self._cfg.damping**2) * np.eye(3, dtype=np.float64)
        jac_pinv = jac.T @ np.linalg.inv(jjt)
        dq_task = jac_pinv @ v_des

        # Nullspace posture: keep wrist vertical (j1 + j2 + j3 = 0) and fingers aligned (j0 + j4 + j5 = 0)
        q_posture_err = np.zeros_like(q)
        q_posture_err[3] = -(q[1] + q[2] + q[3])
        q_posture_err[4] = -0.5 * (q[0] + q[4] + q[5])
        q_posture_err[5] = -0.5 * (q[0] + q[4] + q[5])
        null_proj = np.eye(q.shape[0], dtype=np.float64) - jac_pinv @ jac
        dq_nominal = dq_task + null_proj @ (self._cfg.kp_null * q_posture_err)

        q_pred = q + 0.03 * obs.qvel
        cbf_result = self._cbf.filter_command(
            q=q_pred,
            nominal_dq=dq_nominal,
            obstacle_pos=obs.obstacle_pos,
        )
        action = np.zeros(7, dtype=np.float64)
        action[:6] = cbf_result.safe_dq
        action[6] = gripper_cmd
        return action
