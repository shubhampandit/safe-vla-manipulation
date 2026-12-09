"""Control Barrier Function Quadratic Program (CBF-QP) safety filter."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse

from safe_vla.types import FloatArray, KinematicsBackend, SafetyFilterResult


@dataclass(frozen=True)
class CBFQPConfig:
    """Configuration parameters for the CBF-QP velocity safety filter."""

    obstacle_radius: float = 0.06
    ee_radius: float = 0.04
    safety_margin: float = 0.015
    alpha_obstacle: float = 4.0
    alpha_workspace: float = 4.0
    alpha_joint: float = 4.0
    max_joint_vel: float = 1.5
    x_min: float = 0.12
    x_max: float = 0.72
    y_min: float = -0.35
    y_max: float = 0.35
    z_min: float = 0.04
    z_max: float = 0.65
    slack_penalty: float = 1e4
    modification_tol: float = 1e-3


class CBFSafetyFilter:
    """Projects nominal joint velocity commands onto a CBF-safe control invariant set.

    Solves the strictly convex QP:
        min_{dq, delta >= 0} 0.5 * ||dq - dq_nom||^2 + 0.5 * M * delta^2
    subject to:
        - Spherical obstacle avoidance CBF (with slack relaxation)
        - Cartesian workspace box CBFs (table floor z_min, bounds)
        - Joint position CBFs + joint velocity box constraints
    """

    def __init__(self, kinematics: KinematicsBackend, config: CBFQPConfig) -> None:
        self._kin = kinematics
        self._cfg = config
        self._q_min, self._q_max = kinematics.joint_limits()

    @property
    def config(self) -> CBFQPConfig:
        """Return immutable filter configuration."""
        return self._cfg

    def evaluate_barriers(self, q: FloatArray, obstacle_pos: FloatArray) -> dict[str, float]:
        """Compute scalar barrier values ``h(q)`` (safe when all values >= 0)."""
        ee_pos = self._kin.forward_kinematics(q)
        obs = np.asarray(obstacle_pos, dtype=np.float64)
        safe_dist = self._cfg.obstacle_radius + self._cfg.ee_radius + self._cfg.safety_margin
        h_obs = float(np.dot(ee_pos - obs, ee_pos - obs) - safe_dist * safe_dist)

        return {
            "obstacle": h_obs,
            "x_min": float(ee_pos[0] - self._cfg.x_min),
            "x_max": float(self._cfg.x_max - ee_pos[0]),
            "y_min": float(ee_pos[1] - self._cfg.y_min),
            "y_max": float(self._cfg.y_max - ee_pos[1]),
            "z_min": float(ee_pos[2] - self._cfg.z_min),
            "z_max": float(self._cfg.z_max - ee_pos[2]),
        }

    def filter_command(
        self,
        q: FloatArray,
        nominal_dq: FloatArray,
        obstacle_pos: FloatArray,
    ) -> SafetyFilterResult:
        """Project ``nominal_dq`` onto the nearest safe joint velocity ``safe_dq``."""
        t0 = time.perf_counter()
        n = self._kin.num_joints

        q_arr = np.asarray(q, dtype=np.float64)
        dq_nom = np.asarray(nominal_dq, dtype=np.float64)
        obs = np.asarray(obstacle_pos, dtype=np.float64)

        if q_arr.shape != (n,):
            raise ValueError(f"Expected q of shape ({n},), got {q_arr.shape}.")
        if dq_nom.shape != (n,):
            raise ValueError(f"Expected nominal_dq of shape ({n},), got {dq_nom.shape}.")
        if obs.shape != (3,):
            raise ValueError(f"Expected obstacle_pos of shape (3,), got {obs.shape}.")

        ee_pos = self._kin.forward_kinematics(q_arr)
        jac = self._kin.position_jacobian(q_arr)
        barriers = self.evaluate_barriers(q_arr, obs)
        min_h = min(barriers.values())

        # Variables x = [dq (n), slack (1)]
        rows: list[FloatArray] = []
        lower_bounds: list[float] = []
        upper_bounds: list[float] = []

        # 1. Spherical obstacle CBF: 2*(ee - obs)^T * J * dq + slack >= -alpha_obs * h_obs
        grad_obs = 2.0 * (ee_pos - obs) @ jac
        row_obs = np.zeros(n + 1, dtype=np.float64)
        row_obs[:n] = grad_obs
        row_obs[n] = 1.0
        rows.append(row_obs)
        lower_bounds.append(-self._cfg.alpha_obstacle * barriers["obstacle"])
        upper_bounds.append(np.inf)

        # 2. Workspace box CBFs along x, y, z
        box_specs = [
            (0, 1.0, barriers["x_min"]),
            (0, -1.0, barriers["x_max"]),
            (1, 1.0, barriers["y_min"]),
            (1, -1.0, barriers["y_max"]),
            (2, 1.0, barriers["z_min"]),
            (2, -1.0, barriers["z_max"]),
        ]
        for axis, sign, h_val in box_specs:
            row_box = np.zeros(n + 1, dtype=np.float64)
            row_box[:n] = sign * jac[axis, :]
            row_box[n] = 1.0
            rows.append(row_box)
            lower_bounds.append(-self._cfg.alpha_workspace * h_val)
            upper_bounds.append(np.inf)

        # 3. Combined joint velocity + joint position CBF bounds:
        #    max(-v_max, -alpha_j*(q - q_min)) <= dq_i <= min(v_max, alpha_j*(q_max - q))
        v_low = np.maximum(-self._cfg.max_joint_vel, -self._cfg.alpha_joint * (q_arr - self._q_min))
        v_high = np.minimum(self._cfg.max_joint_vel, self._cfg.alpha_joint * (self._q_max - q_arr))
        # Handle slight numerical overshoot if q starts outside [q_min, q_max]
        v_low = np.minimum(v_low, v_high)

        for idx in range(n):
            row_j = np.zeros(n + 1, dtype=np.float64)
            row_j[idx] = 1.0
            rows.append(row_j)
            lower_bounds.append(float(v_low[idx]))
            upper_bounds.append(float(v_high[idx]))

        # 4. Non-negative slack: slack >= 0
        row_slack = np.zeros(n + 1, dtype=np.float64)
        row_slack[n] = 1.0
        rows.append(row_slack)
        lower_bounds.append(0.0)
        upper_bounds.append(np.inf)

        a_mat = sparse.csc_matrix(np.vstack(rows))
        p_diag = np.ones(n + 1, dtype=np.float64)
        p_diag[n] = self._cfg.slack_penalty
        p_mat = sparse.diags(p_diag, format="csc")

        q_vec = np.zeros(n + 1, dtype=np.float64)
        q_vec[:n] = -dq_nom

        solver = osqp.OSQP()
        solver.setup(
            P=p_mat,
            q=q_vec,
            A=a_mat,
            l=np.asarray(lower_bounds, dtype=np.float64),
            u=np.asarray(upper_bounds, dtype=np.float64),
            verbose=False,
            eps_abs=1e-6,
            eps_rel=1e-6,
            polishing=True,
        )
        res = solver.solve()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if res.info.status_val not in (1, 2) or res.x is None:
            safe_fallback = np.clip(np.zeros(n, dtype=np.float64), v_low, v_high)
            return SafetyFilterResult(
                safe_dq=safe_fallback,
                nominal_dq=dq_nom.copy(),
                was_modified=True,
                min_barrier_value=min_h,
                slack=float("inf"),
                qp_status="fallback",
                solve_time_ms=elapsed_ms,
            )

        safe_dq = np.asarray(res.x[:n], dtype=np.float64)
        slack_val = float(max(0.0, res.x[n]))
        was_modified = bool(np.linalg.norm(safe_dq - dq_nom) > self._cfg.modification_tol)

        return SafetyFilterResult(
            safe_dq=safe_dq,
            nominal_dq=dq_nom.copy(),
            was_modified=was_modified,
            min_barrier_value=min_h,
            slack=slack_val,
            qp_status="solved",
            solve_time_ms=elapsed_ms,
        )
