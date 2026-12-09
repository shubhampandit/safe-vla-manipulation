"""Pure kinematics backends (MuJoCo analytical & optional Pinocchio on Linux)."""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from safe_vla.types import FloatArray


class MuJoCoKinematicsBackend:
    """Side-effect-free forward kinematics and Jacobian computation using MuJoCo.

    Maintains a private ``MjData`` buffer so queries never mutate the live simulation.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        ee_site_name: str,
        arm_joint_names: Sequence[str],
    ) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self._site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        if self._site_id < 0:
            raise ValueError(f"Unknown MuJoCo site name: {ee_site_name!r}")

        self._joint_names = tuple(arm_joint_names)
        if not self._joint_names:
            raise ValueError("arm_joint_names must not be empty.")

        qpos_indices: list[int] = []
        dof_indices: list[int] = []
        q_min: list[float] = []
        q_max: list[float] = []

        for name in self._joint_names:
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id < 0:
                raise ValueError(f"Unknown MuJoCo joint name: {name!r}")
            qpos_indices.append(int(model.jnt_qposadr[jnt_id]))
            dof_indices.append(int(model.jnt_dofadr[jnt_id]))
            if model.jnt_limited[jnt_id]:
                q_min.append(float(model.jnt_range[jnt_id, 0]))
                q_max.append(float(model.jnt_range[jnt_id, 1]))
            else:
                q_min.append(-np.pi)
                q_max.append(np.pi)

        self._qpos_idx = np.asarray(qpos_indices, dtype=np.int64)
        self._dof_idx = np.asarray(dof_indices, dtype=np.int64)
        self._q_min = np.asarray(q_min, dtype=np.float64)
        self._q_max = np.asarray(q_max, dtype=np.float64)

    @property
    def num_joints(self) -> int:
        """Return the number of controlled arm joints."""
        return len(self._joint_names)

    def joint_limits(self) -> tuple[FloatArray, FloatArray]:
        """Return ``(q_min, q_max)`` joint limits in radians."""
        return self._q_min.copy(), self._q_max.copy()

    def _sync_kinematics(self, q: FloatArray) -> None:
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.shape != (self.num_joints,):
            raise ValueError(f"Expected joint vector of shape ({self.num_joints},), got {q_arr.shape}.")
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[self._qpos_idx] = q_arr
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)

    def forward_kinematics(self, q: FloatArray) -> FloatArray:
        """Return 3D end-effector position ``[x, y, z]`` for configuration ``q``."""
        self._sync_kinematics(q)
        return np.asarray(self._data.site_xpos[self._site_id], dtype=np.float64).copy()

    def position_jacobian(self, q: FloatArray) -> FloatArray:
        """Return the ``(3, num_joints)`` translational Jacobian at configuration ``q``."""
        self._sync_kinematics(q)
        jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self._model, self._data, jacp, None, self._site_id)
        return jacp[:, self._dof_idx].copy()
