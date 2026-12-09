"""Core domain types and protocols for kinematics, safety filtering, and simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class EnvObservation:
    """Immutable observation snapshot from the tabletop manipulation environment."""

    qpos: FloatArray
    qvel: FloatArray
    ee_pos: FloatArray
    target_pos: FloatArray
    goal_pos: FloatArray
    obstacle_pos: FloatArray
    gripper_state: float
    instruction: str
    overhead_rgb: UInt8Array | None = None
    wrist_rgb: UInt8Array | None = None


@dataclass(frozen=True)
class SafetyFilterResult:
    """Result returned by a Control Barrier Function QP safety filter."""

    safe_dq: FloatArray
    nominal_dq: FloatArray
    was_modified: bool
    min_barrier_value: float
    slack: float
    qp_status: Literal["solved", "fallback"]
    solve_time_ms: float


@runtime_checkable
class KinematicsBackend(Protocol):
    """Protocol for pure, side-effect-free forward kinematics and Jacobian queries."""

    @property
    def num_joints(self) -> int:
        """Return the number of controlled arm joints."""
        ...

    def joint_limits(self) -> tuple[FloatArray, FloatArray]:
        """Return ``(q_min, q_max)`` joint position bounds in radians."""
        ...

    def forward_kinematics(self, q: FloatArray) -> FloatArray:
        """Compute 3D end-effector position ``[x, y, z]`` for joint configuration ``q``."""
        ...

    def position_jacobian(self, q: FloatArray) -> FloatArray:
        """Compute ``(3, num_joints)`` translational Jacobian at configuration ``q``."""
        ...
