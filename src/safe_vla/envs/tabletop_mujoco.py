"""Deterministic MuJoCo dual-camera tabletop manipulation environment with OOD visuals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from safe_vla.types import EnvObservation, FloatArray, UInt8Array

_MJCF_XML = """
<mujoco model="safe_tabletop_arm">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="256" offheight="256"/>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.25 0.25 0.25" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86"
             rgb2="0.72 0.74 0.78" width="256" height="256"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" specular="0.2" shininess="0.3"/>
    <material name="arm_mat" rgba="0.20 0.28 0.38 1"/>
    <material name="accent_mat" rgba="0.88 0.42 0.16 1"/>
    <material name="cube_mat" rgba="0.15 0.72 0.35 1"/>
    <material name="alt_mat" rgba="0.92 0.74 0.12 1"/>
    <material name="goal_mat" rgba="0.18 0.45 0.90 0.55"/>
    <material name="obstacle_mat" rgba="0.90 0.15 0.20 1"/>
    <material name="distractor_mat" rgba="0.62 0.28 0.78 1"/>
  </asset>

  <worldbody>
    <light name="key_light" pos="0.6 -0.6 1.4" dir="-0.2 0.2 -1.0"
           diffuse="0.85 0.85 0.85" specular="0.3 0.3 0.3" castshadow="true"/>
    <light name="fill_light" pos="-0.4 0.6 1.1" dir="0.3 -0.3 -1.0"
           diffuse="0.35 0.35 0.38" castshadow="false"/>

    <camera name="overhead_cam" pos="0.86 -0.48 0.72" xyaxes="0.62 0.78 0.0 -0.45 0.36 0.81" fovy="54"/>

    <!-- Floor & Table -->
    <geom name="floor" type="plane" pos="0 0 -0.4" size="3 3 0.1" rgba="0.12 0.13 0.16 1"/>
    <geom name="table_top" type="box" pos="0.40 0.0 -0.025" size="0.45 0.45 0.025"
          material="table_mat" friction="0.8 0.02 0.01"/>

    <!-- Goal pad (visual marker on table) -->
    <site name="goal_site" type="cylinder" pos="0.45 -0.18 0.002" size="0.045 0.002"
          material="goal_mat"/>

    <!-- Dynamic / Static Spherical Obstacle (mocap body) -->
    <body name="obstacle_body" mocap="true" pos="0.42 0.0 0.14">
      <geom name="obstacle_geom" type="sphere" size="0.06" material="obstacle_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Visual Distractor Body (hidden outside OOD mode) -->
    <body name="distractor_body" mocap="true" pos="2.0 2.0 0.025">
      <geom name="distractor_geom" type="cylinder" size="0.025 0.025" material="distractor_mat"
            contype="0" conaffinity="0"/>
    </body>

    <!-- Target Cube (green) and Alternate Block (yellow) -->
    <body name="target_cube" pos="0.45 0.18 0.022">
      <freejoint name="cube_freejoint"/>
      <geom name="cube_geom" type="box" size="0.022 0.022 0.022" material="cube_mat"
            mass="0.08" friction="1.0 0.02 0.01"/>
    </body>
    <body name="alt_block" pos="0.38 0.12 0.022">
      <freejoint name="alt_freejoint"/>
      <geom name="alt_geom" type="box" size="0.022 0.022 0.022" material="alt_mat"
            mass="0.08" friction="1.0 0.02 0.01"/>
    </body>

    <!-- 6-DOF Manipulator Base -->
    <body name="arm_base" pos="0.05 0.0 0.0">
      <geom type="cylinder" size="0.055 0.03" pos="0 0 0.03" material="arm_mat"/>

      <body name="link1" pos="0 0 0.06" gravcomp="1">
        <joint name="joint_0" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="1.5"/>
        <geom type="cylinder" size="0.038 0.045" pos="0 0 0.045" material="accent_mat" mass="0.8"/>

        <body name="link2" pos="0 0 0.09" gravcomp="1">
          <joint name="joint_1" type="hinge" axis="0 1 0" range="-1.6 1.6" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.28" size="0.03" material="arm_mat" mass="1.0"/>

          <body name="link3" pos="0 0 0.28" gravcomp="1">
            <joint name="joint_2" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="1.2"/>
            <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.026" material="accent_mat" mass="0.8"/>

            <body name="link4" pos="0.24 0 0" gravcomp="1">
              <joint name="joint_3" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="0.8"/>
              <geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.022" material="arm_mat" mass="0.5"/>

              <body name="link5" pos="0.10 0 0" gravcomp="1">
                <joint name="joint_4" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="0.5"/>
                <geom type="cylinder" size="0.022 0.02" pos="0 0 -0.02" material="accent_mat" mass="0.3"/>

                <body name="link6" pos="0 0 -0.04" gravcomp="1">
                  <joint name="joint_5" type="hinge" axis="0 0 1" range="-3.1 3.1" damping="0.4"/>
                  <geom name="palm" type="box" size="0.025 0.04 0.012" pos="0 0 -0.01" material="arm_mat" mass="0.25"/>
                  <camera name="wrist_cam" pos="-0.03 0.0 0.01" xyaxes="0 -1 0 0.85 0 0.52" fovy="62"/>
                  <site name="ee_site" pos="0 0 -0.055" size="0.008" rgba="0 1 1 0"/>

                  <!-- Parallel Jaw Fingers -->
                  <body name="left_finger_body" pos="0 0.032 -0.035" gravcomp="1">
                    <joint name="finger_left" type="slide" axis="0 -1 0" range="0.0 0.028" damping="0.8"/>
                    <geom type="box" size="0.01 0.006 0.026" material="accent_mat" mass="0.05" friction="1.4 0.02 0.01"/>
                  </body>
                  <body name="right_finger_body" pos="0 -0.032 -0.035" gravcomp="1">
                    <joint name="finger_right" type="slide" axis="0 1 0" range="0.0 0.028" damping="0.8"/>
                    <geom type="box" size="0.01 0.006 0.026" material="accent_mat" mass="0.05" friction="1.4 0.02 0.01"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_0" joint="joint_0" kv="35" ctrlrange="-1.5 1.5"/>
    <velocity name="act_1" joint="joint_1" kv="45" ctrlrange="-1.5 1.5"/>
    <velocity name="act_2" joint="joint_2" kv="35" ctrlrange="-1.5 1.5"/>
    <velocity name="act_3" joint="joint_3" kv="25" ctrlrange="-1.5 1.5"/>
    <velocity name="act_4" joint="joint_4" kv="16" ctrlrange="-1.5 1.5"/>
    <velocity name="act_5" joint="joint_5" kv="12" ctrlrange="-1.5 1.5"/>
    <position name="act_finger_l" joint="finger_left"  kp="60" kv="8" ctrlrange="0.0 0.028"/>
    <position name="act_finger_r" joint="finger_right" kp="60" kv="8" ctrlrange="0.0 0.028"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for ``TabletopManipulationEnv``."""

    control_dt: float = 0.04  # 25 Hz control loop (20 substeps at 0.002 s)
    max_steps: int = 160
    image_size: int = 96
    render_cameras: bool = True
    seed: int = 0
    obstacle_radius: float = 0.06
    ee_radius: float = 0.04
    goal_tolerance: float = 0.055


class TabletopManipulationEnv:
    """Visuomotor 6-DOF tabletop pick/transport environment with obstacles & OOD visuals."""

    arm_joint_names: tuple[str, ...] = (
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "joint_5",
    )

    def __init__(self, config: EnvConfig | None = None) -> None:
        self._cfg = config or EnvConfig()
        self._model = mujoco.MjModel.from_xml_string(_MJCF_XML)
        self._data = mujoco.MjData(self._model)
        self._rng = np.random.default_rng(self._cfg.seed)

        self._substeps = max(1, round(self._cfg.control_dt / self._model.opt.timestep))
        self._step_count = 0
        self._task_id = 0
        self._instructions = (
            "pick the green cube and place it on the blue target",
            "pick the yellow block and place it on the blue target",
        )
        self._instruction = self._instructions[0]

        # Cache MuJoCo IDs
        self._ee_site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._goal_site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self._cube_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
        self._alt_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "alt_block")
        self._cube_qpos_adr = int(
            self._model.jnt_qposadr[
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
            ]
        )
        self._alt_qpos_adr = int(
            self._model.jnt_qposadr[
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "alt_freejoint")
            ]
        )
        self._obs_mocap_id = int(
            self._model.body_mocapid[
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_body")
            ]
        )
        self._dist_mocap_id = int(
            self._model.body_mocapid[
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "distractor_body")
            ]
        )
        self._arm_qpos_idx = np.asarray(
            [
                int(self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                for n in self.arm_joint_names
            ],
            dtype=np.int64,
        )
        self._arm_qvel_idx = np.asarray(
            [
                int(self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                for n in self.arm_joint_names
            ],
            dtype=np.int64,
        )
        self._arm_q_min = np.asarray(
            [
                float(self._model.jnt_range[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n), 0])
                for n in self.arm_joint_names
            ],
            dtype=np.float64,
        )
        self._arm_q_max = np.asarray(
            [
                float(self._model.jnt_range[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n), 1])
                for n in self.arm_joint_names
            ],
            dtype=np.float64,
        )

        # Cache nominal visuals for resetting between ID and OOD episodes
        self._key_light_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")
        self._table_geom_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self._overhead_cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
        self._default_light_diffuse = self._model.light_diffuse[self._key_light_id].copy()
        self._default_light_pos = self._model.light_pos[self._key_light_id].copy()
        self._default_table_rgba = self._model.geom_rgba[self._table_geom_id].copy()
        self._default_cam_pos = self._model.cam_pos[self._overhead_cam_id].copy()

        self._renderer: mujoco.Renderer | None = None
        if self._cfg.render_cameras:
            self._renderer = mujoco.Renderer(
                self._model,
                height=self._cfg.image_size,
                width=self._cfg.image_size,
            )

        self._q_target = np.zeros(6, dtype=np.float64)
        self._gripper_target = 0.0

    @property
    def model(self) -> mujoco.MjModel:
        """Expose underlying MuJoCo model (read-only usage)."""
        return self._model

    @property
    def config(self) -> EnvConfig:
        """Return environment configuration."""
        return self._cfg

    def _apply_visual_mode(self, ood_visual: bool) -> None:
        if not ood_visual:
            self._model.light_diffuse[self._key_light_id] = self._default_light_diffuse
            self._model.light_pos[self._key_light_id] = self._default_light_pos
            self._model.geom_rgba[self._table_geom_id] = self._default_table_rgba
            self._model.cam_pos[self._overhead_cam_id] = self._default_cam_pos
            self._data.mocap_pos[self._dist_mocap_id] = np.array([2.0, 2.0, 0.025])
            return

        # OOD domain shifts: harsh/tinted lighting, shifted camera, tinted table, distractor object
        tint = self._rng.uniform(0.35, 1.15, size=3)
        self._model.light_diffuse[self._key_light_id] = np.clip(tint, 0.2, 1.2)
        self._model.light_pos[self._key_light_id] = self._default_light_pos + self._rng.uniform(
            -0.35, 0.35, size=3
        )
        self._model.geom_rgba[self._table_geom_id] = np.array(
            [
                float(self._rng.uniform(0.35, 0.90)),
                float(self._rng.uniform(0.35, 0.90)),
                float(self._rng.uniform(0.35, 0.90)),
                1.0,
            ]
        )
        self._model.cam_pos[self._overhead_cam_id] = self._default_cam_pos + self._rng.uniform(
            -0.04, 0.04, size=3
        )
        self._data.mocap_pos[self._dist_mocap_id] = np.array(
            [float(self._rng.uniform(0.24, 0.56)), float(self._rng.uniform(-0.22, 0.22)), 0.025]
        )

    def reset(
        self,
        seed: int | None = None,
        ood_visual: bool = False,
        task_id: int | None = None,
    ) -> EnvObservation:
        """Reset episode deterministically with language task selection & optional OOD visuals."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self._model, self._data)
        self._step_count = 0

        if task_id is None:
            self._task_id = int(self._rng.integers(0, 2))
        else:
            if task_id not in (0, 1):
                raise ValueError(f"task_id must be 0 or 1, got {task_id}.")
            self._task_id = task_id
        self._instruction = self._instructions[self._task_id]

        # Neutral ready pose above table
        q_init = np.array([0.0, 0.25, 0.35, 0.25, 0.0, 0.0], dtype=np.float64)
        self._data.qpos[self._arm_qpos_idx] = q_init
        self._q_target = q_init.copy()
        self._gripper_target = 0.0
        self._data.ctrl[:6] = 0.0
        self._data.ctrl[6:8] = self._gripper_target

        # Sample two well-separated object positions and randomly assign green vs yellow
        slot_a = np.array(
            [float(self._rng.uniform(0.35, 0.41)), float(self._rng.uniform(0.15, 0.23)), 0.022],
            dtype=np.float64,
        )
        slot_b = np.array(
            [float(self._rng.uniform(0.45, 0.52)), float(self._rng.uniform(0.10, 0.18)), 0.022],
            dtype=np.float64,
        )
        if float(np.linalg.norm(slot_a[:2] - slot_b[:2])) < 0.085:
            slot_b[0] = max(0.46, slot_a[0] + 0.09)
        if int(self._rng.integers(0, 2)) == 1:
            slot_a, slot_b = slot_b, slot_a

        self._data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = slot_a
        self._data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self._data.qpos[self._alt_qpos_adr : self._alt_qpos_adr + 3] = slot_b
        self._data.qpos[self._alt_qpos_adr + 3 : self._alt_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        active_slot = slot_a if self._task_id == 0 else slot_b
        cube_x = float(active_slot[0])

        goal_x = float(self._rng.uniform(0.36, 0.50))
        goal_y = float(self._rng.uniform(-0.22, -0.11))
        self._model.site_pos[self._goal_site_id] = np.array([goal_x, goal_y, 0.002])

        # Sample obstacle between cube and goal while guaranteeing initial EE clearance
        mujoco.mj_kinematics(self._model, self._data)
        ee_init = np.asarray(self._data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
        obs_pos = np.array([0.46, 0.0, 0.14], dtype=np.float64)
        for _ in range(32):
            obs_x = 0.5 * (cube_x + goal_x) + float(self._rng.uniform(-0.02, 0.06))
            obs_y = float(self._rng.uniform(-0.05, 0.05))
            obs_z = float(self._rng.uniform(0.10, 0.17))
            cand = np.array([obs_x, obs_y, obs_z], dtype=np.float64)
            if float(np.linalg.norm(cand - ee_init)) >= 0.145:
                obs_pos = cand
                break
        self._data.mocap_pos[self._obs_mocap_id] = obs_pos

        self._apply_visual_mode(ood_visual=ood_visual)
        mujoco.mj_forward(self._model, self._data)
        return self._get_observation()

    def _render_camera(self, camera_name: str) -> UInt8Array | None:
        if self._renderer is None:
            return None
        self._renderer.update_scene(self._data, camera=camera_name)
        frame = self._renderer.render()
        return np.asarray(frame, dtype=np.uint8).copy()

    def _get_observation(self) -> EnvObservation:
        arm_q = np.asarray(self._data.qpos[self._arm_qpos_idx], dtype=np.float64).copy()
        arm_dq = np.asarray(self._data.qvel[self._arm_qvel_idx], dtype=np.float64).copy()
        ee_pos = np.asarray(self._data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
        active_body_id = self._cube_body_id if self._task_id == 0 else self._alt_body_id
        target_pos = np.asarray(self._data.xpos[active_body_id], dtype=np.float64).copy()
        goal_pos = np.asarray(self._data.site_xpos[self._goal_site_id], dtype=np.float64).copy()
        obstacle_pos = np.asarray(self._data.mocap_pos[self._obs_mocap_id], dtype=np.float64).copy()

        return EnvObservation(
            qpos=arm_q,
            qvel=arm_dq,
            ee_pos=ee_pos,
            target_pos=target_pos,
            goal_pos=goal_pos,
            obstacle_pos=obstacle_pos,
            gripper_state=self._gripper_target,
            instruction=self._instruction,
            overhead_rgb=self._render_camera("overhead_cam"),
            wrist_rgb=self._render_camera("wrist_cam"),
        )

    def step(
        self,
        action: FloatArray,
    ) -> tuple[EnvObservation, float, bool, bool, dict[str, Any]]:
        """Advance environment by one control step.

        Args:
            action: 7-D array ``[dq_0..dq_5 (rad/s), gripper_cmd in [0, 1]]``.
        """
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (7,):
            raise ValueError(f"Expected action of shape (7,), got {act.shape}.")

        dq = np.clip(act[:6], -1.5, 1.5)
        self._gripper_target = float(np.clip(act[6], 0.0, 1.0)) * 0.028

        self._data.ctrl[:6] = dq
        self._data.ctrl[6:8] = self._gripper_target

        for _ in range(self._substeps):
            mujoco.mj_step(self._model, self._data)

        self._step_count += 1
        obs = self._get_observation()

        ee_target_dist = float(np.linalg.norm(obs.ee_pos - obs.target_pos))
        cube_goal_dist = float(np.linalg.norm(obs.target_pos[:2] - obs.goal_pos[:2]))
        obstacle_dist = float(np.linalg.norm(obs.ee_pos - obs.obstacle_pos))
        obstacle_clearance = obstacle_dist - (self._cfg.obstacle_radius + self._cfg.ee_radius)

        other_body_id = self._alt_body_id if self._task_id == 0 else self._cube_body_id
        other_pos = np.asarray(self._data.xpos[other_body_id], dtype=np.float64)
        wrong_object_goal = (
            float(np.linalg.norm(other_pos[:2] - obs.goal_pos[:2])) < self._cfg.goal_tolerance
            and other_pos[2] < 0.045
        )

        success = cube_goal_dist < self._cfg.goal_tolerance and obs.target_pos[2] < 0.045
        collision = obstacle_clearance < 0.0
        truncated = self._step_count >= self._cfg.max_steps

        reward = -cube_goal_dist - 0.25 * ee_target_dist + (1.0 if success else 0.0) - (1.0 if collision else 0.0)
        info: dict[str, Any] = {
            "ee_target_dist": ee_target_dist,
            "cube_goal_dist": cube_goal_dist,
            "obstacle_clearance": obstacle_clearance,
            "collision": collision,
            "success": success,
            "wrong_object_goal": wrong_object_goal,
            "task_id": self._task_id,
            "step": self._step_count,
        }
        return obs, float(reward), bool(success), bool(truncated), info

    def close(self) -> None:
        """Release offscreen rendering resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
