"""Demonstration collector and PyTorch action-chunk dataset for language-conditioned VLA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import imageio.v2 as imageio
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from safe_vla.envs.tabletop_mujoco import EnvConfig, TabletopManipulationEnv
from safe_vla.experts.scripted_pick_place import ExpertConfig, ScriptedPickPlaceExpert
from safe_vla.kinematics import MuJoCoKinematicsBackend
from safe_vla.models.text_encoder import tokenize_instruction
from safe_vla.safety.cbf_qp import CBFQPConfig, CBFSafetyFilter


class PolicySample(TypedDict):
    """Single training sample returned by ``SafeVLADataset``."""

    overhead_rgb: torch.Tensor
    wrist_rgb: torch.Tensor
    state: torch.Tensor
    token_ids: torch.Tensor
    action_chunk: torch.Tensor


@dataclass(frozen=True)
class CollectionSummary:
    """Statistics produced after collecting expert demonstrations."""

    num_attempted: int
    num_saved: int
    num_success: int
    num_collisions: int
    output_dir: Path
    preview_video: Path | None


def collect_demonstrations(
    output_dir: Path,
    num_episodes: int = 50,
    base_seed: int = 0,
    image_size: int = 96,
    max_steps: int = 180,
    only_successful: bool = True,
    save_preview_video: bool = False,
    domain_rand_prob: float = 0.0,
) -> CollectionSummary:
    """Run the CBF-safe expert on multi-object tasks and persist demonstrations as ``.npz``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    env = TabletopManipulationEnv(
        EnvConfig(
            render_cameras=True,
            image_size=image_size,
            max_steps=max_steps,
            seed=base_seed,
        )
    )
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
    dr_rng = np.random.default_rng(base_seed + 9999)

    num_attempted = 0
    num_saved = 0
    num_success = 0
    num_collisions = 0
    preview_frames: list[NDArray[np.uint8]] = []

    seed = base_seed
    try:
        while num_saved < num_episodes and num_attempted < num_episodes * 3:
            task_id = num_saved % 2
            use_ood = bool(dr_rng.random() < domain_rand_prob)
            obs = env.reset(seed=seed, ood_visual=use_ood, task_id=task_id)
            expert.reset()
            seed += 1
            num_attempted += 1

            overhead_list: list[NDArray[np.uint8]] = []
            wrist_list: list[NDArray[np.uint8]] = []
            state_list: list[NDArray[np.float32]] = []
            action_list: list[NDArray[np.float32]] = []
            instruction = obs.instruction

            ep_success = False
            ep_collision = False
            done = False

            while not done:
                assert obs.overhead_rgb is not None and obs.wrist_rgb is not None
                action = expert.act(obs)

                overhead_list.append(obs.overhead_rgb)
                wrist_list.append(obs.wrist_rgb)
                state_vec = np.concatenate(
                    [obs.qpos, obs.ee_pos, [obs.gripper_state]],
                    axis=0,
                ).astype(np.float32)
                state_list.append(state_vec)
                action_list.append(action.astype(np.float32))

                if save_preview_video and num_saved == 0:
                    side_by_side = np.concatenate([obs.overhead_rgb, obs.wrist_rgb], axis=1)
                    preview_frames.append(side_by_side)

                obs, _, terminated, truncated, info = env.step(action)
                ep_collision = ep_collision or bool(info["collision"])
                ep_success = ep_success or bool(terminated)
                done = terminated or truncated

            if ep_success:
                num_success += 1
            if ep_collision:
                num_collisions += 1

            if only_successful and (not ep_success or ep_collision):
                continue

            ep_path = output_dir / f"episode_{num_saved:04d}.npz"
            np.savez_compressed(
                ep_path,
                overhead_rgb=np.stack(overhead_list, axis=0),
                wrist_rgb=np.stack(wrist_list, axis=0),
                state=np.stack(state_list, axis=0),
                actions=np.stack(action_list, axis=0),
                instruction=np.asarray(instruction),
                task_id=np.asarray(task_id),
                success=np.asarray(ep_success),
                collision=np.asarray(ep_collision),
            )
            num_saved += 1
    finally:
        env.close()

    preview_path: Path | None = None
    if save_preview_video and preview_frames:
        preview_path = output_dir / "expert_preview.mp4"
        frames_for_io: list[Any] = preview_frames
        imageio.mimsave(str(preview_path), frames_for_io, fps=25)

    return CollectionSummary(
        num_attempted=num_attempted,
        num_saved=num_saved,
        num_success=num_success,
        num_collisions=num_collisions,
        output_dir=output_dir,
        preview_video=preview_path,
    )


class SafeVLADataset(Dataset[PolicySample]):
    """In-memory normalized action-chunk dataset for language-conditioned visuomotor training."""

    def __init__(
        self,
        data_dir: Path,
        action_horizon: int = 16,
        obs_horizon: int = 1,
    ) -> None:
        if obs_horizon != 1:
            raise ValueError("Only obs_horizon=1 is currently supported.")
        self._action_horizon = action_horizon

        files = sorted(data_dir.glob("episode_*.npz"))
        if not files:
            raise FileNotFoundError(f"No episode_*.npz files found in {data_dir}")

        self._episodes: list[dict[str, Any]] = []
        self._index: list[tuple[int, int]] = []
        all_states: list[NDArray[np.float32]] = []
        all_actions: list[NDArray[np.float32]] = []

        for ep_idx, path in enumerate(files):
            with np.load(path) as data:
                overhead = np.asarray(data["overhead_rgb"], dtype=np.uint8)
                wrist = np.asarray(data["wrist_rgb"], dtype=np.uint8)
                state = np.asarray(data["state"], dtype=np.float32)
                actions = np.asarray(data["actions"], dtype=np.float32)
                instruction = (
                    str(data["instruction"].item())
                    if "instruction" in data
                    else "pick the green cube and place it on the blue target"
                )

            token_ids = np.asarray(tokenize_instruction(instruction), dtype=np.int64)
            ep_len = actions.shape[0]
            self._episodes.append(
                {
                    "overhead_rgb": overhead,
                    "wrist_rgb": wrist,
                    "state": state,
                    "actions": actions,
                    "token_ids": token_ids,
                }
            )
            all_states.append(state)
            all_actions.append(actions)
            for t in range(ep_len):
                self._index.append((ep_idx, t))

        states_cat = np.concatenate(all_states, axis=0)
        actions_cat = np.concatenate(all_actions, axis=0)

        self.state_mean = states_cat.mean(axis=0)
        self.state_std = np.maximum(states_cat.std(axis=0), 1e-4)
        self.action_mean = actions_cat.mean(axis=0)
        self.action_std = np.maximum(actions_cat.std(axis=0), 1e-4)

    def __len__(self) -> int:
        """Return total number of timestep windows across all episodes."""
        return len(self._index)

    def __getitem__(self, idx: int) -> PolicySample:
        """Return normalized dual RGB images, state, language tokens, and padded action chunk."""
        ep_idx, t = self._index[idx]
        ep = self._episodes[ep_idx]

        overhead = np.asarray(ep["overhead_rgb"][t], dtype=np.float32) / 255.0
        wrist = np.asarray(ep["wrist_rgb"][t], dtype=np.float32) / 255.0
        state_norm = (np.asarray(ep["state"][t], dtype=np.float32) - self.state_mean) / self.state_std

        raw_actions = np.asarray(ep["actions"], dtype=np.float32)
        ep_len = raw_actions.shape[0]
        end_idx = min(ep_len, t + self._action_horizon)
        chunk = raw_actions[t:end_idx]
        if chunk.shape[0] < self._action_horizon:
            pad_len = self._action_horizon - chunk.shape[0]
            last_row = chunk[-1:].copy()
            last_row[0, :6] = 0.0
            pad = np.repeat(last_row, pad_len, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)

        chunk_norm = (chunk - self.action_mean) / self.action_std

        return PolicySample(
            overhead_rgb=torch.from_numpy(overhead).permute(2, 0, 1).contiguous(),
            wrist_rgb=torch.from_numpy(wrist).permute(2, 0, 1).contiguous(),
            state=torch.from_numpy(state_norm).contiguous(),
            token_ids=torch.from_numpy(ep["token_ids"]).contiguous(),
            action_chunk=torch.from_numpy(chunk_norm).contiguous(),
        )
