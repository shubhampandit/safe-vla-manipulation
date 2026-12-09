"""Train and evaluate Language-Conditioned SafeVis-VLA with ResNet-18 FiLM & CBF-QP."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from safe_vla.data.augment import VisualAugmentConfig, apply_batch_visual_augmentation
from safe_vla.data.collector import SafeVLADataset
from safe_vla.envs.tabletop_mujoco import EnvConfig, TabletopManipulationEnv
from safe_vla.kinematics import MuJoCoKinematicsBackend
from safe_vla.models.diffusion_policy import DiffusionPolicyConfig, VisuomotorDiffusionPolicy
from safe_vla.models.text_encoder import encode_instruction_batch
from safe_vla.safety.cbf_qp import CBFQPConfig, CBFSafetyFilter


def set_deterministic_seed(seed: int) -> None:
    """Fix RNG seeds across NumPy and PyTorch for reproducible experiments."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_policy(
    model: VisuomotorDiffusionPolicy,
    state_mean: NDArray[np.float32],
    state_std: NDArray[np.float32],
    action_mean: NDArray[np.float32],
    action_std: NDArray[np.float32],
    device: torch.device,
    use_cbf: bool,
    ood_visual: bool,
    num_episodes: int = 10,
    base_seed: int = 2000,
    exec_horizon: int = 4,
    save_video_path: Path | None = None,
) -> dict[str, float]:
    """Roll out closed-loop VLA policy and report success, grounding, safety, and latency."""
    env = TabletopManipulationEnv(
        EnvConfig(
            render_cameras=True,
            image_size=model.cfg.image_size,
            max_steps=180,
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

    model.eval()
    success_count = 0
    wrong_object_count = 0
    collision_episodes = 0
    total_cbf_mods = 0
    total_steps = 0
    min_clearance_all = float("inf")
    latencies_ms: list[float] = []
    video_frames: list[Any] = []

    try:
        for idx in range(num_episodes):
            obs = env.reset(seed=base_seed + idx, ood_visual=ood_visual, task_id=idx % 2)
            tok_t = encode_instruction_batch([obs.instruction]).to(device)
            done = False
            ep_collision = False
            ep_success = False
            ep_wrong_obj = False
            chunk: NDArray[np.float32] | None = None
            chunk_step = exec_horizon
            gen = torch.Generator(device=device).manual_seed(base_seed + idx)

            while not done:
                if chunk is None or chunk_step >= exec_horizon:
                    assert obs.overhead_rgb is not None and obs.wrist_rgb is not None
                    t0 = time.perf_counter()
                    over_t = (
                        torch.from_numpy(obs.overhead_rgb.astype(np.float32) / 255.0)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(device)
                    )
                    wrist_t = (
                        torch.from_numpy(obs.wrist_rgb.astype(np.float32) / 255.0)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(device)
                    )
                    state_raw = np.concatenate(
                        [obs.qpos, obs.ee_pos, [obs.gripper_state]],
                        axis=0,
                    ).astype(np.float32)
                    state_norm = (state_raw - state_mean) / state_std
                    state_t = torch.from_numpy(state_norm).unsqueeze(0).to(device)

                    pred_norm = model.predict_action_chunk(
                        over_t, wrist_t, state_t, tok_t, generator=gen
                    )
                    chunk = pred_norm.squeeze(0).cpu().numpy() * action_std + action_mean
                    chunk_step = 0
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                action = chunk[chunk_step].astype(np.float64).copy()
                chunk_step += 1

                if use_cbf:
                    q_pred = obs.qpos + 0.03 * obs.qvel
                    cbf_res = cbf.filter_command(
                        q=q_pred,
                        nominal_dq=action[:6],
                        obstacle_pos=obs.obstacle_pos,
                    )
                    action[:6] = cbf_res.safe_dq
                    if cbf_res.was_modified:
                        total_cbf_mods += 1

                if save_video_path is not None and idx == 0:
                    assert obs.overhead_rgb is not None and obs.wrist_rgb is not None
                    video_frames.append(np.concatenate([obs.overhead_rgb, obs.wrist_rgb], axis=1))

                obs, _, terminated, truncated, info = env.step(action)
                total_steps += 1
                min_clearance_all = min(min_clearance_all, float(info["obstacle_clearance"]))
                ep_collision = ep_collision or bool(info["collision"])
                ep_wrong_obj = ep_wrong_obj or bool(info["wrong_object_goal"])
                ep_success = ep_success or bool(terminated)
                done = terminated or truncated

            if ep_success:
                success_count += 1
            if ep_wrong_obj and not ep_success:
                wrong_object_count += 1
            if ep_collision:
                collision_episodes += 1
    finally:
        env.close()

    if save_video_path is not None and video_frames:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(save_video_path), video_frames, fps=25)

    return {
        "success_rate": success_count / max(1, num_episodes),
        "wrong_object_rate": wrong_object_count / max(1, num_episodes),
        "collision_rate": collision_episodes / max(1, num_episodes),
        "min_clearance_m": min_clearance_all,
        "cbf_intervention_rate": total_cbf_mods / max(1, total_steps),
        "mean_policy_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }


def save_ablation_plot(results: dict[str, Any], out_path: Path) -> None:
    """Plot training loss and Success vs Collision rates across ID/OOD and Raw/CBF."""
    labels = ["ID Raw", "ID + CBF", "OOD Raw", "OOD + CBF"]
    keys = ["id_raw", "id_cbf", "ood_raw", "ood_cbf"]
    success_vals = [results[k]["success_rate"] * 100.0 for k in keys]
    collision_vals = [results[k]["collision_rate"] * 100.0 for k in keys]

    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(results["loss_history"], color="#1f77b4", linewidth=2.0)
    axes[0].set_title("VLA Diffusion Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Noise Loss")
    axes[0].grid(alpha=0.3)

    axes[1].bar(x - width / 2, success_vals, width, label="Success Rate (%)", color="#2ca02c")
    axes[1].bar(x + width / 2, collision_vals, width, label="Collision Rate (%)", color="#d62728")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Closed-Loop VLA Evaluation: ID vs OOD Visual Shifts")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    """Train language-conditioned SafeVis-VLA and save checkpoint + ablation metrics."""
    parser = argparse.ArgumentParser(description="Train SafeVis-VLA Diffusion Policy.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/demos"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/vla_v1"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--pretrained-vision", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--color-jitter", type=float, default=0.0)
    parser.add_argument("--save-eval-video", action="store_true")
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset = SafeVLADataset(
        data_dir=args.data_dir,
        action_horizon=args.action_horizon,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    cfg = DiffusionPolicyConfig(
        image_size=args.image_size,
        state_dim=10,
        action_dim=7,
        action_horizon=args.action_horizon,
        num_train_timesteps=100,
        num_inference_steps=10,
        pretrained_vision=args.pretrained_vision,
    )
    model = VisuomotorDiffusionPolicy(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aug_cfg = VisualAugmentConfig(color_channel_jitter=args.color_jitter)
    aug_gen = torch.Generator(device=device).manual_seed(args.seed)

    print(
        f"Training device={device} | amp={use_amp} | pretrained={args.pretrained_vision} | "
        f"augment={args.augment} | samples={len(dataset)} | epochs={args.epochs}",
        flush=True,
    )
    loss_history: list[float] = []
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in loader:
            over = batch["overhead_rgb"].to(device, non_blocking=True)
            wrist = batch["wrist_rgb"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            toks = batch["token_ids"].to(device, non_blocking=True)
            actions = batch["action_chunk"].to(device, non_blocking=True)

            if args.augment:
                over, wrist = apply_batch_visual_augmentation(
                    over, wrist, config=aug_cfg, generator=aug_gen
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model.compute_loss(
                    overhead_rgb=over,
                    wrist_rgb=wrist,
                    state=state,
                    token_ids=toks,
                    actions=actions,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(float(loss.item()))

        scheduler.step()
        mean_loss = float(np.mean(epoch_losses))
        loss_history.append(mean_loss)

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "state_mean": dataset.state_mean,
                    "state_std": dataset.state_std,
                    "action_mean": dataset.action_mean,
                    "action_std": dataset.action_std,
                },
                args.out_dir / "best_policy.pt",
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs:03d} | train_loss={mean_loss:.5f}", flush=True)

    ckpt = torch.load(args.out_dir / "best_policy.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    results: dict[str, Any] = {
        "pretrained_vision": args.pretrained_vision,
        "augment": args.augment,
        "best_train_loss": best_loss,
        "loss_history": loss_history,
        "id_raw": evaluate_policy(
            model,
            dataset.state_mean,
            dataset.state_std,
            dataset.action_mean,
            dataset.action_std,
            device,
            use_cbf=False,
            ood_visual=False,
            num_episodes=args.eval_episodes,
        ),
        "id_cbf": evaluate_policy(
            model,
            dataset.state_mean,
            dataset.state_std,
            dataset.action_mean,
            dataset.action_std,
            device,
            use_cbf=True,
            ood_visual=False,
            num_episodes=args.eval_episodes,
        ),
        "ood_raw": evaluate_policy(
            model,
            dataset.state_mean,
            dataset.state_std,
            dataset.action_mean,
            dataset.action_std,
            device,
            use_cbf=False,
            ood_visual=True,
            num_episodes=args.eval_episodes,
            save_video_path=(args.out_dir / "ood_raw.mp4") if args.save_eval_video else None,
        ),
        "ood_cbf": evaluate_policy(
            model,
            dataset.state_mean,
            dataset.state_std,
            dataset.action_mean,
            dataset.action_std,
            device,
            use_cbf=True,
            ood_visual=True,
            num_episodes=args.eval_episodes,
            save_video_path=(args.out_dir / "ood_cbf.mp4") if args.save_eval_video else None,
        ),
    }
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_ablation_plot(results, args.out_dir / "ablation_summary.png")
    print(json.dumps({k: v for k, v in results.items() if k != "loss_history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
