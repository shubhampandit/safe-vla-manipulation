"""Self-contained Kaggle P100 runner for 300-demo hue-preserving ResNet-18 FiLM VLA."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


def _install_runtime_deps() -> None:
    pkgs = ["mujoco>=3.2.0", "osqp>=0.6.7", "einops>=0.8.0", "imageio[ffmpeg]>=2.34.0"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _locate_src_root() -> Path:
    candidates = [
        Path("/kaggle/input/safe-vla-manipulation-src/src"),
        Path("/kaggle/input/datasets"),
    ]
    for cand in candidates:
        if (cand / "safe_vla").is_dir():
            return cand
    for hit in Path("/kaggle/input").rglob("safe_vla"):
        if hit.is_dir():
            return hit.parent
    raise FileNotFoundError("Could not locate safe_vla package under /kaggle/input")


def main() -> None:
    """Collect 300 balanced multi-object demos and train hue-preserving ResNet-18 FiLM VLA."""
    _install_runtime_deps()
    src_root = _locate_src_root()
    sys.path.insert(0, str(src_root))

    import torch

    from safe_vla.data.collector import collect_demonstrations

    scripts_dir = src_root.parent / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import train_diffusion as td  # type: ignore[import-not-found]

    work_dir = Path("/kaggle/working")
    demo_dir = Path("/tmp/demos_300")

    print("Collecting 300 balanced multi-object demos (domain_rand_prob=0.35)...", flush=True)
    summary = collect_demonstrations(
        output_dir=demo_dir,
        num_episodes=300,
        base_seed=0,
        image_size=96,
        only_successful=True,
        save_preview_video=True,
        domain_rand_prob=0.35,
    )
    print(
        f"Demos collected: {summary.num_saved}/{summary.num_attempted} "
        f"(success={summary.num_success}, collisions={summary.num_collisions})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kaggle training device: {device}", flush=True)

    out_dir = work_dir / "run_resnet18_vla_hue_300"
    argv_backup = sys.argv
    sys.argv = [
        "train_diffusion.py",
        "--data-dir",
        str(demo_dir),
        "--out-dir",
        str(out_dir),
        "--epochs",
        "180",
        "--batch-size",
        "64",
        "--lr",
        "3e-4",
        "--eval-episodes",
        "20",
        "--pretrained-vision",
        "--augment",
        "--color-jitter",
        "0.0",
        "--save-eval-video",
    ]
    try:
        td.main()
    finally:
        sys.argv = argv_backup

    metrics = json.loads((out_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    (work_dir / "kaggle_v5_results.json").write_text(
        json.dumps({"resnet18_vla_hue_300": metrics}, indent=2),
        encoding="utf-8",
    )
    print("Saved /kaggle/working/kaggle_v5_results.json", flush=True)


if __name__ == "__main__":
    main()
