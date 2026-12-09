"""Package source code and push/trigger the GPU training kernel via the Kaggle API."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def _resolve_kaggle_username(kaggle_dir: Path) -> str:
    env_user = os.environ.get("KAGGLE_USERNAME")
    if env_user:
        return env_user
    cfg_path = kaggle_dir / "kaggle.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Kaggle credentials not found at {cfg_path}. Set KAGGLE_USERNAME or place kaggle.json there."
        )
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    username = data.get("username")
    if not isinstance(username, str) or not username.strip():
        raise ValueError("Invalid kaggle.json: missing 'username' field.")
    return username.strip()


def prepare_dataset_bundle(project_root: Path, bundle_dir: Path, username: str) -> str:
    """Stage src/ and scripts/ into a clean Kaggle Dataset directory."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        project_root / "src",
        bundle_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )
    shutil.copytree(
        project_root / "scripts",
        bundle_dir / "scripts",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    dataset_slug = f"{username}/safe-vla-manipulation-src"
    metadata = {
        "title": "SafeVis-VLA Manipulation Source",
        "id": dataset_slug,
        "licenses": [{"name": "MIT"}],
    }
    (bundle_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return dataset_slug


def write_kernel_metadata(
    kernel_dir: Path,
    username: str,
    dataset_slug: str,
    slug: str = "safe-vla-diffusion-v3",
    machine_shape: str = "NvidiaTeslaP100",
) -> str:
    """Write kernel-metadata.json configured for Kaggle GPU execution."""
    kernel_slug = f"{username}/{slug}"
    metadata = {
        "id": kernel_slug,
        "title": slug,
        "code_file": "kaggle_train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "machine_shape": machine_shape,
        "dataset_sources": [dataset_slug],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return kernel_slug


def _run_kaggle(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["kaggle", *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> None:
    """Upload dataset bundle and push Kaggle GPU kernel."""
    parser = argparse.ArgumentParser(description="Upload SafeVis-VLA to Kaggle and start GPU run.")
    parser.add_argument(
        "--kaggle-dir",
        type=Path,
        default=Path(r"C:\Users\shubh\.kaggle"),
    )
    parser.add_argument("--machine-shape", type=str, default="NvidiaTeslaP100")
    parser.add_argument("--slug", type=str, default="safe-vla-diffusion-v3")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    bundle_dir = project_root / "kaggle_dataset"
    kernel_dir = project_root / "kaggle_kernel"

    username = _resolve_kaggle_username(args.kaggle_dir)
    dataset_slug = f"{username}/safe-vla-manipulation-src"
    if not args.skip_dataset:
        dataset_slug = prepare_dataset_bundle(project_root, bundle_dir, username)
    kernel_slug = write_kernel_metadata(
        kernel_dir,
        username=username,
        dataset_slug=dataset_slug,
        slug=args.slug,
        machine_shape=args.machine_shape,
    )
    print(f"Prepared dataset={dataset_slug} and kernel={kernel_slug}")

    if args.dry_run:
        return

    env = os.environ.copy()
    env["KAGGLE_CONFIG_DIR"] = str(args.kaggle_dir)

    if not args.skip_dataset:
        # Create dataset if new, else push new version
        ds_status = _run_kaggle(["datasets", "status", dataset_slug], env=env)
        if ds_status.returncode == 0:
            res_ds = _run_kaggle(
                ["datasets", "version", "-p", str(bundle_dir), "--dir-mode", "zip", "-m", "Update SafeVis-VLA source"],
                env=env,
            )
        else:
            res_ds = _run_kaggle(
                ["datasets", "create", "-p", str(bundle_dir), "--dir-mode", "zip"],
                env=env,
            )
        print(res_ds.stdout)
        if res_ds.returncode != 0:
            raise RuntimeError(f"Kaggle dataset upload failed: {res_ds.stderr}")

    res_kernel = _run_kaggle(["kernels", "push", "-p", str(kernel_dir)], env=env)
    print(res_kernel.stdout)
    if res_kernel.returncode != 0:
        raise RuntimeError(f"Kaggle kernel push failed: {res_kernel.stderr}")

    print(f"Monitor status with: kaggle kernels status {kernel_slug}")
    print(f"Download outputs with: kaggle kernels output {kernel_slug} -p kaggle_outputs")


if __name__ == "__main__":
    main()
