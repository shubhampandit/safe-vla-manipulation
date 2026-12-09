"""CLI script to collect CBF-safe expert demonstrations and render a preview video."""

from __future__ import annotations

import argparse
from pathlib import Path

from safe_vla.data.collector import collect_demonstrations


def main() -> None:
    """Parse CLI arguments and run demonstration collection."""
    parser = argparse.ArgumentParser(description="Collect CBF-safe manipulation demonstrations.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/demos"))
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--save-preview", action="store_true")
    args = parser.parse_args()

    summary = collect_demonstrations(
        output_dir=args.output_dir,
        num_episodes=args.num_episodes,
        base_seed=args.seed,
        image_size=args.image_size,
        only_successful=True,
        save_preview_video=args.save_preview,
    )
    print(
        f"Collected {summary.num_saved}/{summary.num_attempted} episodes "
        f"(success={summary.num_success}, collisions={summary.num_collisions}) -> {summary.output_dir}"
    )
    if summary.preview_video is not None:
        print(f"Saved preview video: {summary.preview_video}")


if __name__ == "__main__":
    main()
