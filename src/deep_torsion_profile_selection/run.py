"""
Entry point for running experiments.

The template records basic provenance for each run before project-specific
experiment logic is added.
"""

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _current_git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run project experiment")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--small", action="store_true", help="Run small test")
    args = parser.parse_args()

    print(f"Running experiment with config {args.config}")
    if args.small:
        print("Running a small test.")

    now_utc = datetime.now(timezone.utc)
    run_id = now_utc.strftime("%Y%m%dT%H%M%S%fZ")
    runs_root = Path("runs")
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "run_id": run_id,
        "timestamp_utc": now_utc.isoformat().replace("+00:00", "Z"),
        "config_path": args.config,
        "small": args.small,
        "git_commit": _current_git_commit(),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    config_src = Path(args.config)
    if config_src.exists():
        shutil.copy2(config_src, run_dir / config_src.name)
    else:
        print(
            f"Warning: configuration file {args.config} not found; "
            "provenance will be incomplete."
        )

    # TODO: Insert actual experiment logic here.
    print(f"Provenance recorded in {run_dir}")


if __name__ == "__main__":
    main()
