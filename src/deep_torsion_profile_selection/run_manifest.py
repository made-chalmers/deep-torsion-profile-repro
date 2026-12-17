"""Write compact, content-addressed provenance for a material experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .dataset_audit import sha256_file


def artifact(path_value: str) -> dict[str, object]:
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": path.as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def run(config_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    packages = {}
    for package in config["packages"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    manifest = {
        "experiment_id": config["experiment_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": config["command"],
        "git_commit": commit or None,
        "checkpoint_sha256": config["checkpoint_sha256"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "config": artifact(config_path.as_posix()),
        "inputs": [artifact(path) for path in config["input_artifacts"]],
        "implementations": [
            artifact(path) for path in config["implementation_artifacts"]
        ],
        "outputs": [artifact(path) for path in config["output_artifacts"]],
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    output = Path(config["output_json"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    manifest = run(args.config)
    print(
        json.dumps(
            {
                "experiment_id": manifest["experiment_id"],
                "manifest_payload_sha256": manifest["manifest_payload_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
