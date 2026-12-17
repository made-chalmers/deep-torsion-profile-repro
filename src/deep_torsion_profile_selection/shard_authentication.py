"""Authenticate a pinned local THEMol shard without opening scientific targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .dataset_audit import sha256_file


def run(config_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = Path(config["path"])
    if not source.is_file():
        raise FileNotFoundError(source)
    size = source.stat().st_size
    digest = sha256_file(source)
    checks = {
        "size_matches": size == int(config["expected_size_bytes"]),
        "sha256_matches": digest == config["expected_sha256"],
    }
    result = {
        "experiment_id": config["experiment_id"],
        "dataset_id": config["dataset_id"],
        "revision": config["revision"],
        "path": str(source),
        "size_bytes": size,
        "sha256": digest,
        "expected_xet_hash": config["expected_xet_hash"],
        "target_accessed": False,
        "checks": checks,
        "passed": all(checks.values()),
    }
    output = Path(config["output_json"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
