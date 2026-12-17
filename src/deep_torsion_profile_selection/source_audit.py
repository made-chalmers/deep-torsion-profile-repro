"""Target-blind authentication of the pinned THEMol TorsionScan source."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen

import yaml

HUB_API = "https://huggingface.co/api/datasets"
VIEWER_API = "https://datasets-server.huggingface.co"


def _get_json(url: str) -> object:
    with urlopen(url, timeout=60) as response:  # noqa: S310 - pinned HTTPS APIs
        return json.load(response)


def run_audit(config_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_id = config["dataset_id"]
    info = _get_json(f"{HUB_API}/{dataset_id}")
    tree = _get_json(
        f"{HUB_API}/{dataset_id}/tree/{config['revision']}/TorsionScan"
        "?recursive=false&expand=true&limit=100"
    )
    rows = _get_json(
        f"{VIEWER_API}/rows?dataset={dataset_id.replace('/', '%2F')}"
        f"&config={config['viewer_config']}&split={config['viewer_split']}"
        "&offset=0&length=100"
    )
    assert isinstance(info, dict)
    assert isinstance(tree, list)
    assert isinstance(rows, dict)

    pilot_path = config["pilot_file"]["path"]
    pilot = next(item for item in tree if item.get("path") == pilot_path)
    fields = [feature["name"] for feature in rows["features"]]
    sample_rows = [item["row"] for item in rows["rows"]]
    card_license = str(info.get("cardData", {}).get("license", "")).lower()

    checks = {
        "repository_public": info.get("private") is False,
        "repository_ungated": info.get("gated") is False,
        "revision_matches": info.get("sha") == config["revision"],
        "license_matches": card_license == config["license"],
        "viewer_row_count_matches": rows.get("num_rows_total")
        == config["expected_rows"],
        "required_fields_present": set(config["required_fields"]).issubset(fields),
        "pilot_size_matches": pilot.get("size") == config["pilot_file"]["size_bytes"],
        "pilot_lfs_hash_matches": pilot.get("lfs", {}).get("oid")
        == config["pilot_file"]["lfs_sha256"],
        "sample_uuid_unique": len({row["uuid"] for row in sample_rows})
        == len(sample_rows),
        "sample_constraints_positive": all(
            int(row["num_constraints"]) > 0 for row in sample_rows
        ),
        "sample_file_matches": all(
            row["h5_file"] == "torsion_0.h5" for row in sample_rows
        ),
    }
    result = {
        "experiment_id": config["experiment_id"],
        "dataset_id": dataset_id,
        "revision": info.get("sha"),
        "license": card_license,
        "viewer_rows": rows.get("num_rows_total"),
        "viewer_fields": fields,
        "pilot_file": {
            "path": pilot_path,
            "size_bytes": pilot.get("size"),
            "lfs_sha256": pilot.get("lfs", {}).get("oid"),
            "xet_hash": pilot.get("xetHash"),
        },
        "checks": checks,
        "passed": all(checks.values()),
        "target_accessed": False,
    }

    output_json = Path(config["output_json"])
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    output_csv = Path(config["output_sample_csv"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=config["required_fields"])
        writer.writeheader()
        writer.writerows(sample_rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.config)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
