"""Post-confirmatory accuracy-versus-budget reliability from the sealed E006B table.

For each method and reveal budget, report the fraction of confirmation profiles
whose error is at or below fixed tolerances. This translates the confirmed mean
effects into the question a practitioner asks: how many target energies are
needed for a given share of profiles to be reconstructed within tolerance?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from deep_torsion_profile_selection.analysis.practical_operating_characteristics import (  # noqa: E501
    _bootstrap_statistic,
    _seed,
    _sha256,
    collapse_profiles,
)


def reliability_by_budget(
    collapsed: pd.DataFrame,
    *,
    methods: list[str],
    metrics: list[str],
    budgets: list[int],
    thresholds: list[float],
    bootstrap_repeats: int,
    seed_salt: str,
) -> pd.DataFrame:
    """Fraction of profiles within each tolerance, with profile-bootstrap intervals."""
    records: list[dict[str, object]] = []
    for method in methods:
        for budget in budgets:
            group = collapsed[
                (collapsed["method"] == method) & (collapsed["budget"] == budget)
            ].sort_values("profile")
            if group.empty:
                raise ValueError(f"No rows for {method} at budget {budget}")
            for metric in metrics:
                values = group[metric].to_numpy(dtype=float)
                for threshold in thresholds:
                    low, high = _bootstrap_statistic(
                        values,
                        lambda sample, cut=threshold: np.mean(sample <= cut, axis=1),
                        repeats=bootstrap_repeats,
                        seed=_seed(seed_salt, method, budget, metric, threshold),
                    )
                    records.append(
                        {
                            "method": method,
                            "budget": budget,
                            "metric": metric,
                            "threshold_kcal_mol": threshold,
                            "rate": float(np.mean(values <= threshold)),
                            "ci_low": low,
                            "ci_high": high,
                            "profile_count": int(len(values)),
                            "bootstrap_repeats": bootstrap_repeats,
                        }
                    )
    return pd.DataFrame.from_records(records)


def run(config_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = config["inputs"]["acquisition_table"]
    source_path = Path(source["path"])
    observed_hash = _sha256(source_path)
    if observed_hash != source["sha256"]:
        raise ValueError(f"Acquisition table hash mismatch: {observed_hash}")
    analysis = config["analysis"]
    frame = pd.read_csv(source_path)
    expected = config["expected"]
    if len(frame) != int(expected["acquisition_rows"]):
        raise ValueError(f"Unexpected acquisition rows: {len(frame)}")
    collapsed = collapse_profiles(frame, list(analysis["metrics"]))
    for method in analysis["methods"]:
        for budget in analysis["budgets"]:
            count = collapsed[
                (collapsed["method"] == method) & (collapsed["budget"] == budget)
            ]["profile"].nunique()
            if count != int(expected["profile_count"]):
                raise ValueError(f"{method} budget {budget} has {count} profiles")
    table = reliability_by_budget(
        collapsed,
        methods=list(analysis["methods"]),
        metrics=list(analysis["metrics"]),
        budgets=[int(value) for value in analysis["budgets"]],
        thresholds=[float(value) for value in analysis["thresholds_kcal_mol"]],
        bootstrap_repeats=int(analysis["bootstrap_repeats"]),
        seed_salt=str(analysis["bootstrap_seed_salt"]),
    )
    output = Path(config["outputs"]["reliability"])
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    audit = {
        "experiment": config["experiment"],
        "classification": config["classification"],
        "status": "passed",
        "input": {"path": source_path.as_posix(), "sha256": observed_hash},
        "rows": int(len(table)),
        "output": {"path": output.as_posix(), "sha256": _sha256(output)},
        "note": (
            "Descriptive post-confirmatory summary of the unchanged E006B "
            "output; it cannot alter the confirmation decision."
        ),
    }
    audit_path = Path(config["outputs"]["audit"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    audit = run(arguments.config)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
