"""Summarize the E024 runs (spin multiplicity 0 as registered, and 1) for the revision.

Reads the two E024 output directories and writes compact tables of the positive
control, the six-label means and paired effects under the registered and the
offset-invariant formulation, the learning curve, committee-based selection,
the shape indicators and the posterior check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

POPULATIONS = ("external", "confirmation", "selective")


def six_label_means(directory: Path, population: str, variant: str) -> dict[str, float]:
    table = pd.read_csv(directory / f"e024_{population}_{variant}_acquisition.csv.gz")
    if population == "selective":
        return {}
    six = table[table["budget"] == 6].groupby(["method", "profile"])[["profile_mae", "barrier_abs_error"]].mean()
    result = {}
    for method in ("learned_active", "zero_shot_active", "learned_equal", "learned_variance", "path_gp_active"):
        rows = six.loc[method]
        result[f"{method}_mae"] = float(rows["profile_mae"].mean())
        result[f"{method}_barrier"] = float(rows["barrier_abs_error"].mean())
        result[f"{method}_within_1"] = float(np.mean(rows["profile_mae"] <= 1.0))
        result[f"{method}_barrier_within_0p5"] = float(np.mean(rows["barrier_abs_error"] <= 0.5))
    zero = table[(table["budget"] == 0) & (table["method"].isin(["learned_active", "zero_shot_active"]))]
    for method, group in zero.groupby("method"):
        result[f"{method}_prior_mae"] = float(group["profile_mae"].mean())
        result[f"{method}_prior_rank_below_0p8"] = float(np.mean(group["profile_spearman"] < 0.8))
        result[f"{method}_prior_median_rank"] = float(group["profile_spearman"].median())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spin0", required=True)
    parser.add_argument("--spin1", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    runs = {"spin0": Path(args.spin0), "spin1": Path(args.spin1)}
    means, effects, curves, committee, checks, report = [], [], [], [], [], {}
    for name, directory in runs.items():
        report[name] = json.loads((directory / "e024_report.json").read_text())
        for population in POPULATIONS:
            for variant in ("registered", "offset_invariant"):
                values = six_label_means(directory, population, variant)
                if values:
                    means.append({"run": name, "population": population, "variant": variant, **values})
        frame = pd.read_csv(directory / "e024_e022_effects.csv")
        frame.insert(0, "run", name)
        effects.append(frame)
        frame = pd.read_csv(directory / "e024_learning_curve.csv")
        frame.insert(0, "run", name)
        curves.append(frame)
        frame = pd.read_csv(directory / "e024_committee_acquisition.csv.gz")
        reference = pd.concat(
            [
                pd.read_csv(directory / f"e024_confirmation_{variant}_acquisition.csv.gz").assign(variant=variant)
                for variant in ("registered", "offset_invariant")
            ]
        )
        reference = reference[reference["method"].isin(["learned_active", "learned_variance", "learned_equal"])]
        combined = pd.concat([frame, reference[frame.columns.intersection(reference.columns)]])
        summary = combined.groupby(["variant", "method", "budget"])[["profile_mae", "barrier_abs_error"]].mean().reset_index()
        summary.insert(0, "run", name)
        committee.append(summary)
        frame = pd.read_csv(directory / "e024_posterior_check_summary.csv")
        frame.insert(0, "run", name)
        checks.append(frame)
    pd.DataFrame(means).to_csv(output / "e024_six_label_means.csv", index=False)
    pd.concat(effects).to_csv(output / "e024_effects.csv", index=False)
    pd.concat(curves).to_csv(output / "e024_learning_curve.csv", index=False)
    pd.concat(committee).to_csv(output / "e024_committee_summary.csv", index=False)
    pd.concat(checks).to_csv(output / "e024_posterior_check_summary.csv", index=False)
    (output / "e024_reports.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(means).round(3).T.to_string())


if __name__ == "__main__":
    main()
