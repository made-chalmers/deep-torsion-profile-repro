"""Attribute the change between the registered and the corrected results (E024).

The registered predictions were generated with UMA-S 1.2 and the spin
multiplicity set to 0. E024 regenerated them with UMA-S 1.2.1, once with spin 0
and once with the correct multiplicity of 1. Comparing the three runs on the same
profiles separates the effect of the checkpoint version from that of the spin
input. For every population and stratum the pre-specified gates are evaluated
with the registered rule: the paired relative reduction must reach the minimum
effect and the lower 95% bootstrap bound must exceed zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from deep_torsion_profile_selection.endpoint_refinement import paired_effect

POPULATIONS = {
    "external": ("e005b_external_sparse_acquisition.csv.gz", "e005b_external_shard_validation.yaml"),
    "confirmation": ("e006b_confirmation_sparse_acquisition.csv.gz", "e006b_confirmation.yaml"),
    "selective": ("e016c_selective_sparse_acquisition.csv.gz", "e016c_selective_validation.yaml"),
}
METHODS = ("learned_active", "learned_equal", "learned_variance", "zero_shot_active")
METRICS = ("profile_mae", "barrier_abs_error")


def _strata(population: str, tables: Path) -> dict[str, set[str] | None]:
    if population != "selective":
        return {"all": None}
    frame = pd.read_csv(tables / "e016c_selective_profile_strata.csv", dtype=str)
    result: dict[str, set[str] | None] = {"all": None}
    for stratum, group in frame.groupby("stratum"):
        result[str(stratum)] = set(group["profile"])
    return result


def _per_profile(table: pd.DataFrame, budget: int) -> pd.DataFrame:
    rows = table[(table["budget"] == budget) & table["method"].isin(METHODS)]
    return rows.groupby(["method", "profile"])[list(METRICS)].mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--configs", default="configs/experiments")
    parser.add_argument("--spin0", required=True, help="E024 analyses directory, spin 0")
    parser.add_argument("--spin1", required=True, help="E024 analyses directory, spin 1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=5000)
    args = parser.parse_args()
    tables, output = Path(args.tables), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    runs = {
        "registered_uma_s_1p2_spin0": lambda population, stored: tables / stored,
        "regenerated_uma_s_1p2p1_spin0": lambda population, stored: Path(args.spin0)
        / f"e024_{population}_registered_acquisition.csv.gz",
        "regenerated_uma_s_1p2p1_spin1": lambda population, stored: Path(args.spin1)
        / f"e024_{population}_registered_acquisition.csv.gz",
    }
    means, gates = [], []
    for population, (stored, config_name) in POPULATIONS.items():
        config = yaml.safe_load((Path(args.configs) / config_name).read_text(encoding="utf-8"))
        strata = _strata(population, tables)
        for run, locate in runs.items():
            table = pd.read_csv(locate(population, stored), dtype={"profile": str})
            for stratum, members in strata.items():
                subset = table if members is None else table[table["profile"].isin(members)]
                for budget in (0, 6):
                    per_profile = _per_profile(subset, budget)
                    for method in METHODS:
                        values = per_profile.loc[method]
                        means.append(
                            {
                                "population": population,
                                "stratum": stratum,
                                "run": run,
                                "budget": budget,
                                "method": method,
                                "profiles": len(values),
                                "profile_mae": float(values["profile_mae"].mean()),
                                "barrier_abs_error": float(values["barrier_abs_error"].mean()),
                                "profile_mae_within_1": float(np.mean(values["profile_mae"] <= 1.0)),
                                "barrier_within_0p5": float(np.mean(values["barrier_abs_error"] <= 0.5)),
                            }
                        )
                six = _per_profile(subset, 6)
                proposed = six.loc["learned_active"]
                for comparator_index, (comparator, thresholds) in enumerate(config["primary_comparators"].items()):
                    control = six.loc[comparator].reindex(proposed.index)
                    for metric_index, (metric, key) in enumerate(
                        (("profile_mae", "minimum_profile_mae_reduction"), ("barrier_abs_error", "minimum_barrier_error_reduction"))
                    ):
                        result = paired_effect(
                            proposed.reset_index(),
                            control.reset_index(),
                            metric,
                            "relative_reduction",
                            args.repeats,
                            95_000 + comparator_index * 100 + metric_index,
                        )
                        effect, low, high = result["effect"], result["ci_low"], result["ci_high"]
                        minimum = float(thresholds[key])
                        gates.append(
                            {
                                "population": population,
                                "stratum": stratum,
                                "run": run,
                                "comparator": comparator,
                                "metric": metric,
                                "effect": effect,
                                "ci_low": low,
                                "ci_high": high,
                                "minimum_effect": minimum,
                                "material": effect >= minimum,
                                "interval_positive": low > 0,
                                "passes": bool(effect >= minimum and low > 0),
                            }
                        )
    pd.DataFrame(means).to_csv(output / "e024_attribution_means.csv", index=False)
    frame = pd.DataFrame(gates)
    frame.to_csv(output / "e024_attribution_gates.csv", index=False)
    summary = frame.groupby(["population", "stratum", "run"])["passes"].agg(["sum", "count"]).reset_index()
    summary.to_csv(output / "e024_attribution_gate_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
