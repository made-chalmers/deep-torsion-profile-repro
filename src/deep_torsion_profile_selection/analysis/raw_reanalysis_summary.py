"""Summarize the E023 raw-data reanalysis into the revision tables.

Writes per-budget means and fractions with paired profile-bootstrap intervals for
every prior-free search, the census of scan discontinuities and DFT extrema, and
the six-label errors of the confirmed methods with and without a discontinuity.
All quantities are descriptive and post-confirmatory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPEATS = 5000
SEED = 20261204


def bootstrap(values: np.ndarray, statistic, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    draws = rng.integers(0, len(values), size=(REPEATS, len(values)))
    replicates = np.apply_along_axis(statistic, 1, values[draws])
    return float(statistic(values)), float(np.percentile(replicates, 2.5)), float(np.percentile(replicates, 97.5))


def budget_summary(searches: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (method, budget), group in searches.groupby(["method", "budget"], sort=True):
        record = {"method": method, "budget": int(budget), "profile_count": len(group)}
        for column, metric, statistic in (
            ("barrier_mean", "barrier_abs_error", np.mean),
            ("barrier_within_0p5", "barrier_abs_error", lambda x: np.mean(x <= 0.5)),
            ("profile_mae_mean", "profile_mae", np.mean),
            ("profile_within_1", "profile_mae", lambda x: np.mean(x <= 1.0)),
        ):
            estimate, low, high = bootstrap(group[metric].to_numpy(float), statistic, rng)
            record.update({column: estimate, f"{column}_low": low, f"{column}_high": high})
        rows.append(record)
    return pd.DataFrame(rows)


def stratified_effects(stored: pd.DataFrame, flag: pd.Series, label: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    six = stored[(stored["budget"] == 6) & stored["method"].isin(
        ["learned_active", "zero_shot_active", "learned_equal"])]
    six = six.groupby(["method", "profile"])[["profile_mae", "barrier_abs_error"]].mean()
    rows = []
    for value, profiles in flag.groupby(flag).groups.items():
        for metric in ("profile_mae", "barrier_abs_error"):
            proposed = six.loc["learned_active"].loc[profiles, metric].to_numpy(float)
            record = {
                "stratum": f"{label}={value}",
                "profile_count": len(profiles),
                "metric": metric,
                "learned_active_mean": float(proposed.mean()),
            }
            for comparator in ("zero_shot_active", "learned_equal"):
                other = six.loc[comparator].loc[profiles, metric].to_numpy(float)
                paired = np.column_stack([proposed, other])

                def reduction(sample: np.ndarray) -> float:
                    return 1.0 - sample[:, 0].mean() / sample[:, 1].mean()

                draws = rng.integers(0, len(paired), size=(REPEATS, len(paired)))
                replicates = np.array([reduction(paired[index]) for index in draws])
                record.update(
                    {
                        f"{comparator}_mean": float(other.mean()),
                        f"reduction_vs_{comparator}": reduction(paired),
                        f"reduction_vs_{comparator}_low": float(np.percentile(replicates, 2.5)),
                        f"reduction_vs_{comparator}_high": float(np.percentile(replicates, 97.5)),
                    }
                )
            rows.append(record)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e023-directory", required=True)
    parser.add_argument("--tables", default="results/tables")
    args = parser.parse_args()
    source = Path(args.e023_directory)
    tables = Path(args.tables)

    searches = pd.read_csv(source / "e023_prior_free_budgets.csv.gz")
    summary = budget_summary(searches)
    summary.to_csv(tables / "e023_prior_free_budget_summary.csv", index=False)

    scan = pd.read_csv(source / "e023_scan_characteristics.csv")
    stored = pd.read_csv(tables / "e006b_confirmation_sparse_acquisition.csv.gz")
    indexed = scan.set_index("profile")
    kink = (indexed["adjacent_pairs_heavy_symmetric_jump_over_60"] > 0).rename("discontinuity")
    raw_kink = indexed["adjacent_pairs_heavy_jump_over_60"] > 0
    effects = stratified_effects(stored, kink, "symmetric_heavy_torsion_switch_over_60deg")
    effects.to_csv(tables / "e023_scan_discontinuity_effects.csv", index=False)

    full = scan[scan["full_circle"].astype(bool)]
    report = {
        "profiles": int(len(scan)),
        "full_circle_profiles": int(len(full)),
        "central_bond_in_ring": int(scan["central_bond_in_ring"].sum()),
        "frames_with_bond_change_any": int((scan["frames_with_bond_change"] > 0).sum()),
        "symmetric_heavy_switch_over_60_profiles": int(kink.sum()),
        "symmetric_heavy_switch_over_30_profiles": int(
            (scan["adjacent_pairs_heavy_symmetric_jump_over_30"] > 0).sum()
        ),
        "raw_heavy_switch_over_60_profiles": int(raw_kink.sum()),
        "symmetric_polar_h_switch_over_60_profiles": int(
            (scan["adjacent_pairs_polar_h_symmetric_jump_over_60"] > 0).sum()
        ),
        "median_switch_pairs_when_present": float(
            scan.loc[kink.values, "adjacent_pairs_heavy_symmetric_jump_over_60"].median()
        ) if kink.any() else 0.0,
        "switch_by_ring_central_bond": scan.assign(switch=kink.values)
        .groupby("central_bond_in_ring")["switch"].agg(["sum", "size"]).to_dict(orient="index"),
        "median_max_energy_step_at_switch_kcal_mol": float(
            scan.loc[kink.values, "max_energy_step_at_symmetric_switch_kcal_mol"].median()
        ) if kink.any() else 0.0,
        "median_energy_step_kcal_mol": float(scan["median_energy_step_kcal_mol"].median()),
        "dft_minima_distribution_full_circle": full["dft_local_minima"].value_counts().sort_index().to_dict(),
        "dft_maxima_distribution_full_circle": full["dft_local_maxima"].value_counts().sort_index().to_dict(),
        "more_than_one_minimum_fraction_full_circle": float((full["dft_local_minima"] > 1).mean()),
        "atom_map_consistent": scan["atom_map_consistent"].astype(str).value_counts().to_dict(),
        "median_abs_raw_energy": float(scan["median_abs_raw_energy"].median()),
    }
    reference = stored[stored["method"] == "learned_active"].groupby(["budget", "profile"])[
        ["barrier_abs_error", "profile_mae"]
    ].mean().groupby("budget").agg(
        barrier_mean=("barrier_abs_error", "mean"),
        barrier_within_0p5=("barrier_abs_error", lambda x: np.mean(x <= 0.5)),
        profile_mae_mean=("profile_mae", "mean"),
    )
    report["learned_active_reference"] = reference.round(4).to_dict(orient="index")
    for method in sorted(summary["method"].unique()):
        rows = summary[summary["method"] == method].set_index("budget")
        crossing = {}
        for budget in (4, 6):
            for column in ("barrier_mean", "barrier_within_0p5"):
                target = reference.loc[budget, column]
                better = rows[column] <= target if column == "barrier_mean" else rows[column] >= target
                crossing[f"{column}_matching_learned_{budget}"] = (
                    int(better[better].index.min()) if better.any() else None
                )
        report[f"budgets_to_match::{method}"] = crossing
    (tables / "e023_summary_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print(summary[summary["budget"].isin([4, 6, 8, 10, 12])].round(3).to_string(index=False))
    print(effects.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
