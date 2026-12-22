"""E025B: use of the transferred correction when many molecules are screened.

The learned prior is applied to new molecules without any reference
calculation, and calculations are spent only where a decision is uncertain. The
margin that defines "uncertain" is set on shard 1 and applied to shards 2 and 3.

Usage:
    python -m deep_torsion_profile_selection.analysis.transfer_screening \
        --predictions <E024 analyses directory> --development-scans <csv> \
        --tables results/tables_corrected
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from deep_torsion_profile_selection.analysis.raw_reanalysis import bracketing_search
from deep_torsion_profile_selection.sparse_acquisition import acquisition_index, gp_posterior

PRIORS = {"learned": "torsion_local_uma_mlp", "uma": "zero_shot_uma_omol"}
STORED = {"learned": "learned_active", "uma": "zero_shot_active"}
CALIBRATION = "external"
EVALUATION = ("confirmation", "selective")
THRESHOLDS = (5.0, 10.0, 15.0, 20.0)
LENGTHSCALE, NOISE = 0.70, 0.0025
TRIAGE_LABELS, SEARCH_LABELS = 2, 10
# Initial energies of the search: four as in the main text; three and six are a
# sensitivity analysis added after the plan, so that the baseline is not weakened.
SEARCHES = {"search_10": 4, "search_10_initial3": 3, "search_10_initial6": 6}
MARGIN_PERCENTILE = 95.0
TOP_FRACTION = 0.10
BOOTSTRAP_REPEATS = 5000


def barrier_after(angles, target, prior, labels: int, marginalize: bool) -> float:
    """Predicted barrier after ``labels`` targeted calculations."""
    observed: list[int] = []
    rng = np.random.default_rng(0)  # unused by the targeted acquisition
    for step in range(labels + 1):
        mean, deviation = gp_posterior(angles, prior, target, observed, LENGTHSCALE, NOISE, marginalize)
        if step < labels:
            observed.append(acquisition_index(mean, deviation, observed, "active", rng))
    return float(np.ptp(mean))


def predicted_barriers(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # E024 evaluated the angles in single precision; the table stores them as text.
    table = table.assign(angle_rad=table["angle_rad"].astype(np.float32).astype(float))
    for profile, group in table.groupby("profile", sort=True):
        wide = group.pivot(index="angle_rad", columns="method", values="prediction_centered_kcal_mol").sort_index()
        target = group.drop_duplicates("angle_rad").set_index("angle_rad")["target_centered_kcal_mol"].sort_index()
        angles = wide.index.to_numpy(float)
        energies = target.to_numpy(float)
        row = {"profile": profile, "angles": len(angles), "dft": float(np.ptp(energies))}
        for name, column in PRIORS.items():
            prior = wide[column].to_numpy(float)
            row[f"{name}_0"] = float(np.ptp(prior))
            row[f"{name}_2"] = barrier_after(angles, energies, prior, TRIAGE_LABELS, True)
            row[f"{name}_2_centred"] = barrier_after(angles, energies, prior, TRIAGE_LABELS, False)
        # The search reports the range of its computed energies, a lower bound.
        labels = min(SEARCH_LABELS, len(angles))
        for name, initial in SEARCHES.items():
            found = bracketing_search(angles, energies, [labels], initial)[-1]
            row[name] = row["dft"] - found["barrier_abs_error"]
        rows.append(row)
    return pd.DataFrame(rows)


def positive_control(barriers: pd.DataFrame, stored: pd.DataFrame, centred: pd.DataFrame) -> float:
    """Largest difference between replayed and stored barrier errors."""
    largest = 0.0
    for name, method in STORED.items():
        for column, budget, source in ((f"{name}_0", 0, centred), (f"{name}_2_centred", 2, centred),
                                       (f"{name}_2", 2, stored)):
            rows = source[(source["method"] == method) & (source["budget"] == budget)]
            reference = rows.set_index("profile")["barrier_abs_error"].reindex(barriers["profile"])
            error = (barriers[column] - barriers["dft"]).abs().to_numpy(float)
            largest = max(largest, float(np.max(np.abs(error - reference.to_numpy(float)))))
    return largest


def _interval(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    draws = rng.integers(0, len(values), (BOOTSTRAP_REPEATS, len(values)))
    means = values[draws].mean(axis=1)
    return float(values.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))


def top_recall(truth: np.ndarray, prediction: np.ndarray, fraction: float) -> float:
    count = int(round(fraction * len(truth)))
    best = set(np.argsort(-truth, kind="stable")[:count])
    return len(best & set(np.argsort(-prediction, kind="stable")[:count])) / count


def ranking_rows(data: pd.DataFrame, population: str) -> list[dict]:
    rng = np.random.default_rng(20261222)
    truth = data["dft"].to_numpy(float)
    draws = rng.integers(0, len(truth), (2000, len(truth)))
    rows = []
    for method in ("learned_0", "uma_0", *SEARCHES):
        prediction = data[method].to_numpy(float)
        rho = [spearmanr(truth[i], prediction[i]).statistic for i in draws]
        recall = [top_recall(truth[i], prediction[i], TOP_FRACTION) for i in draws]
        error = np.abs(prediction - truth)
        rows.append({
            "population": population, "method": method, "molecules": len(truth),
            "rank_correlation": float(spearmanr(truth, prediction).statistic),
            "rank_low": float(np.percentile(rho, 2.5)), "rank_high": float(np.percentile(rho, 97.5)),
            "top_recall": top_recall(truth, prediction, TOP_FRACTION),
            "top_recall_low": float(np.percentile(recall, 2.5)),
            "top_recall_high": float(np.percentile(recall, 97.5)),
            "mean_abs_error": float(error.mean()), "median_abs_error": float(np.median(error)),
            "within_1": float(np.mean(error <= 1.0)),
        })
    return rows


def threshold_rows(data: pd.DataFrame, margins: dict[str, float], population: str) -> list[dict]:
    rng = np.random.default_rng(20261222)
    truth = data["dft"].to_numpy(float)
    rows = []

    def add(threshold: float, method: str, prediction: np.ndarray, labels: np.ndarray) -> None:
        correct = ((prediction > threshold) == (truth > threshold)).astype(float)
        value, low, high = _interval(correct, rng)
        search = ((data["search_10"].to_numpy(float) > threshold) == (truth > threshold)).astype(float)
        gain, gain_low, gain_high = _interval(correct - search, rng)
        rows.append({
            "population": population, "threshold_kcal_mol": threshold, "method": method,
            "molecules": len(truth), "above_threshold": int(np.sum(truth > threshold)),
            "correct": value, "correct_low": low, "correct_high": high,
            "misassigned": int(np.sum(correct == 0)),
            "gain_over_search": gain, "gain_low": gain_low, "gain_high": gain_high,
            "molecules_calculated": int(np.sum(labels > 0)), "mean_calculations": float(labels.mean()),
        })

    none = np.zeros(len(truth))
    for threshold in THRESHOLDS:
        for name in PRIORS:
            prior = data[f"{name}_0"].to_numpy(float)
            uncertain = np.abs(prior - threshold) <= margins[name]
            labels = np.where(uncertain, TRIAGE_LABELS, 0)
            add(threshold, f"{name}_prior", prior, none)
            add(threshold, f"{name}_triage", np.where(uncertain, data[f"{name}_2"], prior), labels)
            add(threshold, f"{name}_triage_centred", np.where(uncertain, data[f"{name}_2_centred"], prior), labels)
            add(threshold, f"{name}_two_for_all", data[f"{name}_2"].to_numpy(float), none + TRIAGE_LABELS)
        for name in SEARCHES:
            add(threshold, name, data[name].to_numpy(float),
                np.minimum(SEARCH_LABELS, data["angles"].to_numpy(float)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--development-scans", required=True, help="CSV with one row per development profile")
    parser.add_argument("--tables", required=True)
    args = parser.parse_args()
    source, tables = Path(args.predictions), Path(args.tables)

    barriers, control = {}, {}
    for name in (CALIBRATION, *EVALUATION):
        barriers[name] = predicted_barriers(pd.read_csv(source / f"e024_{name}_predictions.csv.gz"))
        stored = pd.read_csv(source / f"e024_{name}_offset_invariant_acquisition.csv.gz")
        centred = pd.read_csv(source / f"e024_{name}_registered_acquisition.csv.gz")
        control[name] = positive_control(barriers[name], stored, centred)
        if control[name] > 1e-9:
            raise SystemExit(f"Positive control failed for {name}: {control[name]:.3g} kcal/mol")
    calibration = barriers[CALIBRATION]
    margins = {
        name: float(np.percentile((calibration[f"{name}_0"] - calibration["dft"]).abs(), MARGIN_PERCENTILE))
        for name in PRIORS
    }
    evaluation = pd.concat([barriers[name] for name in EVALUATION], ignore_index=True)
    ranking = ranking_rows(evaluation, "pooled")
    decisions = threshold_rows(evaluation, margins, "pooled")
    for name in EVALUATION:
        ranking += ranking_rows(barriers[name], name)
        decisions += threshold_rows(barriers[name], margins, name)

    scans = pd.read_csv(args.development_scans)["candidate_count"].to_numpy(int)[:1000]
    if len(scans) != 1000:
        raise SystemExit(f"Expected 1,000 development profiles, found {len(scans)}")
    cost = {}
    for size in (250, 1000):
        energies = int(scans[:size].sum())
        cost[str(size)] = {
            "reference_energies": energies,
            "break_even_molecules_two_labels_versus_ten": energies / (SEARCH_LABELS - TRIAGE_LABELS),
            "break_even_molecules_no_labels_versus_ten": energies / SEARCH_LABELS,
        }
    report = {
        "experiment_id": "E025B", "positive_control_max_abs_kcal_mol": control,
        "margins_kcal_mol": margins, "margin_percentile": MARGIN_PERCENTILE,
        "calibration": CALIBRATION, "evaluation": list(EVALUATION), "development_cost": cost,
    }
    for name, table in barriers.items():
        table.insert(0, "population", name)
    pd.concat(barriers.values()).to_csv(tables / "e025_screening_barriers.csv", index=False)
    pd.DataFrame(ranking).to_csv(tables / "e025_screening_ranking.csv", index=False)
    pd.DataFrame(decisions).to_csv(tables / "e025_screening_decisions.csv", index=False)
    (tables / "e025_screening_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
