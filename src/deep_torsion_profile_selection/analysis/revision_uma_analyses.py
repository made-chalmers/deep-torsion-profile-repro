"""E024B: revision analyses on regenerated UMA predictions.

From the E024A caches, the residual ensemble is refitted exactly as registered
(same development profiles, seeds and hyperparameters), and the stored E005B,
E006B and E016C results are replayed as a positive control. The module then
runs the analyses requested in review:

* E022, the offset-invariant re-evaluation, on all three test populations;
* a learning curve over the number of development profiles;
* query-by-committee acquisition that selects by the spread of the ensemble;
* prediction-time indicators of a wrong foundation-model shape; and
* a posterior check that adds a calculation where the reconstruction places an
  extremum beyond the computed energies.

All analyses are post-confirmatory and descriptive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from deep_torsion_profile_selection.analysis.offset_invariant_reevaluation import (
    _population_effects,
    _strata,
)
from deep_torsion_profile_selection.fresh_profile_pilot import (
    _model_features,
    candidate_predictions,
    fit_frozen_ensemble,
)
from deep_torsion_profile_selection.representation_readiness import center_by_profile
from deep_torsion_profile_selection.sparse_acquisition import (
    _profiles,
    equal_spacing_order,
    evaluate,
    gp_posterior,
    reconstruction_metrics,
)

METRICS = ["profile_mae", "profile_spearman", "minimum_regret", "barrier_abs_error"]
POPULATIONS = {
    "external": ("external_shard_assessment", "e005b_external_sparse_acquisition.csv.gz", None),
    "confirmation": ("confirmation", "e006b_confirmation_sparse_acquisition.csv.gz", None),
    "selective": (
        "selective_external_validation",
        "e016c_selective_sparse_acquisition.csv.gz",
        "e016c_selective_profile_strata.csv",
    ),
}


def _cache_path(directory: Path, uuid: str) -> Path:
    return directory / f"{hashlib.sha256(uuid.encode()).hexdigest()}.npz"


def load_population(directory: Path, uuids: list[str]) -> dict[str, np.ndarray]:
    """Concatenate cached profiles exactly as ``extract_dataset`` did."""
    profiles = []
    for uuid in uuids:
        with np.load(_cache_path(directory, uuid), allow_pickle=False) as data:
            profiles.append({key: np.asarray(data[key]) for key in data.files})
    sizes = [len(profile["target"]) for profile in profiles]

    def repeated(key: str) -> np.ndarray:
        return np.concatenate(
            [np.repeat(str(profile[key]), size) for profile, size in zip(profiles, sizes)]
        )

    return {
        "profile": repeated("uuid"),
        "molecule": repeated("molecule"),
        "target": np.concatenate([p["target"] - p["target"].mean() for p in profiles]),
        "uma_energy": np.concatenate([p["uma_energy"] for p in profiles]),
        "angle": np.concatenate([p["angle"] for p in profiles]),
        "global_uma": np.concatenate([p["global_uma"] for p in profiles]),
        "local_uma": np.concatenate([p["local_uma"] for p in profiles]),
        "descriptor": np.concatenate([p["descriptor"] for p in profiles]),
    }


def subset(data: dict[str, np.ndarray], uuids: list[str]) -> dict[str, np.ndarray]:
    mask = np.isin(data["profile"].astype(str), uuids)
    return {key: value[mask] for key, value in data.items()}


def member_spread(fresh: dict[str, np.ndarray], models: list[Any]) -> np.ndarray:
    features = _model_features(fresh)
    members = np.stack([model.predict(features) for model in models])
    return members.std(axis=0)


def _evaluate_job(job: tuple[pd.DataFrame, dict[str, Any], str, dict[str, float]]) -> pd.DataFrame:
    profiles, config, role, lengthscales = job
    return evaluate(profiles, config, role, lengthscales)


def replay_difference(replayed: pd.DataFrame, stored: pd.DataFrame) -> dict[str, float]:
    keys = ["profile", "method", "trajectory", "budget"]
    merged = replayed.merge(stored, on=keys, suffixes=("_new", "_stored"))
    result = {"rows_compared": int(len(merged)), "rows_stored": int(len(stored))}
    for metric in METRICS:
        difference = np.abs(merged[f"{metric}_new"] - merged[f"{metric}_stored"])
        result[f"{metric}_max_abs"] = float(np.nanmax(difference))
        result[f"{metric}_median_abs"] = float(np.nanmedian(difference))
    result["selected_index_agreement"] = float(
        np.mean(merged["selected_indices_new"].fillna("").astype(str)
                == merged["selected_indices_stored"].fillna("").astype(str))
    )
    six = merged[merged["budget"] == 6]
    for method in ("learned_active", "zero_shot_active", "learned_equal"):
        rows = six[six["method"] == method]
        result[f"{method}_six_label_mae_new_vs_stored"] = [
            float(rows["profile_mae_new"].mean()), float(rows["profile_mae_stored"].mean())
        ]
        result[f"{method}_six_label_barrier_new_vs_stored"] = [
            float(rows["barrier_abs_error_new"].mean()),
            float(rows["barrier_abs_error_stored"].mean()),
        ]
    return result


def representative_check(predictions: pd.DataFrame, curves: pd.DataFrame, config: dict) -> dict:
    """Compare regenerated priors with the stored representative curves."""
    result = {}
    for method, prior in (("learned_active", config["proposed_prior"]),
                          ("zero_shot_active", config["zero_shot_prior"])):
        differences = []
        for profile, stored in curves[curves["method"] == method].groupby("profile"):
            new = predictions[(predictions["profile"] == profile) & (predictions["method"] == prior)]
            new = new.sort_values("angle_rad")["prediction_centered_kcal_mol"].to_numpy(float)
            old = stored.sort_values("angle_rad")["prior_relative_kcal_mol"].to_numpy(float)
            differences.append(float(np.max(np.abs((new - new.min()) - (old - old.min())))))
        result[method] = differences
    return result


def simulate_custom(
    angles: np.ndarray,
    target: np.ndarray,
    prior: np.ndarray,
    spread: np.ndarray,
    budget: int,
    policy: str,
    lengthscale: float,
    noise: float,
    marginalize: bool,
) -> list[dict[str, Any]]:
    """Sparse reconstruction with committee-based or committee-weighted selection."""
    observed: list[int] = []
    records = []
    for step in range(budget + 1):
        mean, sigma = gp_posterior(angles, prior, target, observed, lengthscale, noise, marginalize)
        records.append({"budget": step, **reconstruction_metrics(target, mean)})
        if step == budget:
            break
        available = np.ones(len(angles), dtype=bool)
        available[np.asarray(observed, dtype=int)] = False
        if policy == "committee":
            score = spread.copy()
        else:
            temperature = max(0.5, float(np.ptp(mean)) / 4.0)
            weight = np.exp(-(mean - mean.min()) / temperature) + np.exp((mean - mean.max()) / temperature)
            score = spread * weight
        score[~available] = -np.inf
        observed.append(int(np.argmax(score)))
    return records


def posterior_check(
    angles: np.ndarray,
    target: np.ndarray,
    prior: np.ndarray,
    observed: list[int],
    lengthscale: float,
    noise: float,
    marginalize: bool,
    margin: float,
    maximum_extra: int,
) -> tuple[dict[str, float], int]:
    """Add calculations where the posterior places an extremum beyond the data."""
    observed = list(observed)
    extra = 0
    while True:
        mean, _ = gp_posterior(angles, prior, target, observed, lengthscale, noise, marginalize)
        revealed = target[np.asarray(observed, dtype=int)]
        unrevealed = np.setdiff1d(np.arange(len(angles)), observed)
        candidates = []
        low = unrevealed[np.argmin(mean[unrevealed])]
        if mean[low] < revealed.min() - margin:
            candidates.append((revealed.min() - mean[low], int(low)))
        high = unrevealed[np.argmax(mean[unrevealed])]
        if mean[high] > revealed.max() + margin:
            candidates.append((mean[high] - revealed.max(), int(high)))
        if not candidates or extra >= maximum_extra:
            return reconstruction_metrics(target, mean), extra
        observed.append(max(candidates)[1])
        extra += 1


def _auroc(score: np.ndarray, positive: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    positives = positive.sum()
    negatives = len(score) - positives
    return float((ranks[positive].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _bootstrap_auroc(score: np.ndarray, positive: np.ndarray, repeats: int = 2000) -> list[float]:
    rng = np.random.default_rng(20261205)
    values = []
    for _ in range(repeats):
        index = rng.integers(0, len(score), len(score))
        if 0 < positive[index].sum() < len(index):
            values.append(_auroc(score[index], positive[index]))
    return [_auroc(score, positive), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def learning_curve(
    development: dict[str, np.ndarray],
    development_all: list[str],
    plan: dict[str, Any],
    config: dict[str, Any],
    lengthscales: dict[str, float],
    sizes: list[int],
    output: Path,
) -> None:
    """Prior and six-label errors versus the number of development profiles."""
    curve_rows = []
    curve_methods = {**config, "methods": ["learned_active", "learned_equal"], "budgets": [0, 6]}
    populations = {
        name: load_population(Path(plan[name]["cache"]), plan[name]["uuids"])
        for name in ("external", "confirmation")
    }
    for size in sizes:
        size_models = fit_frozen_ensemble(subset(development, development_all[:size]), config)
        for name, data in populations.items():
            role = POPULATIONS[name][0]
            table = candidate_predictions(data, size_models, {**config, "fresh_role": role})
            evaluated = evaluate(_profiles(table, {**config, "fresh_role": role}), curve_methods, role, lengthscales)
            means = evaluated.groupby(["method", "budget", "profile"], as_index=False)[METRICS].mean()
            for (method, budget), group in means.groupby(["method", "budget"]):
                curve_rows.append({
                    "population": name, "development_profiles": size, "method": method, "budget": int(budget),
                    "profile_mae": group["profile_mae"].mean(),
                    "barrier_abs_error": group["barrier_abs_error"].mean(),
                    "profile_within_1": float(np.mean(group["profile_mae"] <= 1.0)),
                    "barrier_within_0p5": float(np.mean(group["barrier_abs_error"] <= 0.5)),
                    "rank_correlation_below_0p8": float(np.mean(group["profile_spearman"] < 0.8)),
                })
    pd.DataFrame(curve_rows).to_csv(output / "e024_learning_curve.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--config", required=True, help="registered E006B configuration")
    parser.add_argument("--tables", required=True, help="versioned result tables")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--curve-sizes", default="250,500,1000,2000,4000")
    parser.add_argument("--parts", default="main,curve", help="main, curve or both")
    args = parser.parse_args()
    parts = set(args.parts.split(","))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tables = Path(args.tables)
    config = yaml.safe_load(Path(args.config).read_text())
    lengthscales = {k: float(v) for k, v in config["frozen_lengthscales_rad"].items()}
    plan = {entry["name"]: entry for entry in json.loads(Path(args.plan).read_text())}
    report: dict[str, Any] = {"experiment_id": "E024B"}

    development_all = plan["development"]["uuids"]
    development = load_population(Path(plan["development"]["cache"]), development_all)
    stored_block = set(pd.read_csv(tables / "e004b_fresh_sparse_acquisition.csv.gz", usecols=["profile"])["profile"])
    report["development_block_two_matches_e004b"] = set(development_all[500:1000]) == stored_block
    if "holdout" in parts:
        # Development hold-out: fit on the first 500 development profiles and
        # evaluate the frozen method on the next 500, as in E004B.
        holdout_models = fit_frozen_ensemble(subset(development, development_all[:500]), config)
        holdout_config = {**config, "fresh_role": "fresh_holdout"}
        holdout = subset(development, development_all[500:1000])
        table = candidate_predictions(holdout, holdout_models, holdout_config)
        evaluated = evaluate(_profiles(table, holdout_config), holdout_config, "fresh_holdout", lengthscales)
        evaluated.to_csv(output / "e024_holdout_registered_acquisition.csv.gz", index=False, compression="gzip")
        records, _ = _population_effects(evaluated, config, {"all": set()}, "holdout", "registered")
        pd.DataFrame(records).to_csv(output / "e024_holdout_effects.csv", index=False)
    if "curve" in parts:
        sizes = [int(value) for value in args.curve_sizes.split(",")]
        learning_curve(development, development_all, plan, config, lengthscales, sizes, output)
    if "main" not in parts:
        (output / "e024_report_parts.json").write_text(json.dumps(report, indent=2))
        return

    models = fit_frozen_ensemble(subset(development, development_all[:1000]), config)
    populations, predictions, spreads = {}, {}, {}
    for name, (role, _, _) in POPULATIONS.items():
        data = load_population(Path(plan[name]["cache"]), plan[name]["uuids"])
        population_config = {**config, "fresh_role": role}
        table = candidate_predictions(data, models, population_config)
        table.to_csv(output / f"e024_{name}_predictions.csv.gz", index=False, compression="gzip")
        predictions[name] = table
        populations[name] = _profiles(table, population_config)
        spreads[name] = pd.DataFrame(
            {"profile": data["profile"], "angle_rad": data["angle"], "spread": member_spread(data, models)}
        )

    curves = pd.read_csv(tables / "confirmation_representative_curves.csv")
    report["representative_prior_max_abs_difference"] = representative_check(predictions["confirmation"], curves, config)

    # Registered replay and E022 on every test population, in parallel.
    jobs, keys = [], []
    for name, (role, _, _) in POPULATIONS.items():
        for variant, marginalize in (("registered", False), ("offset_invariant", True)):
            jobs.append((populations[name], {**config, "gp_marginalize_offset": marginalize}, role, lengthscales))
            keys.append((name, variant))
    with get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        results = dict(zip(keys, pool.map(_evaluate_job, jobs)))
    effects = []
    for name, (role, stored_name, strata_name) in POPULATIONS.items():
        stored = pd.read_csv(tables / stored_name)
        report[f"{name}_replay"] = replay_difference(results[(name, "registered")], stored)
        strata = _strata(str(tables / strata_name) if strata_name else None)
        for variant in ("registered", "offset_invariant"):
            table = results[(name, variant)]
            table.to_csv(output / f"e024_{name}_{variant}_acquisition.csv.gz", index=False, compression="gzip")
            records, gates = _population_effects(table, config, strata, name, variant)
            effects.extend(records)
            report[f"{name}_{variant}_all_gates_pass"] = {
                stratum: bool(all(checks.values())) for stratum, checks in gates.items()
            }
            means = table.groupby(["method", "budget", "profile"], as_index=False)[METRICS].mean()
            means.groupby(["method", "budget"], as_index=False)[METRICS].mean().to_csv(
                output / f"e024_{name}_{variant}_budget_means.csv", index=False
            )
    pd.DataFrame(effects).to_csv(output / "e024_e022_effects.csv", index=False)

    # Committee-based selection, shape indicators and the posterior check on the confirmation set.
    profiles = populations["confirmation"]
    spread = spreads["confirmation"]
    committee_rows, flag_rows, check_rows = [], [], []
    registered = results[("confirmation", "registered")]
    selected = registered[(registered["method"] == "learned_active")].set_index(["profile", "budget"])["selected_indices"]
    for profile_id, group in profiles.groupby("profile", sort=True):
        group = group.sort_values("angle_rad")
        angles = group["angle_rad"].to_numpy(float)
        target = group["target_centered_kcal_mol"].to_numpy(float)
        learned = group[config["proposed_prior"]].to_numpy(float)
        zero = group[config["zero_shot_prior"]].to_numpy(float)
        member = spread[spread["profile"] == profile_id].sort_values("angle_rad")["spread"].to_numpy(float)
        for marginalize, variant in ((False, "registered"), (True, "offset_invariant")):
            for policy in ("committee", "committee_targeted"):
                for row in simulate_custom(angles, target, learned, member, 6, policy, 0.70, 0.0025, marginalize):
                    committee_rows.append({"profile": profile_id, "variant": variant, "method": policy, **row})
        six = [int(v) for v in str(selected.loc[(profile_id, 6)]).split(";")]
        two = six[:2]
        residual_two = target[two] - learned[two]
        residual_six = target[six] - learned[six]
        flag_rows.append({
            "profile": profile_id,
            "uma_rank_correlation": float(spearmanr(target, zero).statistic),
            "prior_disagreement": float(1.0 - spearmanr(learned, zero).statistic),
            "mean_ensemble_spread": float(member.mean()),
            "residual_range_after_two": float(np.ptp(residual_two)),
            "residual_range_after_six": float(np.ptp(residual_six)),
        })
        for marginalize, variant in ((False, "registered"), (True, "offset_invariant")):
            base, _ = posterior_check(angles, target, learned, six, 0.70, 0.0025, marginalize, np.inf, 0)
            for margin in (0.25, 0.5, 1.0):
                checked, extra = posterior_check(angles, target, learned, six, 0.70, 0.0025, marginalize, margin, 3)
                check_rows.append({
                    "profile": profile_id, "variant": variant, "margin": margin, "extra_labels": extra,
                    "base_profile_mae": base["profile_mae"], "base_barrier": base["barrier_abs_error"],
                    "checked_profile_mae": checked["profile_mae"], "checked_barrier": checked["barrier_abs_error"],
                })
    pd.DataFrame(committee_rows).to_csv(output / "e024_committee_acquisition.csv.gz", index=False, compression="gzip")
    flags = pd.DataFrame(flag_rows)
    six_errors = registered[(registered["method"] == "learned_active") & (registered["budget"] == 6)].set_index("profile")
    flags["learned_active_mae6"] = flags["profile"].map(six_errors["profile_mae"])
    flags.to_csv(output / "e024_shape_flags.csv", index=False)
    checks = pd.DataFrame(check_rows)
    checks.to_csv(output / "e024_posterior_check.csv", index=False)

    wrong = flags["uma_rank_correlation"].to_numpy() < 0.8
    failed = flags["learned_active_mae6"].to_numpy() > 1.0
    report["shape_flag_auroc"] = {
        indicator: {
            "wrong_shape": _bootstrap_auroc(flags[indicator].to_numpy(float), wrong),
            "mae6_above_1": _bootstrap_auroc(flags[indicator].to_numpy(float), failed),
        }
        for indicator in ("prior_disagreement", "mean_ensemble_spread", "residual_range_after_two", "residual_range_after_six")
    }
    summary = []
    for (variant, margin), group in checks.groupby(["variant", "margin"]):
        summary.append({
            "variant": variant, "margin": margin,
            "triggered_fraction": float(np.mean(group["extra_labels"] > 0)),
            "mean_extra_labels": float(group["extra_labels"].mean()),
            "base_mae": float(group["base_profile_mae"].mean()), "checked_mae": float(group["checked_profile_mae"].mean()),
            "base_barrier": float(group["base_barrier"].mean()), "checked_barrier": float(group["checked_barrier"].mean()),
            "base_within_1": float(np.mean(group["base_profile_mae"] <= 1)), "checked_within_1": float(np.mean(group["checked_profile_mae"] <= 1)),
            "base_max_mae": float(group["base_profile_mae"].max()), "checked_max_mae": float(group["checked_profile_mae"].max()),
            "base_p95_mae": float(group["base_profile_mae"].quantile(0.95)), "checked_p95_mae": float(group["checked_profile_mae"].quantile(0.95)),
        })
    pd.DataFrame(summary).to_csv(output / "e024_posterior_check_summary.csv", index=False)
    report["posterior_check"] = summary
    (output / "e024_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
