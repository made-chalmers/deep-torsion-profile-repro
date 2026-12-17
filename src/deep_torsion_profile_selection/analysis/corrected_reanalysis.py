"""Rebuild the paper's result tables from the corrected E024 run (spin multiplicity 1).

The registered pipeline passed spin 0 to UMA, which is not a valid spin
multiplicity for the OMol task. E024 regenerated every population with the
correct multiplicity. This module recomputes, from those outputs, every table
that the manuscript and Supporting Information use, with the registered
analysis functions and settings unchanged, and writes them to a separate
directory so that the registered tables remain intact. Target-blind tables
(chemistry, distances, scan characteristics, prior-free searches) do not depend
on UMA and are copied.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from deep_torsion_profile_selection.analysis.applicability_failure_atlas import (
    applicability_effects,
    collapse_acquisition,
    failure_summary,
    representative_curves,
    representative_profiles,
)
from deep_torsion_profile_selection.analysis.main import (
    confirmation_six_reveal_comparison,
    replication_effects,
    summarize_budget,
)
from deep_torsion_profile_selection.analysis.practical_operating_characteristics import (
    collapse_profiles,
    cross_budget_comparison,
    empirical_cdf,
    operating_characteristics,
    pairwise_outcomes,
    query_accounting,
)
from deep_torsion_profile_selection.analysis.raw_reanalysis_summary import stratified_effects
from deep_torsion_profile_selection.analysis.reliability_by_budget import reliability_by_budget
from deep_torsion_profile_selection.analysis.scaffold_sensitivity import _scaffold_effects, scaffold_map
from deep_torsion_profile_selection.analysis.selective_robustness import (
    collapse_profiles as collapse_selective,
    hybrid_analysis,
    interaction_analysis,
    risk_coverage_analysis,
    subgroup_analysis,
)

CONFIGS = Path("configs/experiments")
UMA_DEPENDENT = {
    "e005b_external_sparse_acquisition.csv.gz",
    "e006b_confirmation_sparse_acquisition.csv.gz",
    "e016c_selective_sparse_acquisition.csv.gz",
}


def _effects_table(effects: pd.DataFrame, population: str, stratum: str = "all") -> pd.DataFrame:
    rows = effects[
        (effects["population"] == population)
        & (effects["stratum"] == stratum)
        & (effects["variant"] == "registered")
    ]
    return rows[["comparator", "metric", "effect_type", "effect", "ci_low", "ci_high", "profile_count"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e024-main", required=True)
    parser.add_argument("--e024-holdout", default=None)
    parser.add_argument("--registered-tables", default="results/tables")
    parser.add_argument("--development-molecules", required=True, help="text file, one mapped SMILES per line")
    parser.add_argument("--output", default="results/tables_corrected")
    args = parser.parse_args()

    registered = Path(args.registered_tables)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    main_dir = Path(args.e024_main)
    for path in registered.iterdir():
        if path.is_file():
            shutil.copy2(path, output / path.name)

    # Acquisition tables and primary effects.
    for population, name in (
        ("external", "e005b_external_sparse_acquisition.csv.gz"),
        ("confirmation", "e006b_confirmation_sparse_acquisition.csv.gz"),
        ("selective", "e016c_selective_sparse_acquisition.csv.gz"),
    ):
        shutil.copy2(main_dir / f"e024_{population}_registered_acquisition.csv.gz", output / name)
    effects = pd.read_csv(main_dir / "e024_e022_effects.csv")
    _effects_table(effects, "external").to_csv(output / "e005b_external_effects.csv", index=False)
    _effects_table(effects, "confirmation").to_csv(output / "e006b_confirmation_effects.csv", index=False)
    if args.e024_holdout:
        holdout = pd.read_csv(Path(args.e024_holdout) / "e024_holdout_effects.csv")
        _effects_table(holdout, "holdout").to_csv(output / "e004c_endpoint_effects.csv", index=False)
    else:
        print("WARNING: no corrected development hold-out supplied; registered hold-out effects kept")
    replication_effects(output).to_csv(output / "replication_effects.csv", index=False)

    confirmation = pd.read_csv(output / "e006b_confirmation_sparse_acquisition.csv.gz")
    summary = summarize_budget(confirmation)
    summary.to_csv(output / "confirmation_budget_summary.csv", index=False)
    confirmation_six_reveal_comparison(summary).to_csv(output / "confirmation_six_reveal_comparison.csv", index=False)

    # E021 reliability by budget.
    e021 = yaml.safe_load((CONFIGS / "e021_reliability_by_budget.yaml").read_text())["analysis"]
    collapsed = collapse_profiles(confirmation, list(e021["metrics"]))
    reliability_by_budget(
        collapsed,
        methods=list(e021["methods"]), metrics=list(e021["metrics"]), budgets=[int(b) for b in e021["budgets"]],
        thresholds=[float(t) for t in e021["thresholds_kcal_mol"]],
        bootstrap_repeats=int(e021["bootstrap_repeats"]), seed_salt=str(e021["bootstrap_seed_salt"]),
    ).to_csv(output / "confirmation_reliability_by_budget.csv", index=False)

    # E012 operating characteristics.
    e012 = yaml.safe_load((CONFIGS / "e012_practical_operating_characteristics.yaml").read_text())["analysis"]
    metrics, methods = list(e012["metrics"]), list(e012["primary_methods"])
    collapsed = collapse_profiles(confirmation, metrics)
    repeats, salt, budget = int(e012["bootstrap_repeats"]), str(e012["bootstrap_seed_salt"]), int(e012["primary_budget"])
    operating_characteristics(
        collapsed, methods=methods, metrics=metrics, budget=budget,
        thresholds=[float(t) for t in e012["descriptive_thresholds_kcal_mol"]],
        exact_tolerance=float(e012["exact_tolerance_kcal_mol"]), bootstrap_repeats=repeats, seed_salt=salt,
    ).to_csv(output / "confirmation_operating_characteristics.csv", index=False)
    empirical_cdf(collapsed, methods=methods, metrics=metrics, budget=budget).to_csv(output / "confirmation_error_ecdf.csv", index=False)
    cross = e012["cross_budget"]
    cross_budget_comparison(
        collapsed, metrics=metrics, proposed_method=cross["proposed_method"],
        proposed_budget=int(cross["proposed_budget"]), comparator_method=cross["comparator_method"],
        comparator_budget=int(cross["comparator_budget"]), bootstrap_repeats=repeats, seed_salt=salt,
    ).to_csv(output / "confirmation_cross_budget_comparison.csv", index=False)
    # Descriptive contrast reported in the Supporting Information: two targeted labels versus six equally spaced.
    cross_budget_comparison(
        collapsed, metrics=metrics, proposed_method=cross["proposed_method"],
        proposed_budget=2, comparator_method=cross["comparator_method"],
        comparator_budget=int(cross["comparator_budget"]), bootstrap_repeats=repeats, seed_salt=salt,
    ).to_csv(output / "confirmation_cross_budget_comparison_two_labels.csv", index=False)
    pairwise_outcomes(
        collapsed, proposed_method="learned_active", comparators=["zero_shot_active", "learned_equal"],
        metrics=metrics, budget=budget, tie_tolerance=float(e012["exact_tolerance_kcal_mol"]),
        bootstrap_repeats=repeats, seed_salt=salt,
    ).to_csv(output / "confirmation_pairwise_outcomes.csv", index=False)
    predictions = pd.read_csv(main_dir / "e024_confirmation_predictions.csv.gz")
    query_accounting(predictions, budget=budget, bootstrap_repeats=repeats, seed_salt=salt).to_csv(output / "confirmation_query_accounting.csv", index=False)

    # E014 applicability, failure atlas and representative profiles (characteristics are target-blind).
    e014 = yaml.safe_load((CONFIGS / "e014_applicability_failure_atlas.yaml").read_text())
    characteristics = pd.read_csv(registered / "confirmation_profile_characteristics.csv")
    collapsed = collapse_acquisition(confirmation, e014["analysis"]["metrics"])
    applicability_effects(collapsed, characteristics, e014).to_csv(output / "confirmation_applicability_effects.csv", index=False)
    failure_summary(collapsed, characteristics, e014).to_csv(output / "confirmation_failure_summary.csv", index=False)
    representatives = representative_profiles(collapsed, characteristics, e014)
    representatives.to_csv(output / "confirmation_representative_profiles.csv", index=False)
    curves, replay = representative_curves(representatives, predictions, confirmation, e014)
    curves.to_csv(output / "confirmation_representative_curves.csv", index=False)

    # Shape examples: the median profile and the intact scan (no change in
    # covalent bonding between geometries) whose uncorrected UMA profile has the
    # lowest rank correlation with DFT.
    scan = pd.read_csv(registered / "e023_scan_characteristics.csv").set_index("profile")
    zero = confirmation[(confirmation["method"] == "zero_shot_active") & (confirmation["budget"] == 0)]
    rank = zero.groupby("profile")["profile_spearman"].mean()
    intact = rank[rank.index.isin(scan.index[scan["frames_with_bond_change"] == 0])]
    examples = pd.DataFrame(
        [
            {"role": "median_learned_profile_mae",
             "profile": representatives.set_index("role").loc["median_learned_profile_mae", "profile"]},
            {"role": "lowest_uma_rank_intact_scan", "profile": intact.idxmin()},
        ]
    )
    example_curves, _ = representative_curves(examples, predictions, confirmation, e014)
    example_curves.to_csv(output / "e024_shape_example_curves.csv", index=False)

    # E007 scaffold sensitivity.
    e007 = yaml.safe_load((CONFIGS / "e007_scaffold_sensitivity.yaml").read_text())
    development_molecules = set(Path(args.development_molecules).read_text().split())
    development_scaffolds = {value for value in scaffold_map(development_molecules).values() if value is not None}
    confirmation_map = scaffold_map(set(confirmation["molecule"].astype(str)))
    _scaffold_effects(confirmation, confirmation_map, development_scaffolds, e007).to_csv(
        output / "confirmation_scaffold_effects.csv", index=False
    )

    # E016C selective effects and joint regressions by stratum.
    selective_effects = effects[(effects["population"] == "selective") & (effects["variant"] == "registered")]
    strata = pd.read_csv(registered / "e016c_selective_profile_strata.csv")
    counts = strata["stratum"].value_counts().to_dict()
    counts["all"] = len(strata)
    rows = selective_effects.assign(profile_count=selective_effects["stratum"].map(counts))
    rows[["stratum", "profile_count", "comparator", "metric", "effect_type", "effect", "ci_low", "ci_high"]].to_csv(
        output / "e016c_selective_effects.csv", index=False
    )
    selective = pd.read_csv(output / "e016c_selective_sparse_acquisition.csv.gz")
    six = selective[selective["budget"] == 6].groupby(["method", "profile"])[["profile_mae", "barrier_abs_error"]].mean()
    failure_rows = []
    membership = {"all": set(strata["profile"]), **{s: set(g["profile"]) for s, g in strata.groupby("stratum")}}
    for stratum, members in membership.items():
        for comparator in ("zero_shot_active", "learned_equal"):
            proposed = six.loc["learned_active"].loc[sorted(members)]
            control = six.loc[comparator].loc[sorted(members)]
            worse = (proposed["profile_mae"] > control["profile_mae"]) & (
                proposed["barrier_abs_error"] > control["barrier_abs_error"]
            )
            failure_rows.append({
                "stratum": stratum, "comparator": comparator, "profile_count": len(members),
                "double_regression_count": int(worse.sum()), "double_regression_rate": float(worse.mean()),
            })
    pd.DataFrame(failure_rows).to_csv(output / "e016c_selective_failures.csv", index=False)

    # E018 robustness and fallback (assignments and characteristics are target-blind).
    e018 = yaml.safe_load((CONFIGS / "e018_selective_robustness_and_fallback.yaml").read_text())["analysis"]
    selective_characteristics = pd.read_csv(registered / "e018_selective_profile_characteristics.csv")
    collapsed = collapse_selective(selective, list(e018["metrics"]))
    interaction_analysis(collapsed, selective_characteristics, e018).to_csv(output / "e018_selective_interactions.csv", index=False)
    risk_coverage_analysis(collapsed, selective_characteristics, e018).to_csv(output / "e018_selective_risk_coverage.csv", index=False)
    subgroup_analysis(collapsed, selective_characteristics, e018).to_csv(output / "e018_selective_subgroup_effects.csv", index=False)
    hybrid_analysis(collapsed, selective_characteristics, e018).to_csv(output / "e018_selective_hybrid_policy.csv", index=False)

    # E023 scan discontinuities with the corrected errors.
    scan = pd.read_csv(registered / "e023_scan_characteristics.csv").set_index("profile")
    switch = (scan["adjacent_pairs_heavy_symmetric_jump_over_60"] > 0).rename("discontinuity")
    stratified_effects(confirmation, switch, "symmetric_heavy_torsion_switch_over_60deg").to_csv(
        output / "e023_scan_discontinuity_effects.csv", index=False
    )

    # New E024 tables.
    for name in ("e024_e022_effects.csv", "e024_committee_acquisition.csv.gz", "e024_shape_flags.csv",
                 "e024_posterior_check_summary.csv", "e024_report.json"):
        shutil.copy2(main_dir / name, output / name)
    (output / "CORRECTED_README.txt").write_text(
        "Tables rebuilt from E024 with spin multiplicity 1 (corrected). Registered tables "
        "(spin 0) remain in results/tables.\n"
        "Tables that this run does not regenerate are copied unchanged from results/tables. Besides the "
        "target-blind tables (chemistry, distances, scan characteristics, searches without a prior), these "
        "are the development-stage tables e001-e004b, which used spin 0, and the learned-active reference "
        "values in e023_summary_report.json, which are the spin-0 results. The corrected development "
        "hold-out effects are in e004c_endpoint_effects.csv.\n"
        f"Representative-curve metric replay difference: {replay}\n"
    )
    print(json.dumps({"output": str(output), "representative_replay_difference": replay}))


if __name__ == "__main__":
    main()
