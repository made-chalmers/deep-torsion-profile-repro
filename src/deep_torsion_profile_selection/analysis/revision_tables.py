"""Write the Supporting Information tables added in the AID revision.

Every value is computed from versioned result tables: the stored E005B and
E006B acquisition outputs for shape agreement, and the E023 summaries for the
searches without a prior and the scan discontinuities. All analyses are
descriptive and post-confirmatory.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

# The corrected (E024, spin multiplicity 1) tables are selected with TORSION_TABLES.
TABLES = Path(os.environ.get("TORSION_TABLES", "results/tables"))
# The registered (submitted, spin 0) tables, which hold the original intervals of the fourth set.
REGISTERED = Path("results/tables")
OUTPUT = Path("paper/tables")
STRATA = ["<0.9", "0.9-0.95", "0.95-0.98", "0.98-0.99", ">=0.99"]
STRATUM_EDGES = [-1.01, 0.9, 0.95, 0.98, 0.99, 1.01]
STRATUM_TEX = {
    "<0.9": "$<0.9$",
    "0.9-0.95": "0.9--0.95",
    "0.95-0.98": "0.95--0.98",
    "0.98-0.99": "0.98--0.99",
    ">=0.99": "$\\geq0.99$",
}


def _profiles(name: str) -> pd.DataFrame:
    table = pd.read_csv(TABLES / name)
    table = table[table["method"].isin(["zero_shot_active", "learned_active", "learned_equal"])]
    return table.groupby(["method", "budget", "profile"], as_index=False)[
        ["profile_mae", "profile_spearman", "minimum_regret", "barrier_abs_error"]
    ].mean().pivot_table(index="profile", columns=["method", "budget"])


def shape_table() -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Shape agreement between the foundation model and the DFT reference before any label. "
        r"Rank correlation is the Spearman correlation over scan angles; minimum regret is the DFT energy, "
        r"relative to the true minimum, at the angle predicted to be lowest. Values are percentages of profiles. "
        r"Descriptive analysis after the confirmation; no inferential tests are reported.}",
        r"\label{tab:si_shape_fractions}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Confirmation ($n=1{,}000$)} & \multicolumn{2}{c}{External ($n=1{,}000$)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Criterion & UMA & Learned prior & UMA & Learned prior \\",
        r"\midrule",
    ]
    wide = {
        population: _profiles(name)
        for population, name in (
            ("confirmation", "e006b_confirmation_sparse_acquisition.csv.gz"),
            ("external", "e005b_external_sparse_acquisition.csv.gz"),
        )
    }
    criteria = [
        ("Rank correlation $<0.99$", "profile_spearman", lambda x: x < 0.99),
        ("Rank correlation $<0.95$", "profile_spearman", lambda x: x < 0.95),
        ("Rank correlation $<0.9$", "profile_spearman", lambda x: x < 0.9),
        ("Rank correlation $<0.8$", "profile_spearman", lambda x: x < 0.8),
        ("Rank correlation $<0.5$", "profile_spearman", lambda x: x < 0.5),
        ("Minimum regret $>0.5$~kcal~mol$^{-1}$", "minimum_regret", lambda x: x > 0.5 + 1e-9),
        ("Minimum regret $>1$~kcal~mol$^{-1}$", "minimum_regret", lambda x: x > 1.0 + 1e-9),
        ("Minimum regret $>2$~kcal~mol$^{-1}$", "minimum_regret", lambda x: x > 2.0 + 1e-9),
    ]
    for label, metric, rule in criteria:
        cells = []
        for population in ("confirmation", "external"):
            for method in ("zero_shot_active", "learned_active"):
                cells.append(f"{100 * np.mean(rule(wide[population][(metric, method, 0)])):.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    confirmation = wide["confirmation"]
    rho = confirmation[("profile_spearman", "zero_shot_active", 0)]
    stratum = pd.cut(rho, STRATUM_EDGES, labels=STRATA, right=False)
    joint = (
        (confirmation[("profile_mae", "learned_active", 6)] > confirmation[("profile_mae", "zero_shot_active", 6)])
        & (confirmation[("barrier_abs_error", "learned_active", 6)]
           > confirmation[("barrier_abs_error", "zero_shot_active", 6)])
    )
    lines += [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Six-label errors on the confirmation set grouped by the UMA rank correlation. "
        r"Errors are means in kcal~mol$^{-1}$; ``within'' columns are percentages of profiles; "
        r"joint regressions are profiles worse than zero-shot active acquisition on both endpoints. "
        r"Descriptive analysis after the confirmation; no inferential tests are reported.}",
        r"\label{tab:si_shape_strata}",
        r"\small",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Proposed method} & \multicolumn{2}{c}{Zero-shot active} & \multicolumn{2}{c}{Learned equal} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Rank correlation & $n$ & MAE & $\leq1$ & Barrier & $\leq0.5$ & MAE & Barrier & MAE & Barrier \\",
        r"\midrule",
    ]
    for level in STRATA:
        mask = stratum == level
        mae = confirmation.loc[mask, ("profile_mae", "learned_active", 6)]
        barrier = confirmation.loc[mask, ("barrier_abs_error", "learned_active", 6)]
        lines.append(
            f"{STRATUM_TEX[level]} & {int(mask.sum())} & {mae.mean():.3f} & {100 * np.mean(mae <= 1):.1f} & "
            f"{barrier.mean():.3f} & {100 * np.mean(barrier <= 0.5):.1f} & "
            f"{confirmation.loc[mask, ('profile_mae', 'zero_shot_active', 6)].mean():.3f} & "
            f"{confirmation.loc[mask, ('barrier_abs_error', 'zero_shot_active', 6)].mean():.3f} & "
            f"{confirmation.loc[mask, ('profile_mae', 'learned_equal', 6)].mean():.3f} & "
            f"{confirmation.loc[mask, ('barrier_abs_error', 'learned_equal', 6)].mean():.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    excess = (confirmation[("profile_mae", "learned_active", 6)] - 1.0).clip(lower=0.0)
    share = excess[rho < 0.9].sum() / excess.sum()
    lines += [
        r"\par\smallskip\footnotesize Joint regressions by group: "
        + ", ".join(
            f"{STRATUM_TEX[level]} {int(joint[stratum == level].sum())}/{int((stratum == level).sum())}"
            for level in STRATA
        )
        + f". Profiles with rank correlation below 0.9 account for {100 * share:.1f}\\% of the summed "
        r"profile-MAE excess above 1~kcal~mol$^{-1}$; almost all of this excess comes from one profile whose "
        r"reference scan changes its covalent bonding between constrained geometries "
        r"(Section~\ref{sec:si_discontinuities}).",
        r"\end{table}",
        "",
    ]
    (OUTPUT / "si_shape_agreement.tex").write_text("\n".join(lines), encoding="utf-8")


def prior_free_table() -> None:
    summary = pd.read_csv(TABLES / "e023_prior_free_budget_summary.csv")
    reference = pd.read_csv(TABLES / "confirmation_budget_summary.csv")
    reliability = pd.read_csv(TABLES / "confirmation_reliability_by_budget.csv")
    names = {
        "bracketing_search_coarse3": "Bracketing search, $m=3$",
        "bracketing_search_coarse4": "Bracketing search, $m=4$",
        "bracketing_search_coarse6": "Bracketing search, $m=6$",
        "path_gp_active": "GP without prior, targeted",
        "path_gp_variance": "GP without prior, uncertainty",
        "equal_spacing_interpolation": "Interpolation",
    }
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Searches without a prior on the confirmation set at 4--12 labels, compared with the "
        r"proposed method at its evaluated budgets. Mean barrier error and profile MAE in kcal~mol$^{-1}$ with "
        r"95\% profile-bootstrap intervals (5,000 resamples); ``$\leq0.5$'' is the percentage of barriers within "
        r"0.5~kcal~mol$^{-1}$. $m$ is the number of equally spaced energies before bracketing. At twelve labels, "
        r"only the 995 profiles with more than twelve angles are included. Descriptive analysis after the "
        r"confirmation.}",
        r"\label{tab:si_prior_free}",
        r"\footnotesize",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Method & Labels & Barrier error & $\leq0.5$ (\%) & Profile MAE \\",
        r"\midrule",
    ]
    budget_rows = reference[reference["method"] == "learned_active"].set_index(["budget", "metric"])
    rate = reliability[
        (reliability["method"] == "learned_active")
        & (reliability["metric"] == "barrier_abs_error")
        & np.isclose(reliability["threshold_kcal_mol"], 0.5)
    ].set_index("budget")
    for budget in (1, 2, 4, 6):
        barrier = budget_rows.loc[(budget, "barrier_abs_error")]
        mae = budget_rows.loc[(budget, "profile_mae")]
        lines.append(
            f"Proposed method & {budget} & {barrier['mean']:.3f} [{barrier['ci_low']:.3f}, {barrier['ci_high']:.3f}] & "
            f"{100 * rate.loc[budget, 'rate']:.1f} & {mae['mean']:.3f} [{mae['ci_low']:.3f}, {mae['ci_high']:.3f}] \\\\"
        )
    lines.append(r"\midrule")
    for method, label in names.items():
        rows = summary[(summary["method"] == method) & summary["budget"].isin([4, 6, 8, 10, 12])]
        for index, (_, row) in enumerate(rows.sort_values("budget").iterrows()):
            lines.append(
                f"{label if index == 0 else ''} & {int(row['budget'])} & "
                f"{row['barrier_mean']:.3f} [{row['barrier_mean_low']:.3f}, {row['barrier_mean_high']:.3f}] & "
                f"{100 * row['barrier_within_0p5']:.1f} & "
                f"{row['profile_mae_mean']:.3f} [{row['profile_mae_mean_low']:.3f}, {row['profile_mae_mean_high']:.3f}] \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUTPUT / "si_prior_free_search.tex").write_text("\n".join(lines), encoding="utf-8")


def discontinuity_table() -> None:
    effects = pd.read_csv(TABLES / "e023_scan_discontinuity_effects.csv")
    labels = {
        "False": "No switch",
        "True": "Switch",
    }
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Six-label errors on confirmation profiles with and without a conformational switch, "
        r"i.e., a change of more than 60$^\circ$ in another heavy-atom torsion between adjacent scan angles, "
        r"counted up to permutation of topologically equivalent atoms. Errors are means in kcal~mol$^{-1}$; "
        r"reductions are paired relative reductions with 95\% profile-bootstrap intervals (5,000 resamples). "
        r"Descriptive analysis after the confirmation.}",
        r"\label{tab:si_discontinuities}",
        r"\footnotesize",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Profiles & Endpoint & $n$ & Proposed & Zero-shot & Reduction vs zero-shot (\%) & Reduction vs equal (\%) \\",
        r"\midrule",
    ]
    endpoint = {"profile_mae": "Profile MAE", "barrier_abs_error": "Barrier error"}
    for _, row in effects.iterrows():
        flag = row["stratum"].split("=")[-1]
        lines.append(
            f"{labels[flag]} & {endpoint[row['metric']]} & {int(row['profile_count'])} & "
            f"{row['learned_active_mean']:.3f} & {row['zero_shot_active_mean']:.3f} & "
            f"{100 * row['reduction_vs_zero_shot_active']:.1f} [{100 * row['reduction_vs_zero_shot_active_low']:.1f}, "
            f"{100 * row['reduction_vs_zero_shot_active_high']:.1f}] & "
            f"{100 * row['reduction_vs_learned_equal']:.1f} [{100 * row['reduction_vs_learned_equal_low']:.1f}, "
            f"{100 * row['reduction_vs_learned_equal_high']:.1f}] \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUTPUT / "si_scan_discontinuities.tex").write_text("\n".join(lines), encoding="utf-8")


METHOD_TEX = {
    "learned_active": "Learned prior, targeted (proposed)",
    "zero_shot_active": "Zero-shot UMA, targeted",
    "learned_equal": "Learned prior, equal spacing",
    "learned_variance": "Learned prior, uncertainty sampling",
    "equal_spacing_interpolation": "Interpolation, equal spacing",
    "path_gp_active": "GP without prior, targeted",
    "path_gp_variance": "GP without prior, uncertainty sampling",
    "random_path_gp": "GP without prior, random",
}
RUN_TEX = {
    "registered_uma_s_1p2_spin0": "UMA-S-1.2, spin 0 (original)",
    "regenerated_uma_s_1p2p1_spin0": "UMA-S-1.2.1, spin 0",
    "regenerated_uma_s_1p2p1_spin1": "UMA-S-1.2.1, spin 1 (corrected)",
}
COMPARATOR_TEX = {"zero_shot_active": "Zero-shot UMA", "learned_equal": "Equal spacing"}
ENDPOINT_TEX = {"profile_mae": "Profile MAE", "barrier_abs_error": "Barrier error"}


def _write(name: str, lines: list[str]) -> None:
    (OUTPUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def confirmation_table() -> None:
    summary = pd.read_csv(TABLES / "confirmation_budget_summary.csv")
    six = summary[summary["budget"] == 6].pivot_table(index="method", columns="metric", values=["mean", "ci_low", "ci_high"])
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Complete confirmation comparison with six DFT labels ($n=1{,}000$ molecule-disjoint profiles). "
        r"Entries are means in kcal~mol$^{-1}$ with 95\% profile-bootstrap intervals (5,000 resamples). "
        r"No null-hypothesis tests or $p$ values are reported.}",
        r"\label{tab:si_confirmation_comparison}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Method & Profile MAE & Barrier error \\",
        r"\midrule",
    ]
    for method, label in METHOD_TEX.items():
        cells = []
        for metric in ("profile_mae", "barrier_abs_error"):
            cells.append(
                f"{six.loc[method, ('mean', metric)]:.3f} ({six.loc[method, ('ci_low', metric)]:.3f}--"
                f"{six.loc[method, ('ci_high', metric)]:.3f})"
            )
        if method == "learned_active":
            lines.append(rf"\textbf{{{label}}} & \textbf{{{cells[0]}}} & \textbf{{{cells[1]}}} \\")
        else:
            lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_confirmation_six_reveal.tex", lines)


def attribution_table() -> None:
    means = pd.read_csv(TABLES / "e024_attribution_means.csv")
    means = means[means["stratum"] == "all"]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Effect of the checkpoint version and of the spin input on the same profiles. Mean profile MAE and "
        r"barrier error (kcal~mol$^{-1}$) of the prior before any label and after six labels, for the original "
        r"predictions (UMA-S-1.2 with spin input 0), predictions regenerated with UMA-S-1.2.1 and the same "
        r"spin input, and predictions regenerated with UMA-S-1.2.1 and the correct multiplicity of 1. Method, "
        r"populations, budgets and evaluation code are identical for all three sets of predictions.}",
        r"\label{tab:si_spin_attribution}",
        r"\footnotesize",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{UMA-S-1.2, spin 0} & \multicolumn{2}{c}{UMA-S-1.2.1, spin 0} "
        r"& \multicolumn{2}{c}{UMA-S-1.2.1, spin 1} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Population & Quantity & MAE & Barrier & MAE & Barrier & MAE & Barrier \\",
        r"\midrule",
    ]
    quantities = [
        ("zero_shot_active", 0, "UMA, no label"),
        ("learned_active", 0, "Learned prior, no label"),
        ("zero_shot_active", 6, "Zero-shot UMA, 6 targeted"),
        ("learned_equal", 6, "Learned prior, 6 equal"),
        ("learned_active", 6, "Proposed, 6 targeted"),
    ]
    for population in ("external", "confirmation", "selective"):
        for index, (method, budget, label) in enumerate(quantities):
            cells = []
            for run in RUN_TEX:
                row = means[(means["population"] == population) & (means["run"] == run)
                            & (means["method"] == method) & (means["budget"] == budget)].iloc[0]
                cells += [f"{row['profile_mae']:.3f}", f"{row['barrier_abs_error']:.3f}"]
            name = {"external": "External", "confirmation": "Confirmation", "selective": "Fourth set"}[population]
            lines.append(f"{name if index == 0 else ''} & {label} & " + " & ".join(cells) + r" \\")
        if population != "selective":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    gates = pd.read_csv(TABLES / "e024_attribution_gates.csv")
    # The spin-0 fourth-set rows of the gate table were re-bootstrapped; report the original intervals instead.
    original = pd.read_csv(REGISTERED / "e016c_selective_effects.csv")
    original = original[(original["stratum"] == "accepted") & (original["effect_type"] == "relative_reduction")]
    lines += [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{The pre-specified decision criteria evaluated for the original (spin 0) and the corrected (spin 1) "
        r"predictions. "
        r"Entries are paired relative reductions of the proposed method with six labels (\%) and 95\% "
        r"profile-bootstrap intervals (5,000 resamples, fixed seeds). A criterion is met (\checkmark) when the "
        r"reduction reaches the pre-specified minimum and the lower bound exceeds zero. The fourth set was assessed "
        r"on the accepted profiles.}",
        r"\label{tab:si_gates}",
        r"\footnotesize",
        r"\begin{tabular}{lllrll}",
        r"\toprule",
        r"Population & Comparator & Endpoint & Minimum & Original (spin 0) & Corrected (spin 1) \\",
        r"\midrule",
    ]
    for population, stratum, name in (("external", "all", "External"), ("confirmation", "all", "Confirmation"),
                                      ("selective", "accepted", "Fourth set, accepted")):
        first = True
        for comparator in ("zero_shot_active", "learned_equal"):
            for metric in ("profile_mae", "barrier_abs_error"):
                cells = []
                for run in ("registered_uma_s_1p2_spin0", "regenerated_uma_s_1p2p1_spin1"):
                    row = gates[(gates["population"] == population) & (gates["stratum"] == stratum)
                                & (gates["run"] == run) & (gates["comparator"] == comparator)
                                & (gates["metric"] == metric)].iloc[0]
                    if population == "selective" and run == "registered_uma_s_1p2_spin0":
                        source = original[(original["comparator"] == comparator) & (original["metric"] == metric)].iloc[0]
                        assert abs(source["effect"] - row["effect"]) < 1e-9
                        row = row.copy()
                        row["ci_low"], row["ci_high"] = source["ci_low"], source["ci_high"]
                    mark = r" \checkmark" if row["passes"] else ""
                    cells.append(f"{100 * row['effect']:.1f} [{100 * row['ci_low']:.1f}, {100 * row['ci_high']:.1f}]{mark}")
                minimum = gates[(gates["comparator"] == comparator) & (gates["metric"] == metric)]["minimum_effect"].iloc[0]
                lines.append(
                    f"{name if first else ''} & {COMPARATOR_TEX[comparator]} & {ENDPOINT_TEX[metric]} & "
                    f"{100 * minimum:.0f} & {cells[0]} & {cells[1]} \\\\"
                )
                first = False
        if population != "selective":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_spin_attribution.tex", lines)


def offset_table() -> None:
    effects = pd.read_csv(TABLES / "e024_e022_effects.csv")
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Six-label effects of the proposed method when the profile offset is centred on all angles, as in "
        r"the evaluated method, and when it is estimated from the computed energies alone (generalized least squares "
        r"under the Gaussian-process covariance). Entries are paired relative reductions (\%) with 95\% "
        r"profile-bootstrap intervals (5,000 resamples).}",
        r"\label{tab:si_offset}",
        r"\footnotesize",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Zero-shot UMA} & \multicolumn{2}{c}{Equal spacing} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Population & Offset & Profile MAE & Barrier & Profile MAE & Barrier \\",
        r"\midrule",
    ]
    for population, stratum, name in (("external", "all", "External"), ("confirmation", "all", "Confirmation"),
                                      ("selective", "accepted", "Fourth set, accepted")):
        for variant, label in (("registered", "Centred on all angles"), ("offset_invariant", "From computed energies")):
            cells = []
            for comparator in ("zero_shot_active", "learned_equal"):
                for metric in ("profile_mae", "barrier_abs_error"):
                    row = effects[(effects["population"] == population) & (effects["stratum"] == stratum)
                                  & (effects["variant"] == variant) & (effects["comparator"] == comparator)
                                  & (effects["metric"] == metric)].iloc[0]
                    cells.append(f"{100 * row['effect']:.1f} [{100 * row['ci_low']:.1f}, {100 * row['ci_high']:.1f}]")
            lines.append(f"{name if variant == 'registered' else ''} & {label} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", r" & & \multicolumn{4}{c}{Proposed method, confirmation: profile MAE / barrier error "
              r"(kcal~mol$^{-1}$)} \\", r"Labels & Offset & \multicolumn{4}{c}{} \\"]
    for budget in (2, 4, 6):
        for variant, label in (("registered", "Centred on all angles"), ("offset_invariant", "From computed energies")):
            means = pd.read_csv(TABLES / f"e024_confirmation_{variant}_budget_means.csv").set_index(["method", "budget"])
            row = means.loc[("learned_active", budget)]
            lines.append(
                f"{budget if variant == 'registered' else ''} & {label} & "
                rf"\multicolumn{{4}}{{c}}{{{row['profile_mae']:.3f} / {row['barrier_abs_error']:.3f}}} \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_offset_invariant.tex", lines)


def learning_curve_table() -> None:
    curve = pd.read_csv(TABLES / "e024_learning_curve.csv")
    curve = curve[curve["method"] == "learned_active"]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Learning curve of the residual correction. The unchanged ensemble was fitted on the first $N$ "
        r"eligible profiles of shard 0, of which the first 1,000 form the development population, and evaluated "
        r"with the unchanged acquisition. Entries are mean "
        r"profile MAE and barrier error (kcal~mol$^{-1}$) of the learned prior before any label and of the proposed "
        r"method after six labels. Zero-shot UMA gives 0.351 and 0.603 (confirmation) and 0.327 and 0.566 "
        r"(external) before any label.}",
        r"\label{tab:si_learning_curve}",
        r"\footnotesize",
        r"\begin{tabular}{rrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Confirmation} & \multicolumn{4}{c}{External} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r" & \multicolumn{2}{c}{No label} & \multicolumn{2}{c}{Six labels} & \multicolumn{2}{c}{No label} "
        r"& \multicolumn{2}{c}{Six labels} \\",
        r"$N$ & MAE & Barrier & MAE & Barrier & MAE & Barrier & MAE & Barrier \\",
        r"\midrule",
    ]
    for size in sorted(curve["development_profiles"].unique()):
        cells = []
        for population in ("confirmation", "external"):
            for budget in (0, 6):
                row = curve[(curve["development_profiles"] == size) & (curve["population"] == population)
                            & (curve["budget"] == budget)].iloc[0]
                cells += [f"{row['profile_mae']:.3f}", f"{row['barrier_abs_error']:.3f}"]
        lines.append(f"{int(size):,} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_learning_curve.tex", lines)


def committee_table() -> None:
    committee = pd.read_csv(TABLES / "e024_committee_acquisition.csv.gz")
    committee = committee[committee["variant"] == "registered"]
    reference = pd.read_csv(TABLES / "e006b_confirmation_sparse_acquisition.csv.gz")
    reference = reference[reference["method"].isin(["learned_active", "learned_variance", "learned_equal"])]
    reference = reference.groupby(["method", "budget", "profile"], as_index=False)[["profile_mae", "barrier_abs_error"]].mean()
    combined = pd.concat([committee[["method", "budget", "profile", "profile_mae", "barrier_abs_error"]], reference])
    means = combined.groupby(["method", "budget"])[["profile_mae", "barrier_abs_error"]].mean()
    labels = {
        "learned_active": "Targeted (proposed)",
        "committee_targeted": "Ensemble spread $\\times$ extremum weight",
        "committee": "Ensemble spread (query by committee)",
        "learned_variance": "Gaussian-process uncertainty",
        "learned_equal": "Equal spacing",
    }
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Selection by the disagreement of the residual ensemble on the confirmation set ($n=1{,}000$), "
        r"all with the learned prior and the same Gaussian-process update. Entries are mean profile MAE and "
        r"barrier error (kcal~mol$^{-1}$).}",
        r"\label{tab:si_committee}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Profile MAE} & \multicolumn{3}{c}{Barrier error} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Selection & 2 & 4 & 6 & 2 & 4 & 6 \\",
        r"\midrule",
    ]
    for method, label in labels.items():
        cells = [f"{means.loc[(method, b), 'profile_mae']:.3f}" for b in (2, 4, 6)]
        cells += [f"{means.loc[(method, b), 'barrier_abs_error']:.3f}" for b in (2, 4, 6)]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_committee.tex", lines)


def checks_table() -> None:
    import json

    report = json.loads((TABLES / "e024_report.json").read_text())
    flags = pd.read_csv(TABLES / "e024_shape_flags.csv")
    labels = {
        "prior_disagreement": "Disagreement of learned prior and UMA (no label)",
        "mean_ensemble_spread": "Spread of the residual ensemble (no label)",
        "residual_range_after_two": "Range of computed residuals after two labels",
        "residual_range_after_six": "Range of computed residuals after six labels",
    }
    wrong = int((flags["uma_rank_correlation"] < 0.8).sum())
    failed = flags[flags["learned_active_mae6"] > 1.0]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Indicators of unreliable reconstructions on the confirmation set ($n=1{,}000$) that require no "
        r"further reference energy. Area under the receiver operating characteristic curve (AUROC) for identifying profiles on which UMA has the wrong shape (rank correlation "
        rf"below 0.8, $n={wrong}$), with 95\% profile-bootstrap intervals, and the ranks among 1,000 profiles of the "
        rf"{len(failed)} profiles whose six-label MAE exceeds 1~kcal~mol$^{{-1}}$ (rank 1 is the largest value).}}",
        r"\label{tab:si_flags}",
        r"\footnotesize",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Indicator & AUROC, wrong shape & Ranks of MAE $>1$ \\",
        r"\midrule",
    ]
    for indicator, label in labels.items():
        auroc = report["shape_flag_auroc"][indicator]["wrong_shape"]
        ranks = flags[indicator].rank(ascending=False)
        rank_text = ", ".join(str(int(ranks.loc[i])) for i in failed.sort_values("learned_active_mae6", ascending=False).index)
        lines.append(f"{label} & {auroc[0]:.2f} [{auroc[1]:.2f}, {auroc[2]:.2f}] & {rank_text} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    summary = pd.read_csv(TABLES / "e024_posterior_check_summary.csv")
    summary = summary[summary["variant"] == "registered"]
    lines += [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Posterior check after six labels on the confirmation set ($n=1{,}000$). Whenever the "
        r"reconstruction places a minimum or maximum at an uncomputed angle more than the margin below the lowest "
        r"or above the highest computed energy, that angle is computed, up to three additional labels per "
        r"profile. Margins and errors are in kcal~mol$^{-1}$; extra labels are the mean number of additional "
        r"labels per profile.}",
        r"\label{tab:si_posterior_check}",
        r"\footnotesize",
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"Margin & Triggered (\%) & Extra labels & MAE before & MAE after & Barrier before & Barrier after \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{row['margin']:.2f} & {100 * row['triggered_fraction']:.1f} & {row['mean_extra_labels']:.3f} & "
            f"{row['base_mae']:.4f} & {row['checked_mae']:.4f} & {row['base_barrier']:.4f} & "
            f"{row['checked_barrier']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_checks.tex", lines)


def main() -> None:
    shape_table()
    prior_free_table()
    discontinuity_table()
    confirmation_table()
    attribution_table()
    offset_table()
    learning_curve_table()
    committee_table()
    checks_table()
    print("Wrote the revision Supporting Information tables.")


if __name__ == "__main__":
    main()
