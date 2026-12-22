"""Write the Supporting Information tables added in the second AID revision.

Every value is read from the E025 result tables. All analyses are descriptive
and were designed after the confirmation.

Usage:
    TORSION_TABLES=results/tables_corrected \
        python -m deep_torsion_profile_selection.analysis.second_revision_tables
"""

from __future__ import annotations

import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

TABLES = Path(os.environ.get("TORSION_TABLES", "results/tables_corrected"))
OUTPUT = Path("paper/tables")
POPULATIONS = {
    "themol": "All of THEMol",
    "external": "Shard 1 (external)",
    "confirmation": "Shard 2 (confirmation)",
    "selective": "Shard 3 (fourth set)",
}
LEVELS = {
    "named": "Named groups of the RDKit fragment catalogue",
    "core": "Groups of the Ertl algorithm, marked atoms only",
    "environment": "Groups of the Ertl algorithm with their carbon environment",
}
STRATA = {
    "all_groups_in_development": "All groups in development",
    "group_absent_from_development": "At least one group absent",
}
STRATEGIES = {
    "learned_prior": "Learned prior, no DFT",
    "learned_triage": "Learned prior, targeted DFT near the threshold",
    "uma_prior": "Uncorrected UMA, no DFT",
    "uma_triage": "Uncorrected UMA, targeted DFT near the threshold",
    "search_10": "Bracketing search, four initial energies",
    "search_10_initial3": "Bracketing search, three initial energies",
    "search_10_initial6": "Bracketing search, six initial energies",
}


def _write(name: str, lines: list[str]) -> None:
    (OUTPUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _tenth(value: float) -> str:
    """One decimal, halves rounded up; 2,000 molecules give steps of 0.05."""
    exact = Decimal(repr(round(100 * float(value), 8)))
    return str(exact.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _percent(value: float) -> str:
    """One decimal; values that only round to 100 are shown as such."""
    text = _tenth(value)
    return "$>99.9$" if text == "100.0" and value < 1 else text


def _count(value: float) -> str:
    return f"{int(value):,}".replace(",", "{,}")


def coverage_table() -> None:
    data = pd.read_csv(TABLES / "e025_functional_group_coverage.csv").set_index(["level", "population"])
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Coverage of functional groups by the 1,000 development molecules, for three definitions of a "
        r"functional group (Methods). ``Distinct'' is the number of different groups in a population and the percentage "
        r"of them that occur in development; ``common'' is restricted to groups present in at least 0.1\% of THEMol "
        r"molecules; ``occurrences'' weights each group by the number of molecules that contain it; and the last column "
        r"gives the percentage of molecules whose groups all occur in development. THEMol molecules were made unique "
        r"without stereochemistry. The analysis is descriptive and was designed after the confirmation.}",
        r"\label{tab:si_group_coverage}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Distinct} & Common & Occurrences & Molecules \\",
        r"\cmidrule(lr){3-4}",
        r"Population & Molecules & $n$ & covered (\%) & covered (\%) & covered (\%) & covered (\%) \\",
    ]
    for level, title in LEVELS.items():
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\"]
        for population, label in POPULATIONS.items():
            row = data.loc[(level, population)]
            lines.append(
                f"{label} & {_count(row['molecules'])} & {_count(row['distinct_groups'])} & "
                f"{_percent(row['distinct_covered_fraction'])} & {_percent(row['common_covered_fraction'])} & "
                f"{_percent(row['occurrence_covered_fraction'])} & {_percent(row['molecules_all_covered_fraction'])} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_functional_group_coverage.tex", lines)


def error_table() -> None:
    data = pd.read_csv(TABLES / "e025_functional_group_errors.csv").set_index(
        ["population", "stratum", "budget", "metric"]
    )
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Errors for held-out molecules with and without a functional group that is absent from the "
        r"development molecules, by the definition that includes the carbon environment. Entries are mean errors of the "
        r"proposed method (kcal~mol$^{-1}$) and paired relative reductions (\%) versus zero-shot active acquisition, with "
        r"95\% profile-bootstrap intervals (5,000 resamples); without labels, the comparison is between the learned prior "
        r"and uncorrected UMA. The analysis is descriptive and was designed after the confirmation.}",
        r"\label{tab:si_group_errors}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Profile MAE} & \multicolumn{2}{c}{Barrier error} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Functional groups & Profiles & Labels & Mean & Reduction & Mean & Reduction \\",
    ]
    for population, title in (("pooled", "Shards 1--3"), ("external", "Shard 1 (external)"),
                              ("confirmation", "Shard 2 (confirmation)"), ("selective", "Shard 3 (fourth set)")):
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\"]
        for stratum, label in STRATA.items():
            for budget in (0, 2, 6) if population == "pooled" else (0, 6):
                cells = []
                for metric in ("profile_mae", "barrier_abs_error"):
                    row = data.loc[(population, stratum, budget, metric)]
                    cells.append(f"{row['learned_mean']:.3f}")
                    cells.append(f"{100 * row['relative_reduction']:.1f} [{100 * row['ci_low']:.1f}, "
                                 f"{100 * row['ci_high']:.1f}]".replace("-", "$-$"))
                first = f"{label} & {_count(row['profiles'])}" if budget == 0 else " & "
                lines.append(f"{first} & {budget} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_functional_group_errors.tex", lines)


def screening_table() -> None:
    data = pd.read_csv(TABLES / "e025_screening_decisions.csv")
    data = data[data["population"] == "pooled"].set_index(["threshold_kcal_mol", "method"])
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Decisions at a barrier threshold for the 2,000 profiles of shards 2 and 3. Entries are the percentage "
        r"of profiles placed on the correct side of the threshold with 95\% profile-bootstrap intervals (5,000 resamples), "
        r"the number of wrong decisions and the mean number of DFT energies per molecule. Targeted DFT denotes two energies "
        r"for each profile whose predicted barrier lies within the margin of the threshold (1.05~kcal~mol$^{-1}$ for the "
        r"learned prior and 1.66~kcal~mol$^{-1}$ for UMA, fixed on shard 1), with the energy offset estimated from these two "
        r"energies alone. The search uses ten energies per molecule. Energies used to train the correction are not included. "
        r"The analysis is descriptive and was designed after the confirmation.}",
        r"\label{tab:si_screening}",
        r"\footnotesize",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Strategy & Correct (\%) & Wrong & DFT energies \\",
    ]
    for threshold in sorted(data.index.get_level_values(0).unique()):
        above = int(data.loc[(threshold, "search_10"), "above_threshold"])
        lines += [r"\midrule",
                  rf"\multicolumn{{4}}{{l}}{{\emph{{Threshold {threshold:.0f}~kcal~mol$^{{-1}}$ "
                  rf"({_count(above)} profiles above)}}}} \\"]
        for method, label in STRATEGIES.items():
            row = data.loc[(threshold, method)]
            calculations = f"{row['mean_calculations']:.2f}" if 0 < row["mean_calculations"] < 10 else (
                f"{row['mean_calculations']:.0f}")
            lines.append(f"{label} & {_tenth(row['correct'])} [{_tenth(row['correct_low'])}, "
                         f"{_tenth(row['correct_high'])}] & {int(row['misassigned'])} & {calculations} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("si_screening.tex", lines)


def main() -> None:
    coverage_table()
    error_table()
    screening_table()
    print("Wrote the Supporting Information tables of the second revision.")


if __name__ == "__main__":
    main()
