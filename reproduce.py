"""Regenerate the tables and figures of the revised article and its Supporting Information.

The revised results use UMA predictions generated with the correct spin
multiplicity (E024). Their derived tables are in ``results/tables_corrected``;
the tables of the original submission (spin input 0) are kept unchanged in
``results/tables`` for comparison.

Usage:
    python reproduce.py                 # figures and LaTeX tables
    python reproduce.py --attribution   # also recompute the spin attribution (Tables S5 and S6)
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(module: str, arguments: list[str] | None = None) -> None:
    saved = sys.argv
    sys.argv = [module, *(arguments or [])]
    try:
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attribution", action="store_true",
                        help="recompute the comparison of the submitted and the corrected predictions")
    args = parser.parse_args()

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    os.environ["TORSION_TABLES"] = "results/tables_corrected"
    (ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)

    if args.attribution:
        run(
            "deep_torsion_profile_selection.analysis.revision_attribution",
            [
                "--tables", "results/tables",
                "--configs", "configs/experiments",
                "--spin0", "results/e024/spin0",
                "--spin1", "results/e024/spin1",
                "--output", "results/tables_corrected",
            ],
        )

    for module in (
        "deep_torsion_profile_selection.figures.make_all",
        "deep_torsion_profile_selection.figures.supplementary",
        "deep_torsion_profile_selection.analysis.revision_tables",
        "deep_torsion_profile_selection.analysis.second_revision_tables",
    ):
        run(module)


if __name__ == "__main__":
    main()
