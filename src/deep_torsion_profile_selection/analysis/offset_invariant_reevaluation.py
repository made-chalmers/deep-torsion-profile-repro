"""Offset-invariant re-evaluation of the registered sparse-reconstruction runs.

The registered runs centred each profile's target energies on the mean over all
candidate angles, including angles that a method had not queried, and
conditioned a zero-mean residual Gaussian process on those values. Revealed
labels therefore carried information about the hidden profile mean. This
analysis re-runs the unchanged methods from the cached candidate predictions
with the unknown energy offset estimated from the revealed labels by
generalized least squares, so
the reconstructions no longer depend on how the targets were centred.

For each population it first replays the registered formulation and requires
agreement with the stored acquisition table, then evaluates the offset-invariant
formulation and reports every registered effect and gate side by side. No new
quantum chemistry or model fitting is performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from deep_torsion_profile_selection.external_shard_validation import _effects
from deep_torsion_profile_selection.sparse_acquisition import _profiles, evaluate

METRICS = ["profile_mae", "barrier_abs_error"]


def _strata(path: str | None) -> dict[str, set[str]]:
    if not path:
        return {"all": set()}
    frame = pd.read_csv(path)
    strata = {"all": set(frame["profile"].astype(str))}
    for stratum, group in frame.groupby("stratum"):
        strata[str(stratum)] = set(group["profile"].astype(str))
    return strata


def _replay_difference(replayed: pd.DataFrame, stored_path: str) -> float:
    """Largest absolute metric difference between a replay and the stored table."""
    stored = pd.read_csv(stored_path)
    keys = ["profile", "method", "trajectory", "budget"]
    merged = replayed.merge(stored, on=keys, suffixes=("_replay", "_stored"))
    if len(merged) != len(stored):
        raise ValueError(
            f"Replay covers {len(merged)} of {len(stored)} stored rows in {stored_path}"
        )
    return float(
        max(
            np.nanmax(np.abs(merged[f"{metric}_replay"] - merged[f"{metric}_stored"]))
            for metric in METRICS
        )
    )


def _population_effects(
    table: pd.DataFrame,
    config: dict[str, Any],
    strata: dict[str, set[str]],
    population: str,
    variant: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, bool]]]:
    records: list[dict[str, Any]] = []
    gates: dict[str, dict[str, bool]] = {}
    for stratum, members in strata.items():
        subset = table if not members else table[table["profile"].isin(members)]
        effects, checks = _effects(subset, config)
        for row in effects.to_dict("records"):
            records.append(
                {
                    "population": population,
                    "stratum": stratum,
                    "variant": variant,
                    **row,
                }
            )
        gates[stratum] = checks
    return records, gates


def run(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    lengthscales = {
        method: float(value)
        for method, value in config["frozen_lengthscales_rad"].items()
    }
    output_directory = Path(config["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    all_effects: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "experiment": config["experiment"],
        "classification": config["classification"],
        "gp_marginalize_offset": bool(config["gp_marginalize_offset"]),
        "populations": {},
    }
    for population in config["populations"]:
        name = population["name"]
        predictions = pd.read_csv(population["predictions"])
        profiles = _profiles(predictions, config)
        strata = _strata(population.get("strata"))
        population_summary: dict[str, Any] = {}

        registered_config = {**config, "gp_marginalize_offset": False}
        registered = evaluate(
            profiles, registered_config, population["role"], lengthscales
        )
        difference = _replay_difference(registered, population["stored_table"])
        population_summary["registered_replay_max_abs_difference"] = difference
        if difference > float(config["replay_tolerance_kcal_mol"]):
            raise ValueError(
                f"{name}: registered replay differs from stored table by {difference}"
            )

        invariant = evaluate(profiles, config, population["role"], lengthscales)
        invariant.to_csv(
            output_directory / f"e022_{name}_sparse_acquisition.csv.gz",
            index=False,
            compression="gzip",
        )
        for variant, table in (
            ("registered", registered),
            ("offset_invariant", invariant),
        ):
            records, gates = _population_effects(table, config, strata, name, variant)
            all_effects.extend(records)
            population_summary[f"{variant}_gates"] = gates
            population_summary[f"{variant}_all_gates_pass"] = {
                stratum: bool(all(checks.values())) for stratum, checks in gates.items()
            }
        budget_means = (
            invariant.groupby(["method", "budget", "profile"], as_index=False)[METRICS]
            .mean()
            .groupby(["method", "budget"], as_index=False)[METRICS]
            .mean()
        )
        budget_means.to_csv(
            output_directory / f"e022_{name}_budget_means.csv", index=False
        )
        summary["populations"][name] = population_summary

    effects_path = output_directory / "e022_offset_invariant_effects.csv"
    pd.DataFrame.from_records(all_effects).to_csv(effects_path, index=False)
    audit_path = Path(config["audit"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2))


if __name__ == "__main__":
    main()
