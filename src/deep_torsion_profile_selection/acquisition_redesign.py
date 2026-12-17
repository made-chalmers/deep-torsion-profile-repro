"""Validation-only redesign of the extrema acquisition rule after E003."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .sparse_acquisition import _profiles, simulate_profile


def evaluate_variant(
    profiles: pd.DataFrame,
    config: dict[str, Any],
    name: str,
    prior_column: str,
    policy: str,
    exploration_weight: float,
) -> pd.DataFrame:
    records = []
    role_data = profiles[profiles["role"] == config["development_role"]]
    for (seed, profile_id), group in role_data.groupby(["seed", "profile"], sort=True):
        group = group.sort_values("angle_rad")
        target = group["target_centered_kcal_mol"].to_numpy(float)
        prior = group[prior_column].to_numpy(float)
        angles = group["angle_rad"].to_numpy(float)
        simulation = simulate_profile(
            angles,
            target,
            prior,
            [int(value) for value in config["budgets"]],
            policy=policy,
            lengthscale=float(config["lengthscale_rad"]),
            noise_variance=float(config["gp_noise_variance"]),
            rng=np.random.default_rng(int(seed) + 791),
            exploration_weight=exploration_weight,
        )
        for row in simulation:
            records.append(
                {
                    "seed": seed,
                    "profile": profile_id,
                    "variant": name,
                    "prior": prior_column,
                    "policy": policy,
                    "exploration_weight": exploration_weight,
                    **row,
                }
            )
    return pd.DataFrame(records)


def select_extrema_variant(table: pd.DataFrame, config: dict[str, Any]) -> str:
    candidates = table[table["variant"].str.startswith("learned_extrema_beta")]
    candidates = candidates[candidates["budget"].isin(config["selection_budgets"])]
    means = candidates.groupby(["variant", "budget"], as_index=False)[
        ["minimum_regret", "barrier_abs_error"]
    ].mean()
    means["regret_rank"] = means.groupby("budget")["minimum_regret"].rank(method="min")
    means["barrier_rank"] = means.groupby("budget")["barrier_abs_error"].rank(
        method="min"
    )
    scores = means.groupby("variant")[["regret_rank", "barrier_rank"]].sum()
    return str((scores["regret_rank"] + scores["barrier_rank"]).idxmin())


def run(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(config["candidate_predictions"])
    profiles = _profiles(predictions, config)
    tables = []
    for weight in config["extrema_exploration_weights"]:
        tables.append(
            evaluate_variant(
                profiles,
                config,
                f"learned_extrema_beta{weight:g}",
                config["proposed_prior"],
                "extrema",
                float(weight),
            )
        )
    tables.extend(
        [
            evaluate_variant(
                profiles,
                config,
                "learned_active_e003",
                config["proposed_prior"],
                "active",
                1.0,
            ),
            evaluate_variant(
                profiles,
                config,
                "learned_variance",
                config["proposed_prior"],
                "variance",
                1.0,
            ),
            evaluate_variant(
                profiles,
                config,
                "zero_shot_extrema_beta1",
                config["zero_shot_prior"],
                "extrema",
                1.0,
            ),
        ]
    )
    table = pd.concat(tables, ignore_index=True)
    selected = select_extrema_variant(table, config)
    selection = table[
        (table["variant"] == selected)
        & table["budget"].isin(config["selection_budgets"])
    ]
    result = {
        "experiment_id": config["experiment_id"],
        "completion_status": "completed",
        "development_role_only": True,
        "selected_variant": selected,
        "selected_exploration_weight": float(selection["exploration_weight"].iloc[0]),
        "selection_budgets": config["selection_budgets"],
        "selected_mean_minimum_regret": float(selection["minimum_regret"].mean()),
        "selected_mean_barrier_abs_error": float(selection["barrier_abs_error"].mean()),
        "next_action": "freeze selected rule before fresh-profile assessment",
    }
    output_table = Path(config["output_table"])
    output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_table, index=False)
    output_json = Path(config["output_json"])
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.config), indent=2))


if __name__ == "__main__":
    main()
