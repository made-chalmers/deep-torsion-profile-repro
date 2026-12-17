"""Effect of single-precision energy storage on the corrected results (E024C).

The profile caches of the registered pipeline, and of E024, store the absolute
target and UMA energies in single precision. At absolute energies of
4--9 x 10^5 kcal/mol, the spacing of single-precision numbers is 0.03--0.06
kcal/mol, so every stored energy carries a rounding error of up to half that
spacing. This script re-reads the target energies in double precision from the
pinned source files, keeps the stored priors, and re-runs the registered
evaluation for the primary methods. A second run additionally perturbs both
priors by an independent rounding error of the same size, which bounds the
effect of the rounding of the UMA energies themselves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from deep_torsion_profile_selection.endpoint_refinement import paired_effect
from deep_torsion_profile_selection.sparse_acquisition import _profiles, evaluate
from deep_torsion_profile_selection.dataset_audit import torsion_angle

METHODS = ["learned_active", "zero_shot_active", "learned_equal"]


def double_precision_targets(source: Path, profiles: pd.DataFrame) -> pd.Series:
    """Centred double-precision target energies aligned with the stored rows."""
    values = pd.Series(np.nan, index=profiles.index)
    with h5py.File(source, "r") as handle:
        for profile_id, group in profiles.groupby("profile"):
            node = handle[str(profile_id)]
            indices = np.asarray(node["torsion_atom_indices"]).reshape(-1).astype(int)
            keys = sorted((k for k in node if k.startswith("constraint ")), key=lambda v: int(v.split()[-1]))
            energies = np.array([float(np.asarray(node[k]["energy"]).reshape(())) for k in keys])
            angles = np.array([torsion_angle(np.asarray(node[k]["coords"], dtype=float), indices) for k in keys])
            centred = energies - energies.mean()
            stored_angles = group["angle_rad"].to_numpy(float)
            order = [int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - a)))))) for a in stored_angles]
            if len(set(order)) != len(order):
                raise ValueError(f"Ambiguous angle match in {profile_id}")
            values.loc[group.index] = centred[order]
    return values


def rounding_noise(values: pd.Series, magnitude: pd.Series, rng: np.random.Generator) -> np.ndarray:
    spacing = np.spacing(np.abs(magnitude.to_numpy(np.float32))).astype(float)
    return rng.uniform(-0.5, 0.5, size=len(values)) * spacing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--source", required=True, help="HDF5 file holding the population's profiles")
    parser.add_argument("--config", default="configs/experiments/e006b_confirmation.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config["methods"] = METHODS
    lengthscales = {m: float(v) for m, v in config["frozen_lengthscales_rad"].items()}

    predictions = pd.read_csv(args.predictions, dtype={"profile": str})
    profiles = _profiles(predictions, config)
    role = str(profiles["role"].iloc[0])
    exact = double_precision_targets(Path(args.source), profiles)
    report = {"max_abs_target_difference": float(np.max(np.abs(exact - profiles["target_centered_kcal_mol"])))}

    # Absolute magnitude of the energies, needed to size the rounding error of the priors.
    with h5py.File(args.source, "r") as handle:
        magnitude = profiles["profile"].map(
            lambda p: abs(float(np.asarray(handle[str(p)][next(k for k in handle[str(p)] if k.startswith("constraint "))]["energy"]).reshape(())))
        )

    runs = {"stored_single": profiles.copy()}
    double = profiles.copy()
    double["target_centered_kcal_mol"] = exact.to_numpy()
    runs["target_double"] = double
    perturbed = double.copy()
    rng = np.random.default_rng(20261204)
    for column in (config["proposed_prior"], config["zero_shot_prior"]):
        perturbed[column] = perturbed[column] + rounding_noise(perturbed[column], magnitude, rng)
    runs["target_double_prior_perturbed"] = perturbed

    summary, effects = [], []
    for name, frame in runs.items():
        table = evaluate(frame, config, role, lengthscales)
        table.to_csv(output / f"e024c_{name}_acquisition.csv.gz", index=False, compression="gzip")
        six = table[table["budget"] == 6].groupby(["method", "profile"], as_index=False)[["profile_mae", "barrier_abs_error"]].mean()
        for method in METHODS:
            rows = six[six["method"] == method]
            summary.append({"run": name, "method": method, "profile_mae": rows["profile_mae"].mean(),
                            "barrier_abs_error": rows["barrier_abs_error"].mean()})
        proposed = six[six["method"] == "learned_active"]
        for comparator in ("zero_shot_active", "learned_equal"):
            for metric in ("profile_mae", "barrier_abs_error"):
                for kind in ("relative_reduction", "difference"):
                    effect = paired_effect(proposed, six[six["method"] == comparator], metric, kind, 5000, 95_000)
                    effects.append({"run": name, "comparator": comparator, **effect})
    pd.DataFrame(summary).to_csv(output / "e024c_six_label_means.csv", index=False)
    pd.DataFrame(effects).to_csv(output / "e024c_effects.csv", index=False)
    (output / "e024c_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(pd.DataFrame(effects).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
