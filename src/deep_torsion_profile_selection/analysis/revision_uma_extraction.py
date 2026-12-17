"""E024A: regenerate the per-candidate UMA predictions for the AID revision.

The original prediction caches were not archived. This module rebuilds them
with the same extraction code (``representation_readiness._prediction``), one
profile per cache file, in parallel worker processes that each load the UMA
checkpoint once. Profiles are selected either by explicit identifier lists
(external, confirmation and fourth-set populations, taken from the versioned
result tables) or, for shard 0, as the first eligible profiles in lexical order,
which reproduces the development population and extends it for the learning
curve. No target energy is used for selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

_STATE: dict[str, object] = {}


def _worker_init(checkpoint: str, task: str, threads: int, spin: int) -> None:
    import torch
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.calculate import pretrained_mlip

    torch.set_num_threads(threads)
    predictor = pretrained_mlip.load_predict_unit(checkpoint, device="cpu")
    _STATE["predictor"] = predictor
    _STATE["calculator"] = FAIRChemCalculator(predictor, task_name=task)
    _STATE["spin"] = spin


def _cache_path(directory: Path, uuid: str) -> Path:
    return directory / f"{hashlib.sha256(uuid.encode()).hexdigest()}.npz"


def eligible(group, minimum_constraints: int) -> bool:
    numbers = np.asarray(group["atomic_numbers"]).reshape(-1)
    indices = np.asarray(group["torsion_atom_indices"]).reshape(-1).astype(int)
    if indices.size != 4 or indices.min() < 0 or indices.max() >= len(numbers):
        return False
    return sum(1 for key in group if key.startswith("constraint ")) >= minimum_constraints


def _extract(job: tuple[str, str, str]) -> tuple[str, bool, float]:
    import h5py

    from deep_torsion_profile_selection.dataset_audit import torsion_angle
    from deep_torsion_profile_selection.representation_readiness import (
        FEATURE_SCHEMA,
        _prediction,
        geometry_descriptor,
    )
    from deep_torsion_profile_selection.uma_preflight import formal_charge, prepare_atoms

    source, uuid, directory = job
    cache = _cache_path(Path(directory), uuid)
    if cache.is_file():
        return uuid, True, 0.0
    started = time.perf_counter()
    with h5py.File(source, "r") as handle:
        group = handle[uuid]
        numbers = np.asarray(group["atomic_numbers"]).reshape(-1).astype(int)
        indices = np.asarray(group["torsion_atom_indices"]).reshape(-1).astype(int)
        smiles_value = group["mapped_nonisomeric_smiles"][()]
        smiles = smiles_value.decode() if isinstance(smiles_value, bytes) else str(smiles_value)
        charge = formal_charge(smiles)
        keys = sorted(
            (key for key in group if key.startswith("constraint ")),
            key=lambda value: int(value.split()[-1]),
        )
        target, uma_energy, angles, global_values, local_values, descriptors = [], [], [], [], [], []
        for key in keys:
            constraint = group[key]
            coords = np.asarray(constraint["coords"], dtype=float)
            energy = float(np.asarray(constraint["energy"]).reshape(()))
            angle = torsion_angle(coords, indices)
            if coords.shape != (len(numbers), 3) or not math.isfinite(energy + angle):
                raise RuntimeError(f"Invalid candidate in profile {uuid}")
            atoms = prepare_atoms(numbers, coords, charge)
            # The registered pipeline passed spin 0; the OMol task expects the
            # spin multiplicity, which is 1 for these closed-shell molecules.
            atoms.info["spin"] = _STATE["spin"]
            predicted, global_value, local = _prediction(
                atoms, indices, _STATE["predictor"], _STATE["calculator"]
            )
            target.append(energy)
            uma_energy.append(predicted)
            angles.append(angle)
            global_values.append(global_value)
            local_values.append(local)
            descriptors.append(geometry_descriptor(numbers, coords, indices, angle))
    payload = {
        "uuid": np.asarray(uuid),
        "molecule": np.asarray(smiles),
        "target": np.asarray(target, dtype=np.float32),
        "uma_energy": np.asarray(uma_energy, dtype=np.float32),
        "angle": np.asarray(angles, dtype=np.float32),
        "global_uma": np.stack(global_values).astype(np.float32),
        "local_uma": np.stack(local_values).astype(np.float32),
        "descriptor": np.stack(descriptors).astype(np.float32),
        "feature_schema": np.asarray(FEATURE_SCHEMA),
    }
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, cache)
    return uuid, False, time.perf_counter() - started


def select_first_eligible(
    source: str, count: int, minimum_constraints: int, excluded_molecules: set[str]
) -> list[str]:
    import h5py

    chosen = []
    with h5py.File(source, "r") as handle:
        for uuid in sorted(handle.keys()):
            group = handle[uuid]
            if not eligible(group, minimum_constraints):
                continue
            if excluded_molecules:
                smiles = group["mapped_nonisomeric_smiles"][()]
                smiles = smiles.decode() if isinstance(smiles, bytes) else str(smiles)
                if smiles in excluded_molecules:
                    continue
            chosen.append(uuid)
            if len(chosen) >= count:
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="JSON list of {source, cache, uuids}")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", default="omol")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--spin", type=int, default=0, help="spin multiplicity passed to UMA")
    parser.add_argument("--log", required=True)
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    jobs = []
    for entry in plan:
        Path(entry["cache"]).mkdir(parents=True, exist_ok=True)
        jobs.extend((entry["source"], uuid, entry["cache"]) for uuid in entry["uuids"])
    started = time.perf_counter()
    done = 0
    seconds = []
    context = get_context("spawn")
    with context.Pool(
        args.workers,
        initializer=_worker_init,
        initargs=(args.checkpoint, args.task, args.threads, args.spin),
    ) as pool, open(args.log, "a") as log:
        for uuid, resumed, elapsed in pool.imap_unordered(_extract, jobs, chunksize=2):
            done += 1
            if not resumed:
                seconds.append(elapsed)
            if done % 100 == 0 or done == len(jobs):
                log.write(
                    f"{done}/{len(jobs)} profiles, {time.perf_counter() - started:.0f} s elapsed, "
                    f"median {np.median(seconds) if seconds else 0:.1f} s per profile\n"
                )
                log.flush()
    print(json.dumps({"profiles": len(jobs), "seconds": time.perf_counter() - started}))


if __name__ == "__main__":
    main()
