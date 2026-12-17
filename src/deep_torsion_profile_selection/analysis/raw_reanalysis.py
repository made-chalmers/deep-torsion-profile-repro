"""E023: post-confirmatory raw-data reanalysis for the AID revision.

Rebuilds the 1,000 confirmation profiles from the pinned THEMol shard 2 and
verifies them against the stored E006B prior-free baselines. It then
evaluates prior-free search strategies, including a bisection-type
bracketing search, at 0--12 labels, and records for every profile whether
non-scanned dihedrals switch between angularly adjacent constrained
geometries and how many minima and maxima the DFT profile has. No UMA
inference or model fitting is involved; the analysis is descriptive and
cannot alter the confirmation result.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from deep_torsion_profile_selection.dataset_audit import sha256_file, torsion_angle
from deep_torsion_profile_selection.sparse_acquisition import (
    equal_spacing_order,
    periodic_interpolation,
    reconstruction_metrics,
    simulate_profile,
)

# Cordero et al. (2008) covalent radii in angstrom for the THEMol elements.
COVALENT_RADII = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39,
}
BOND_TOLERANCE = 0.40
ADJACENT_GAP_RAD = math.radians(23.0)
CONTROL_METHODS = {
    "equal_spacing_interpolation": ("equal", True, 0.70),
    "path_gp_active": ("active", False, 0.35),
    "path_gp_variance": ("variance", False, 0.35),
}
CONTROL_BUDGETS = [0, 1, 2, 4, 6]
NEW_BUDGETS = list(range(13))
NOISE_VARIANCE = 0.0025


def read_group(group) -> dict[str, np.ndarray]:
    """Read one profile exactly as the confirmation extraction did."""
    numbers = np.asarray(group["atomic_numbers"]).reshape(-1).astype(int)
    indices = np.asarray(group["torsion_atom_indices"]).reshape(-1).astype(int)
    keys = sorted(
        (key for key in group if key.startswith("constraint ")),
        key=lambda value: int(value.split()[-1]),
    )
    energies, angles, frames = [], [], []
    for key in keys:
        constraint = group[key]
        coords = np.asarray(constraint["coords"], dtype=float)
        energies.append(float(np.asarray(constraint["energy"]).reshape(())))
        angles.append(torsion_angle(coords, indices))
        frames.append(coords)
    target = np.asarray(energies, dtype=np.float32)
    angle = np.asarray(angles, dtype=np.float32)
    centred = target - target.mean()
    order = np.argsort(angle.astype(float), kind="stable")
    smiles = group["mapped_nonisomeric_smiles"][()]
    return {
        "smiles": smiles.decode() if isinstance(smiles, bytes) else str(smiles),
        "numbers": numbers,
        "indices": indices,
        "angles": angle.astype(float)[order],
        "target": centred.astype(float)[order],
        "raw_energy": np.asarray(energies, dtype=float)[order],
        "frames": np.stack(frames)[order],
    }


def bracketing_search(
    angles: np.ndarray, target: np.ndarray, budgets: list[int], coarse: int
) -> list[dict[str, object]]:
    """Coarse equal-spacing scan followed by bisection of extremum brackets.

    After ``coarse`` target-blind labels, each label halves the larger
    unevaluated gap next to the current best maximum or minimum, alternating
    between the two. Once both extrema are bracketed by evaluated neighbours,
    the largest remaining gap anywhere is halved. The barrier is the range of
    the evaluated energies, and the profile is their periodic interpolation.
    """
    n = len(angles)
    ring = np.argsort(np.mod(angles, 2 * math.pi), kind="stable")
    position = np.empty(n, dtype=int)
    position[ring] = np.arange(n)
    coarse_order = equal_spacing_order(angles)
    observed: list[int] = []
    records = []
    refinements = 0
    for budget in range(max(budgets) + 1):
        if budget in budgets:
            prediction = periodic_interpolation(angles, target, observed)
            records.append(
                {
                    "budget": budget,
                    "selected_indices": ";".join(map(str, observed)),
                    **reconstruction_metrics(target, prediction),
                }
            )
        if budget == max(budgets):
            break
        if len(observed) < coarse:
            observed.append(coarse_order[len(observed)])
            continue
        occupied = set(int(position[index]) for index in observed)
        goals = ["max", "min"] if refinements % 2 == 0 else ["min", "max"]
        selected = None
        for goal in goals:
            values = target[observed]
            best = observed[int(np.argmax(values) if goal == "max" else np.argmin(values))]
            centre = int(position[best])
            sides = []
            for step in (-1, 1):
                gap, cursor = [], (centre + step) % n
                while cursor not in occupied:
                    gap.append(cursor)
                    cursor = (cursor + step) % n
                sides.append(gap)
            gap = sides[1] if len(sides[1]) >= len(sides[0]) else sides[0]
            if gap:
                selected = int(ring[gap[(len(gap) - 1) // 2]])
                break
        if selected is None:
            ordered = sorted(occupied)
            best_gap: list[int] = []
            for left, right in zip(ordered, ordered[1:] + [ordered[0] + n]):
                gap = [value % n for value in range(left + 1, right)]
                if len(gap) > len(best_gap):
                    best_gap = gap
            selected = int(ring[best_gap[(len(best_gap) - 1) // 2]])
        observed.append(selected)
        refinements += 1
    return records


def bonded(numbers: np.ndarray, coords: np.ndarray) -> np.ndarray:
    radii = np.asarray([COVALENT_RADII.get(int(value), 1.5) for value in numbers])
    distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    adjacency = distance < radii[:, None] + radii[None, :] + BOND_TOLERANCE
    np.fill_diagonal(adjacency, False)
    return adjacency


def dihedrals(frames: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Signed dihedral angles in radians, shape (frames, quads)."""
    p0, p1, p2, p3 = (frames[:, quads[:, column]] for column in range(4))
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return np.arctan2(y, x)


def symmetry_classes(numbers: np.ndarray, adjacency: np.ndarray) -> np.ndarray:
    """Topologically equivalent atoms by colour refinement of the bond graph.

    Atoms start coloured by element and are refined by the multiset of their
    neighbours' colours until the partition is stable. The three fluorines of a
    CF3 group, the oxygens of a sulfonyl or nitro group and the two ortho
    carbons of a symmetric phenyl ring thus share a class.
    """
    colours = np.asarray(numbers, dtype=int).copy()
    for _ in range(len(colours)):
        signatures = [
            (int(colours[atom]), tuple(sorted(int(c) for c in colours[np.flatnonzero(adjacency[atom])])))
            for atom in range(len(colours))
        ]
        lookup = {signature: index for index, signature in enumerate(sorted(set(signatures)))}
        refined = np.asarray([lookup[signature] for signature in signatures])
        if len(set(refined.tolist())) == len(set(colours.tolist())):
            return refined
        colours = refined
    return colours


def in_ring(adjacency: np.ndarray, first: int, second: int) -> bool:
    graph = adjacency.copy()
    graph[first, second] = graph[second, first] = False
    seen, frontier = {first}, [first]
    while frontier:
        node = frontier.pop()
        for neighbour in np.flatnonzero(graph[node]):
            if neighbour == second:
                return True
            if neighbour not in seen:
                seen.add(int(neighbour))
                frontier.append(int(neighbour))
    return False


def scan_characteristics(profile: dict[str, np.ndarray]) -> dict[str, object]:
    numbers, frames = profile["numbers"], profile["frames"]
    centre = {int(profile["indices"][1]), int(profile["indices"][2])}
    reference = bonded(numbers, frames[0])
    bond_changes = int(
        sum(np.any(bonded(numbers, frame) != reference) for frame in frames[1:])
    )
    heavy = numbers > 1
    polar = np.isin(numbers, [7, 8, 16])
    classes = symmetry_classes(numbers, reference)

    def equivalent(centre_atom: int, other: int, chosen: int, allow_h: bool) -> list[int]:
        return [
            int(atom) for atom in np.flatnonzero(reference[centre_atom])
            if atom != other and (allow_h or heavy[atom]) and classes[atom] == classes[chosen]
        ]

    heavy_quads, polar_quads, heavy_members, polar_members = [], [], [], []
    for j, k in zip(*np.nonzero(np.triu(reference))):
        if {int(j), int(k)} == centre or not (heavy[j] and heavy[k]):
            continue
        left = [i for i in np.flatnonzero(reference[j]) if i != k]
        right = [i for i in np.flatnonzero(reference[k]) if i != j]
        left_heavy = [i for i in left if heavy[i]]
        right_heavy = [i for i in right if heavy[i]]
        if left_heavy and right_heavy:
            quad = (min(left_heavy), j, k, min(right_heavy))
            heavy_quads.append(quad)
            heavy_members.append(
                (equivalent(j, k, quad[0], False), j, k, equivalent(k, j, quad[3], False))
            )
        elif left and right:
            if (polar[j] and not left_heavy and right_heavy) or (
                polar[k] and not right_heavy and left_heavy
            ):
                quad = (min(left), j, k, min(right))
                polar_quads.append(quad)
                polar_members.append(
                    (equivalent(j, k, quad[0], True), j, k, equivalent(k, j, quad[3], True))
                )

    angles = profile["angles"]
    pairs = [(index, index + 1) for index in range(len(angles) - 1)]
    wrap_gap = angles[0] + 2 * math.pi - angles[-1]
    if wrap_gap <= ADJACENT_GAP_RAD:
        pairs.append((len(angles) - 1, 0))
    pairs = [
        (a, b) for a, b in pairs
        if (b == 0 and wrap_gap <= ADJACENT_GAP_RAD)
        or (b != 0 and angles[b] - angles[a] <= ADJACENT_GAP_RAD)
    ]

    def jumps(quads: list[tuple[int, int, int, int]]) -> np.ndarray:
        if not quads or not pairs:
            return np.zeros((len(pairs), 0))
        values = dihedrals(frames, np.asarray(quads, dtype=int))
        first = values[[a for a, _ in pairs]]
        second = values[[b for _, b in pairs]]
        difference = np.abs(np.angle(np.exp(1j * (second - first))))
        return np.degrees(difference)

    def symmetric_jumps(quads, members) -> np.ndarray:
        """Jumps up to permutation of topologically equivalent end atoms."""
        if not quads or not pairs:
            return np.zeros((len(pairs), 0))
        expanded, owner = [], []
        for index, (left, j, k, right) in enumerate(members):
            for first_atom in left:
                for last_atom in right:
                    expanded.append((first_atom, j, k, last_atom))
                    owner.append(index)
        owner = np.asarray(owner)
        start = dihedrals(frames, np.asarray(quads, dtype=int))[[a for a, _ in pairs]]
        end = dihedrals(frames, np.asarray(expanded, dtype=int))[[b for _, b in pairs]]
        difference = np.degrees(np.abs(np.angle(np.exp(1j * (end - start[:, owner])))))
        minimum = np.full((len(quads), len(pairs)), np.inf)
        np.minimum.at(minimum, owner, difference.T)
        return minimum.T

    heavy_jumps = jumps(heavy_quads)
    polar_jumps = jumps(polar_quads)
    heavy_symmetric = symmetric_jumps(heavy_quads, heavy_members)
    polar_symmetric = symmetric_jumps(polar_quads, polar_members)
    energy = profile["raw_energy"]
    energy_steps = np.asarray([abs(energy[b] - energy[a]) for a, b in pairs])
    switch = heavy_jumps.max(axis=1) > 60.0 if heavy_jumps.size else np.zeros(len(pairs), bool)
    symmetric_switch = (
        heavy_symmetric.max(axis=1) > 60.0 if heavy_symmetric.size else np.zeros(len(pairs), bool)
    )

    full_circle = len(pairs) == len(angles)
    relative = profile["target"] - profile["target"].min()
    if full_circle:
        before, after = np.roll(relative, 1), np.roll(relative, -1)
        minima = int(np.sum((relative < before) & (relative < after)))
        maxima = int(np.sum((relative > before) & (relative > after)))
    else:
        interior = relative[1:-1]
        minima = int(np.sum((interior < relative[:-2]) & (interior < relative[2:])))
        maxima = int(np.sum((interior > relative[:-2]) & (interior > relative[2:])))
    return {
        "candidate_count": len(angles),
        "full_circle": full_circle,
        "central_bond_in_ring": in_ring(reference, *sorted(centre)),
        "frames_with_bond_change": bond_changes,
        "heavy_dihedrals": len(heavy_quads),
        "polar_h_dihedrals": len(polar_quads),
        "max_heavy_dihedral_jump_deg": float(heavy_jumps.max()) if heavy_jumps.size else 0.0,
        "max_polar_h_dihedral_jump_deg": float(polar_jumps.max()) if polar_jumps.size else 0.0,
        "adjacent_pairs_heavy_jump_over_30": int(np.sum(heavy_jumps.max(axis=1) > 30.0)) if heavy_jumps.size else 0,
        "adjacent_pairs_heavy_jump_over_60": int(np.sum(switch)),
        "adjacent_pairs_polar_h_jump_over_60": int(np.sum(polar_jumps.max(axis=1) > 60.0)) if polar_jumps.size else 0,
        "max_energy_step_kcal_mol": float(energy_steps.max()) if energy_steps.size else 0.0,
        "max_energy_step_at_switch_kcal_mol": float(energy_steps[switch].max()) if np.any(switch) else 0.0,
        "max_heavy_dihedral_jump_symmetric_deg": float(heavy_symmetric.max()) if heavy_symmetric.size else 0.0,
        "adjacent_pairs_heavy_symmetric_jump_over_30": int(np.sum(heavy_symmetric.max(axis=1) > 30.0)) if heavy_symmetric.size else 0,
        "adjacent_pairs_heavy_symmetric_jump_over_60": int(np.sum(symmetric_switch)),
        "adjacent_pairs_polar_h_symmetric_jump_over_60": int(np.sum(polar_symmetric.max(axis=1) > 60.0)) if polar_symmetric.size else 0,
        "max_energy_step_at_symmetric_switch_kcal_mol": float(energy_steps[symmetric_switch].max()) if np.any(symmetric_switch) else 0.0,
        "median_energy_step_kcal_mol": float(np.median(energy_steps)) if energy_steps.size else 0.0,
        "dft_span_kcal_mol": float(np.ptp(relative)),
        "dft_local_minima": minima,
        "dft_local_maxima": maxima,
        "median_abs_raw_energy": float(np.median(np.abs(energy))),
        "torsion_atom_indices": ";".join(map(str, profile["indices"])),
        "torsion_atomic_numbers": ";".join(str(int(numbers[i])) for i in profile["indices"]),
        "atom_map_consistent": atom_map_consistent(profile["smiles"], numbers),
    }


def atom_map_consistent(smiles: str, numbers: np.ndarray) -> bool | None:
    """Whether atom-map number i + 1 in the SMILES carries element numbers[i]."""
    try:
        from rdkit import Chem
    except ImportError:
        return None
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return False
    mapped = {atom.GetAtomMapNum(): atom.GetAtomicNum() for atom in molecule.GetAtoms()}
    return len(mapped) == len(numbers) and all(
        mapped.get(index + 1) == int(value) for index, value in enumerate(numbers)
    )


def run(args: argparse.Namespace) -> None:
    import h5py

    started = time.perf_counter()
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    source = Path(args.source_h5)
    source_sha256 = sha256_file(source)
    if source_sha256 != args.expected_sha256:
        raise RuntimeError(f"THEMol shard SHA-256 mismatch: {source_sha256}")
    profiles = pd.read_csv(args.profiles, usecols=["profile", "candidate_count"])
    if args.limit:
        profiles = profiles.head(args.limit)
    stored = pd.read_csv(args.stored_acquisition)
    stored = stored[stored["method"].isin(CONTROL_METHODS)]
    stored = stored.set_index(["profile", "method", "budget"])

    control_rows, new_rows, characteristic_rows, curve_rows = [], [], [], []
    unit_attributes: dict[str, str] = {}
    with h5py.File(source, "r") as handle:
        unit_attributes = {key: str(value) for key, value in handle.attrs.items()}
        for number, profile_id in enumerate(profiles["profile"].astype(str)):
            group = handle[profile_id]
            if not unit_attributes.get("first_group_attrs"):
                unit_attributes["first_group_attrs"] = json.dumps(
                    {key: str(value) for key, value in group.attrs.items()}
                )
                first_key = next(key for key in group if key.startswith("constraint "))
                unit_attributes["energy_attrs"] = json.dumps(
                    {key: str(value) for key, value in group[first_key]["energy"].attrs.items()}
                )
            profile = read_group(group)
            angles, target = profile["angles"], profile["target"]
            zeros = np.zeros_like(target)
            for method, (policy, interpolation, lengthscale) in CONTROL_METHODS.items():
                for budgets, rows in ((CONTROL_BUDGETS, control_rows), (NEW_BUDGETS, new_rows)):
                    usable = [budget for budget in budgets if budget < len(angles)]
                    records = simulate_profile(
                        angles, target, zeros, usable,
                        policy=policy, lengthscale=lengthscale,
                        noise_variance=NOISE_VARIANCE,
                        rng=np.random.default_rng(0), interpolation=interpolation,
                    )
                    for record in records:
                        rows.append({"profile": profile_id, "method": method, **record})
            for coarse in (3, 4, 6):
                usable = [budget for budget in NEW_BUDGETS if budget < len(angles)]
                for record in bracketing_search(angles, target, usable, coarse):
                    new_rows.append(
                        {"profile": profile_id, "method": f"bracketing_search_coarse{coarse}", **record}
                    )
            characteristic_rows.append({"profile": profile_id, **scan_characteristics(profile)})
            relative = target - target.min()
            for index, (angle_value, energy_value) in enumerate(zip(angles, relative)):
                curve_rows.append(
                    {
                        "profile": profile_id,
                        "candidate_index": index,
                        "angle_rad": float(angle_value),
                        "target_relative_kcal_mol": float(energy_value),
                    }
                )
            if (number + 1) % 100 == 0:
                print(f"E023 processed {number + 1}/{len(profiles)} profiles", flush=True)

    control = pd.DataFrame(control_rows).set_index(["profile", "method", "budget"])
    joined = control.join(stored, rsuffix="_stored", how="left")
    differences = {
        metric: float(np.nanmax(np.abs(joined[metric] - joined[f"{metric}_stored"])))
        for metric in ("profile_mae", "barrier_abs_error", "minimum_regret", "profile_spearman")
    }
    index_agreement = float(
        np.mean(joined["selected_indices"].fillna("") == joined["selected_indices_stored"].fillna(""))
    )
    characteristics = pd.DataFrame(characteristic_rows)
    count_agreement = float(
        np.mean(
            characteristics.set_index("profile")["candidate_count"]
            == profiles.set_index("profile")["candidate_count"]
        )
    )
    passed = max(differences.values()) < 1e-5 and index_agreement == 1.0 and count_agreement == 1.0

    pd.DataFrame(new_rows).to_csv(output / "e023_prior_free_budgets.csv.gz", index=False)
    characteristics.to_csv(output / "e023_scan_characteristics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(output / "e023_dft_profiles.csv.gz", index=False)
    summary = {
        "experiment_id": "E023",
        "description": "Post-confirmatory raw-data reanalysis for the AID revision",
        "source_h5": str(source),
        "source_sha256": source_sha256,
        "revision": args.revision,
        "profiles": int(len(profiles)),
        "positive_control": {
            "methods": sorted(CONTROL_METHODS),
            "budgets": CONTROL_BUDGETS,
            "rows_compared": int(len(joined)),
            "max_abs_difference": differences,
            "selected_index_agreement": index_agreement,
            "candidate_count_agreement": count_agreement,
            "passed": passed,
        },
        "h5_attributes": unit_attributes,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "h5py": h5py.__version__,
        "seconds": time.perf_counter() - started,
    }
    (output / "e023_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["positive_control"], indent=2))
    if not passed:
        raise SystemExit("E023 positive control failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--profiles", required=True)
    parser.add_argument("--stored-acquisition", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--limit", type=int, default=0, help="smoke test on the first N profiles")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
