"""E025A: functional groups of THEMol and their coverage by the development set.

``census`` counts functional groups over every unique molecule of the THEMol
torsion index. ``summarize`` compares the development set with THEMol and with
the three test sets, and relates the errors to groups absent from development.

Usage:
    python -m deep_torsion_profile_selection.analysis.functional_groups census \
        --index torsion_dataset.csv --development development_molecules.txt \
        --output <directory> --workers 32
    python -m deep_torsion_profile_selection.analysis.functional_groups summarize \
        --census <directory> --predictions <E024 analyses directory> \
        --development development_molecules.txt --tables results/tables_corrected
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ("named", "core", "environment")
# Codes of the RDKit fragment catalogue. Ring systems, atom and hydrogen counts,
# sites of metabolism and strict subsets of another listed group are left out.
NAMED_GROUPS = {
    "fr_Ar_N": "Aromatic N",
    "fr_ether": "Ether",
    "fr_amide": "Amide",
    "fr_halogen": "Halide",
    "fr_aniline": "Aniline",
    "fr_ester": "Ester",
    "fr_ketone": "Ketone",
    "fr_aldehyde": "Aldehyde",
    "fr_COO": "Carboxylic acid",
    "fr_Al_OH": "Alcohol",
    "fr_Ar_OH": "Phenol",
    "fr_nitrile": "Nitrile",
    "fr_nitro": "Nitro",
    "fr_nitroso": "Nitroso",
    "fr_N_O": "Hydroxylamine",
    "fr_sulfonamd": "Sulfonamide",
    "fr_sulfone": "Sulfone",
    "fr_sulfide": "Thioether",
    "fr_SH": "Thiol",
    "fr_C_S": "Thiocarbonyl",
    "fr_urea": "Urea",
    "fr_alkyl_carbamate": "Carbamate",
    "fr_imide": "Imide",
    "fr_lactone": "Lactone",
    "fr_lactam": "beta-Lactam",
    "fr_amidine": "Amidine",
    "fr_guanido": "Guanidine",
    "fr_Imine": "Imine",
    "fr_oxime": "Oxime",
    "fr_hdrzine": "Hydrazine",
    "fr_hdrzone": "Hydrazone",
    "fr_azo": "Azo",
    "fr_azide": "Azide",
    "fr_diazo": "Diazo",
    "fr_isocyan": "Isocyanate",
    "fr_isothiocyan": "Isothiocyanate",
    "fr_thiocyan": "Thiocyanate",
    "fr_quatN": "Quaternary N",
    "fr_epoxide": "Epoxide",
    "fr_term_acetylene": "Terminal alkyne",
    "fr_phos_acid": "Phosphoric acid",
    "fr_phos_ester": "Phosphoric ester",
}
POPULATIONS = {"external": "Shard 1", "confirmation": "Shard 2", "selective": "Shard 3"}
METHODS = ("learned_active", "zero_shot_active")
METRICS = ("profile_mae", "barrier_abs_error")
COMMON_FRACTION = 0.001
BOOTSTRAP_REPEATS = 5000


def _ertl():
    from rdkit import RDConfig

    path = os.path.join(RDConfig.RDContribDir, "IFG")
    if path not in sys.path:
        sys.path.append(path)
    import ifg

    return ifg


def canonical_smiles(mapped: str) -> str | None:
    """Canonical SMILES without hydrogens, atom maps or stereochemistry."""
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(mapped)
    if molecule is None:
        return None
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    smiles = Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=False)
    # Parsing once more gives one aromaticity and ordering for equal molecules.
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else Chem.MolToSmiles(molecule, isomericSmiles=False)


def molecule_groups(smiles: str) -> dict[str, frozenset[str]] | None:
    """Sets of distinct functional groups of one molecule at the three levels."""
    from rdkit import Chem
    from rdkit.Chem import Fragments

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    named = frozenset(code for code in NAMED_GROUPS if getattr(Fragments, code)(molecule) > 0)
    found = _ertl().identify_functional_groups(molecule)
    return {
        "named": named,
        "core": frozenset(group.atoms for group in found),
        "environment": frozenset(group.type for group in found),
    }


def _quiet() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _canonical_chunk(chunk: list[str]) -> list[str | None]:
    _quiet()
    return [canonical_smiles(value) for value in chunk]


_REFERENCE: dict[str, dict[str, frozenset[str]]] = {}


def _set_reference(reference: dict[str, dict[str, frozenset[str]]]) -> None:
    _quiet()
    _REFERENCE.update(reference)


def _census_chunk(chunk: list[tuple[str, int]]) -> tuple[dict, Counter]:
    """Molecule and scan counts per group, and molecules covered by each reference."""
    counts = {level: {} for level in LEVELS}
    totals: Counter = Counter()
    for smiles, scans in chunk:
        groups = molecule_groups(smiles)
        if groups is None:
            totals["failed"] += 1
            continue
        totals["molecules"] += 1
        totals["scans"] += scans
        for level in LEVELS:
            table = counts[level]
            for group in groups[level]:
                molecules, all_scans = table.get(group, (0, 0))
                table[group] = (molecules + 1, all_scans + scans)
            if groups[level]:
                totals[f"{level}|with_group"] += 1
            for name, reference in _REFERENCE.items():
                if groups[level] <= reference[level]:
                    totals[f"{level}|{name}"] += 1
    return counts, totals


def _chunks(values: list, size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def read_molecules(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def group_union(mapped: list[str]) -> dict[str, frozenset[str]]:
    collected = {level: set() for level in LEVELS}
    for value in mapped:
        for level, groups in molecule_groups(canonical_smiles(value)).items():
            collected[level].update(groups)
    return {level: frozenset(groups) for level, groups in collected.items()}


def census(args: argparse.Namespace) -> None:
    import rdkit

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(args.index, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    index = pd.read_csv(args.index, usecols=["mapped_nonisomeric_smiles"])
    scans_per_string = index["mapped_nonisomeric_smiles"].value_counts()
    strings = scans_per_string.index.tolist()
    reference = {"development": group_union(read_molecules(Path(args.development)))}
    if args.pool:
        reference["pool"] = group_union(read_molecules(Path(args.pool)))

    context = get_context("spawn")
    with context.Pool(args.workers, initializer=_quiet) as pool:
        canonical = [
            value for part in pool.imap(_canonical_chunk, _chunks(strings, 2000)) for value in part
        ]
    table = pd.DataFrame({"smiles": canonical, "scans": scans_per_string.to_numpy()})
    unparsed = table["smiles"].isna()
    unique = table[~unparsed].groupby("smiles", sort=True)["scans"].sum()

    counts = {level: {} for level in LEVELS}
    totals: Counter = Counter()
    molecules = list(zip(unique.index.tolist(), unique.astype(int).tolist()))
    with context.Pool(args.workers, initializer=_set_reference, initargs=(reference,)) as pool:
        for part, part_totals in pool.imap_unordered(_census_chunk, _chunks(molecules, 2000)):
            totals.update(part_totals)
            for level in LEVELS:
                for group, (n_molecules, n_scans) in part[level].items():
                    known = counts[level].get(group, (0, 0))
                    counts[level][group] = (known[0] + n_molecules, known[1] + n_scans)
    for level in LEVELS:
        rows = pd.DataFrame(
            [(group, *value) for group, value in counts[level].items()],
            columns=["group", "molecules", "scans"],
        ).sort_values(["molecules", "group"], ascending=[False, True])
        for name in reference:
            rows[f"in_{name}"] = rows["group"].isin(reference[name][level])
        rows.to_csv(output / f"e025_themol_groups_{level}.csv.gz", index=False, compression="gzip")
    report = {
        "experiment_id": "E025A",
        "index_sha256": digest.hexdigest(),
        "index_bytes": Path(args.index).stat().st_size,
        "rdkit_version": rdkit.__version__,
        "scans_in_index": int(len(index)),
        "distinct_mapped_smiles": int(len(strings)),
        "unparsed_mapped_smiles": int(unparsed.sum()),
        "totals": {key: int(value) for key, value in sorted(totals.items())},
    }
    (output / "e025_census.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def coverage(counts: pd.Series, covered: set[str], molecules: int, all_covered: int, common: set[str]) -> dict:
    """Four coverage fractions for a population with ``counts`` molecules per group."""
    present = set(counts.index)
    shared = present & covered
    frequent = present & common
    return {
        "molecules": int(molecules),
        "distinct_groups": len(present),
        "distinct_covered": len(shared),
        "distinct_covered_fraction": len(shared) / len(present),
        "common_groups": len(frequent),
        "common_covered": len(frequent & covered),
        "common_covered_fraction": len(frequent & covered) / len(frequent),
        "occurrences": int(counts.sum()),
        "occurrence_covered_fraction": float(counts[list(shared)].sum() / counts.sum()),
        "molecules_all_covered": int(all_covered),
        "molecules_all_covered_fraction": all_covered / molecules,
    }


def _errors(profiles: pd.DataFrame, stratum: str, population: str) -> list[dict]:
    rng = np.random.default_rng(20261222)
    rows = []
    for budget, group in profiles.groupby("budget"):
        wide = {m: group[group["method"] == m].set_index("profile").sort_index() for m in METHODS}
        learned, zero = (wide[m] for m in METHODS)
        if not learned.index.equals(zero.index):
            raise ValueError("Methods cover different profiles")
        draws = rng.integers(0, len(learned), (BOOTSTRAP_REPEATS, len(learned)))
        for metric in METRICS:
            a, b = learned[metric].to_numpy(float), zero[metric].to_numpy(float)
            mean_a, mean_b = a[draws].mean(axis=1), b[draws].mean(axis=1)
            low, high = np.percentile(1.0 - mean_a / mean_b, [2.5, 97.5])
            mean_low, mean_high = np.percentile(mean_a, [2.5, 97.5])
            rows.append({
                "population": population, "stratum": stratum, "budget": int(budget), "metric": metric,
                "profiles": len(a), "learned_mean": a.mean(), "learned_low": mean_low,
                "learned_high": mean_high, "zero_shot_mean": b.mean(),
                "relative_reduction": 1.0 - a.mean() / b.mean(), "ci_low": low, "ci_high": high,
                "within_reference": float(np.mean(a <= (1.0 if metric == "profile_mae" else 0.5))),
            })
    return rows


def summarize(args: argparse.Namespace) -> None:
    _quiet()
    census_directory, predictions = Path(args.census), Path(args.predictions)
    tables = Path(args.tables)
    report = json.loads((census_directory / "e025_census.json").read_text())
    development_molecules = read_molecules(Path(args.development))
    development = [molecule_groups(canonical_smiles(value)) for value in development_molecules]
    covered = {level: set().union(*(groups[level] for groups in development)) for level in LEVELS}
    themol = {
        level: pd.read_csv(census_directory / f"e025_themol_groups_{level}.csv.gz", keep_default_na=False)
        for level in LEVELS
    }
    totals = report["totals"]
    common = {
        level: set(table.loc[table["molecules"] >= COMMON_FRACTION * totals["molecules"], "group"])
        for level, table in themol.items()
    }

    coverage_rows, frequency_rows, error_rows, profile_groups = [], [], [], []
    for level in LEVELS:
        counts = themol[level].set_index("group")["molecules"]
        coverage_rows.append({
            "level": level, "population": "themol",
            **coverage(counts, covered[level], totals["molecules"], totals[f"{level}|development"], common[level]),
        })
    pooled_profiles = []
    test_groups: dict[str, dict[str, frozenset[str]]] = {}
    for name in POPULATIONS:
        table = pd.read_csv(predictions / f"e024_{name}_predictions.csv.gz", usecols=["profile", "molecule"])
        molecules = table.drop_duplicates("profile").set_index("profile")["molecule"]
        groups = {profile: molecule_groups(canonical_smiles(value)) for profile, value in molecules.items()}
        test_groups.update(groups)
        for level in LEVELS:
            counts = pd.Series(Counter(g for value in groups.values() for g in value[level]))
            complete = sum(value[level] <= covered[level] for value in groups.values())
            coverage_rows.append({
                "level": level, "population": name,
                **coverage(counts, covered[level], len(groups), complete, common[level]),
            })
        seen = {profile: value["environment"] <= covered["environment"] for profile, value in groups.items()}
        profile_groups += [{"population": name, "profile": p, "all_groups_in_development": s} for p, s in seen.items()]
        errors = pd.read_csv(predictions / f"e024_{name}_registered_acquisition.csv.gz")
        errors = errors[errors["method"].isin(METHODS) & errors["budget"].isin([0, 2, 6])]
        errors = errors.groupby(["method", "budget", "profile"], as_index=False)[list(METRICS)].mean()
        errors["seen"] = errors["profile"].map(seen)
        errors["profile"] = name + ":" + errors["profile"]
        pooled_profiles.append(errors)
        for value, stratum in ((True, "all_groups_in_development"), (False, "group_absent_from_development")):
            error_rows += _errors(errors[errors["seen"] == value], stratum, name)
    pooled = pd.concat(pooled_profiles)
    for value, stratum in ((True, "all_groups_in_development"), (False, "group_absent_from_development")):
        error_rows += _errors(pooled[pooled["seen"] == value], stratum, "pooled")

    named = themol["named"].set_index("group")
    for code, label in NAMED_GROUPS.items():
        frequency_rows.append({
            "code": code, "label": label,
            "themol_fraction": float(named["molecules"].get(code, 0)) / totals["molecules"],
            # The populations are drawn from scans, so a molecule with many scans is
            # more likely to be drawn; the fraction of scans is the like-for-like value.
            "themol_scan_fraction": float(named["scans"].get(code, 0)) / totals["scans"],
            "development_fraction": float(np.mean([code in g["named"] for g in development])),
            "test_fraction": float(np.mean([code in g["named"] for g in test_groups.values()])),
        })
    frequency = pd.DataFrame(frequency_rows).sort_values("themol_scan_fraction", ascending=False)
    pd.DataFrame(coverage_rows).to_csv(tables / "e025_functional_group_coverage.csv", index=False)
    frequency.to_csv(tables / "e025_functional_group_frequency.csv", index=False)
    pd.DataFrame(error_rows).to_csv(tables / "e025_functional_group_errors.csv", index=False)
    pd.DataFrame(profile_groups).to_csv(tables / "e025_profile_functional_groups.csv", index=False)
    print("E025A tables written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("census")
    first.add_argument("--index", required=True)
    first.add_argument("--development", required=True)
    first.add_argument("--pool", help="optional larger development set, one mapped SMILES per line")
    first.add_argument("--output", required=True)
    first.add_argument("--workers", type=int, default=8)
    second = commands.add_parser("summarize")
    second.add_argument("--census", required=True)
    second.add_argument("--predictions", required=True)
    second.add_argument("--development", required=True)
    second.add_argument("--tables", required=True)
    args = parser.parse_args()
    (census if args.command == "census" else summarize)(args)


if __name__ == "__main__":
    main()
