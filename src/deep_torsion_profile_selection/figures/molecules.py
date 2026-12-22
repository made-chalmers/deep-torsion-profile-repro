"""Revision figures: dataset overview, shape agreement and the distance schematic.

Molecules are drawn with RDKit from the mapped THEMol SMILES. The four torsion
atoms are taken from the archived torsion indices (atom-map number = index + 1)
and highlighted only when they form a bonded chain in the parsed molecule, so a
drawing never shows a torsion that the source does not support.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image

from deep_torsion_profile_selection.figures.style import (
    AMBER,
    BLUE,
    BLUE_FILL,
    FAINT,
    INK,
    KCAL,
    LIGHT,
    MAIN_WIDTH,
    METHOD_COLORS,
    MID,
    NEUTRAL,
    STRATUM_COLORS,
    TEAL,
    label_panels,
)

CUTOFF = 0.36510628559673813
BOND_LABELS = {
    "C-C": "C–C",
    "C-N": "C–N",
    "C-O": "C–O",
    "other_central_bonds": "Other",
}
STRATA = ["<0.9", "0.9-0.95", "0.95-0.98", "0.98-0.99", ">=0.99"]
STRATUM_EDGES = [-1.01, 0.9, 0.95, 0.98, 0.99, 1.01]
STRATUM_LABELS = {
    "<0.9": "< 0.9",
    "0.9-0.95": "0.9–0.95",
    "0.95-0.98": "0.95–0.98",
    "0.98-0.99": "0.98–0.99",
    ">=0.99": "≥ 0.99",
}
SHAPE_THRESHOLD = 0.9


def torsion_chain(mapped_smiles: str, indices: list[int]) -> tuple[object, list[int]] | None:
    """Return the heavy-atom molecule and the drawn torsion atoms, if consistent."""
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(mapped_smiles)
    if molecule is None:
        return None
    by_map = {atom.GetAtomMapNum(): atom.GetIdx() for atom in molecule.GetAtoms()}
    try:
        chain = [by_map[index + 1] for index in indices]
    except KeyError:
        return None
    for first, second in zip(chain, chain[1:]):
        if molecule.GetBondBetweenAtoms(first, second) is None:
            return None
    for atom in molecule.GetAtoms():
        atom.SetIntProp("source_map", atom.GetAtomMapNum())
    heavy = Chem.RemoveHs(molecule)
    position = {
        atom.GetIntProp("source_map"): atom.GetIdx()
        for atom in heavy.GetAtoms()
        if atom.HasProp("source_map")
    }
    # The four atoms in torsion order; a torsion defined through a hydrogen
    # atom cannot be shown in a drawing without hydrogens.
    highlighted = [position[index + 1] for index in indices if index + 1 in position]
    if len(highlighted) != 4:
        return None
    for atom in heavy.GetAtoms():
        atom.SetAtomMapNum(0)
    return heavy, highlighted


def _number_positions(ink: np.ndarray, atoms: np.ndarray, others: np.ndarray, bond: float) -> list:
    """Free positions beside the four torsion atoms for the numbers 1 to 4."""
    half = int(0.27 * bond)
    # Summed-area table, so that the ink under any number is read directly.
    table = np.pad(ink.astype(float), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    placed: list[tuple[float, float]] = []
    for own, (x, y) in enumerate(atoms):
        neighbours = [*others, *np.delete(atoms, own, axis=0), *placed]
        best, best_cost = None, np.inf
        for radius in (0.62, 0.70, 0.80):
            for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
                u, v = x + radius * bond * np.cos(angle), y + radius * bond * np.sin(angle)
                left, right, top, bottom = int(u) - half, int(u) + half, int(v) - half, int(v) + half
                if left < 0 or top < 0 or right >= ink.shape[1] or bottom >= ink.shape[0]:
                    continue
                covered = (table[bottom, right] - table[top, right] - table[bottom, left]
                           + table[top, left]) / (2 * half) ** 2
                nearest = min(np.hypot(*(np.asarray(point) - (u, v))) for point in neighbours)
                # A number must be read as belonging to its own atom, not to a neighbour.
                cost = 20.0 * covered + 1.0 * radius - 1.5 * min(nearest / bond, 1.3)
                if cost < best_cost:
                    best, best_cost = (u, v), cost
        placed.append(best)
    return placed


def molecule_image(
    mapped_smiles: str, indices: list[int], size: int = 520
) -> tuple[np.ndarray, list[tuple[float, float]]] | None:
    """Drawing with the four torsion atoms circled, and positions for their numbers."""
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    parsed = torsion_chain(mapped_smiles, indices)
    if parsed is None:
        return None
    molecule, atoms = parsed
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(molecule)
    bonds = [
        molecule.GetBondBetweenAtoms(first, second).GetIdx()
        for first, second in zip(atoms, atoms[1:])
    ]
    drawer = rdMolDraw2D.MolDraw2DCairo(size, int(size * 0.72))
    options = drawer.drawOptions()
    options.clearBackground = False
    options.bondLineWidth = 2
    options.padding = 0.12
    options.minFontSize = 14
    # Equal circles centred on the atoms: the default ellipses enclose the whole
    # label, so that an NH group looks like two highlighted atoms.
    options.atomHighlightsAreCircles = True
    options.highlightRadius = 0.3
    colour = tuple(int(BLUE[i : i + 2], 16) / 255 for i in (1, 3, 5))
    light = tuple(0.35 + 0.65 * value for value in colour)
    drawer.DrawMolecule(
        molecule,
        highlightAtoms=atoms,
        highlightBonds=bonds,
        highlightAtomColors={atom: light for atom in atoms},
        highlightBondColors={bond: light for bond in bonds},
    )
    drawer.FinishDrawing()
    image = np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))
    points = np.array([[drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y]
                       for i in range(molecule.GetNumAtoms())])
    bond = float(np.median([np.hypot(*(points[b.GetBeginAtomIdx()] - points[b.GetEndAtomIdx()]))
                            for b in molecule.GetBonds()]))
    others = np.delete(points, atoms, axis=0)
    numbers = _number_positions(image[:, :, 3] > 0, points[atoms], others, bond)
    rows, columns = np.nonzero(image[:, :, 3] > 0)
    margin, room = 8, 0.3 * bond
    left = int(max(min(columns.min() - margin, *(u - room for u, _ in numbers)), 0))
    right = int(max(columns.max() + margin, *(u + room for u, _ in numbers)))
    top = int(max(min(rows.min() - margin, *(v - room for _, v in numbers)), 0))
    bottom = int(max(rows.max() + margin, *(v + room for _, v in numbers)))
    return image[top:bottom, left:right], [(u - left, v - top) for u, v in numbers]


def _show_image(axis: plt.Axes, drawing: tuple[np.ndarray, list] | None) -> None:
    """Show a molecule with its torsion atoms numbered along the torsion."""
    axis.set_axis_off()
    if drawing is not None:
        image, numbers = drawing
        axis.imshow(image, interpolation="lanczos")
        for number, (u, v) in zip("1234", numbers, strict=True):
            axis.text(u, v, number, ha="center", va="center", fontsize=6.2, fontweight="bold", color=INK)


def _characteristics(tables: Path) -> pd.DataFrame:
    chars = pd.read_csv(tables / "confirmation_profile_characteristics.csv")
    scan = pd.read_csv(tables / "e023_scan_characteristics.csv")
    return chars.merge(
        scan[["profile", "torsion_atom_indices", "dft_local_minima", "full_circle"]],
        on="profile",
        how="left",
    )


def _population_diagram(axis: plt.Axes) -> None:
    axis.set_axis_off()
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)

    def box(x, y, width, height, text, face=FAINT, edge=LIGHT, weight="normal"):
        axis.add_patch(
            FancyBboxPatch(
                (x, y), width, height, boxstyle="round,pad=0.006,rounding_size=0.015",
                facecolor=face, edgecolor=edge, linewidth=0.8,
            )
        )
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                  fontsize=6.6, color=INK, fontweight=weight, linespacing=1.25)

    box(0.0, 0.2, 0.185, 0.6,
        "THEMol torsion scans\n≈4.2 million profiles\nB3LYP-D3(BJ)/DZVP", weight="bold")
    # Four molecule-disjoint populations. The development population consists of
    # two blocks of 500; during development, block 2 was held out to assess a
    # correction learned from block 1, and both blocks train the final prior.
    populations = [
        ("Shard 0", "Development", "1,000 profiles\n(2 blocks of 500)",
         "learn correction, design method;\nblock 2 first held out"),
        ("Shard 1", "External\ntest", "1,000 profiles", "frozen\nmethod"),
        ("Shard 2", "Confirmation", "1,000 profiles", "evaluated with\nfrozen method"),
        ("Shard 3", "Distance\nvalidation", "1,000 profiles", "chemistry\ncutoff"),
    ]
    widths = [0.2, 0.16, 0.16, 0.16]
    gap, start = 0.02, 0.232
    axis.annotate("", xy=(start - 0.008, 0.55), xytext=(0.188, 0.55),
                  arrowprops={"arrowstyle": "-|>", "color": MID, "lw": 0.8,
                              "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    x = start
    for index, ((shard, name, count, role), width) in enumerate(zip(populations, widths, strict=True)):
        face = BLUE_FILL if index == 2 else "white"
        edge = BLUE if index == 2 else LIGHT
        axis.add_patch(
            FancyBboxPatch(
                (x, 0.34), width, 0.46, boxstyle="round,pad=0.006,rounding_size=0.015",
                facecolor=face, edgecolor=edge, linewidth=0.8,
            )
        )
        axis.text(x + width / 2, 0.66, name, ha="center", va="center", fontsize=6.5,
                  color=INK, fontweight="bold", linespacing=1.15)
        axis.text(x + width / 2, 0.43, count, ha="center", va="center",
                  fontsize=6.1 if index == 0 else 6.3, color=INK, linespacing=1.1)
        axis.text(x + width / 2, 0.9, shard, ha="center", va="center", fontsize=6.3, color=MID)
        axis.text(x + width / 2, 0.17, role, ha="center", va="center", fontsize=6.1,
                  color=MID, linespacing=1.15)
        x += width + gap
    axis.text((start + x - gap) / 2, -0.03,
              "No molecule occurs in more than one population; all geometries are given.",
              ha="center", va="bottom", fontsize=6.2, color=MID, style="italic")


def dataset_overview(tables: Path) -> plt.Figure:
    from rdkit import Chem

    chars = _characteristics(tables)
    curves = pd.read_csv(tables / "e023_dft_profiles.csv.gz")
    coverage = pd.read_csv(tables / "chemical_coverage_summary.csv")

    fig = plt.figure(figsize=(MAIN_WIDTH, 5.85), layout="constrained")
    outer = fig.add_gridspec(4, 1, height_ratios=[1.12, 1.42, 0.95, 2.35])
    diagram_axis = fig.add_subplot(outer[0])
    _population_diagram(diagram_axis)

    middle = outer[1].subgridspec(1, 3, width_ratios=[1.25, 1.0, 1.0])
    element_axis = fig.add_subplot(middle[0, 0])
    size_axis = fig.add_subplot(middle[0, 1])
    bond_axis = fig.add_subplot(middle[0, 2])

    counts: dict[str, int] = {}
    for smiles in chars["canonical_smiles"]:
        for symbol in {atom.GetSymbol() for atom in Chem.MolFromSmiles(smiles).GetAtoms()}:
            counts[symbol] = counts.get(symbol, 0) + 1
    order = ["N", "O", "S", "F", "Cl", "Br", "Si", "P", "B", "I"]
    fractions = [100.0 * counts.get(symbol, 0) / len(chars) for symbol in order]
    element_axis.bar(order, fractions, color=BLUE, width=0.7)
    for x, value in enumerate(fractions):
        element_axis.annotate(f"{value:.0f}" if value >= 1 else f"{value:.1f}",
                              (x, value), xytext=(0, 1.5), textcoords="offset points",
                              ha="center", va="bottom", fontsize=5.8, color=INK)
    element_axis.set_ylim(0, 100)
    element_axis.set_ylabel("Molecules (%)")
    element_axis.set_title("Elements besides C and H")
    element_axis.tick_params(axis="x", length=0)
    element_axis.grid(axis="y")

    bins = np.arange(4.5, 35.5, 1.0)
    size_axis.hist(chars["heavy_atom_count"], bins=bins, color=BLUE, edgecolor="white", linewidth=0.3)
    size_axis.set_xlabel("Heavy atoms per molecule")
    size_axis.set_ylabel("Profiles")
    size_axis.set_title("Molecular size")
    size_axis.grid(axis="y")

    bond = coverage[(coverage["record_type"] == "categorical_count")
                    & (coverage["feature"] == "central_bond_class")]
    positions = np.arange(len(BOND_LABELS))
    for offset, population, colour in ((-0.19, "development", NEUTRAL), (0.19, "confirmation", BLUE)):
        rows = bond[bond["population"] == population].set_index("level")["fraction"]
        main = [float(rows.get(key, 0.0)) for key in ("C-C", "C-N", "C-O")]
        values = [100.0 * value for value in (*main, 1.0 - sum(main))]
        bond_axis.bar(positions + offset, values, width=0.36, color=colour,
                      label=population.capitalize())
    bond_axis.set_xticks(positions, list(BOND_LABELS.values()))
    bond_axis.tick_params(axis="x", length=0)
    bond_axis.set_ylabel("Profiles (%)")
    bond_axis.set_title("Scanned bond")
    bond_axis.set_ylim(0, 60)
    bond_axis.grid(axis="y")
    bond_axis.legend(loc="upper right", fontsize=6.0, handlelength=1.0)

    group_axis = fig.add_subplot(outer[2])
    functional_groups(group_axis, tables)

    bottom = outer[3].subgridspec(2, 4, height_ratios=[1.35, 0.85])
    examples = _dataset_examples(chars)
    profile_axes, image_axes = [], []
    for column, (_, row) in enumerate(examples.iterrows()):
        image_axis = fig.add_subplot(bottom[0, column])
        image_axes.append(image_axis)
        indices = [int(value) for value in str(row["torsion_atom_indices"]).split(";")]
        _show_image(image_axis, molecule_image(row["molecule"], indices))
        profile_axis = fig.add_subplot(bottom[1, column], sharey=profile_axes[0] if profile_axes else None)
        curve = curves[curves["profile"] == row["profile"]].sort_values("angle_rad")
        degrees = np.degrees(curve["angle_rad"].to_numpy(float))
        profile_axis.plot(degrees, curve["target_relative_kcal_mol"], color=INK,
                          marker="o", markersize=2.4, linewidth=1.0)
        profile_axis.set_xticks([-180, -90, 0, 90, 180])
        profile_axis.set_xlim(-185, 185)
        profile_axis.set_xlabel("Torsion angle (°)")
        profile_axis.set_title(
            f"{BOND_LABELS[row['central_bond_class']]} bond, "
            f"{int(row['dft_local_minima'])} minim{'um' if row['dft_local_minima'] == 1 else 'a'}",
            fontsize=6.8, fontweight="normal",
        )
        profile_axis.grid(axis="y")
        if column == 0:
            profile_axis.set_ylabel(f"Energy ({KCAL})")
        else:
            profile_axis.tick_params(axis="y", labelleft=False)
        profile_axes.append(profile_axis)
    label_panels(fig, [(diagram_axis, "a"), (element_axis, "b"), (size_axis, "c"),
                       (bond_axis, "d"), (group_axis, "e"), (image_axes[0], "f")])
    return fig


def functional_groups(axis: plt.Axes, tables: Path, shown: int = 12) -> None:
    """The most frequent named functional groups of THEMol in three populations."""
    frequency = pd.read_csv(tables / "e025_functional_group_frequency.csv").head(shown)
    positions = np.arange(len(frequency))
    for offset, column, colour, label in (
        (-0.27, "themol_scan_fraction", INK, "All THEMol scans"),
        (0.0, "development_fraction", NEUTRAL, "Development"),
        (0.27, "test_fraction", BLUE, "Shards 1–3 (held out)"),
    ):
        axis.bar(positions + offset, 100.0 * frequency[column], width=0.25, color=colour, label=label)
    names = [str(name).replace("Carboxylic acid", "Carboxylic\nacid") for name in frequency["label"]]
    axis.set_xticks(positions, names, fontsize=6.3)
    axis.tick_params(axis="x", length=0)
    axis.set_xlim(-0.6, len(frequency) - 0.4)
    axis.set_ylabel("Scans (%)")
    axis.set_title("Functional groups")
    axis.grid(axis="y")
    axis.legend(loc="upper right", fontsize=6.0, handlelength=1.0, ncol=3)


def screening(tables: Path) -> plt.Figure:
    """Use of the transferred correction when many molecules are screened."""
    barriers = pd.read_csv(tables / "e025_screening_barriers.csv")
    barriers = barriers[barriers["population"].isin(["confirmation", "selective"])]
    decisions = pd.read_csv(tables / "e025_screening_decisions.csv")
    decisions = decisions[decisions["population"] == "pooled"]
    report = json.loads((tables / "e025_screening_report.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(MAIN_WIDTH, 2.55), layout="constrained",
                             width_ratios=[1.0, 1.05, 1.05])
    scatter_axis, correct_axis, cost_axis = axes

    limit = 45.0
    inside = barriers[(barriers["dft"] <= limit) & (barriers["learned_0"] <= limit)]
    scatter_axis.plot([0, limit], [0, limit], color=MID, linewidth=0.7, zorder=1)
    scatter_axis.scatter(inside["dft"], inside["learned_0"], s=3.0, color=BLUE, alpha=0.45,
                         linewidths=0, zorder=2, rasterized=True)
    scatter_axis.set_xlim(0, limit)
    scatter_axis.set_ylim(0, limit)
    scatter_axis.set_xlabel(f"DFT barrier ({KCAL})")
    scatter_axis.set_ylabel(f"Predicted barrier ({KCAL})")
    scatter_axis.set_title("No DFT calculation")
    scatter_axis.grid(True)

    series = (
        ("search_10", INK, "D", "Search, 10 DFT"),
        ("uma_triage", AMBER, "^", "UMA + targeted DFT"),
        ("learned_prior", BLUE, "o", "Learned prior, no DFT"),
        ("learned_triage", BLUE, "o", "Learned prior + targeted DFT"),
    )
    thresholds = sorted(decisions["threshold_kcal_mol"].unique())
    offsets = np.linspace(-0.27, 0.27, len(series))
    for (method, colour, marker, label), offset in zip(series, offsets, strict=True):
        rows = decisions[decisions["method"] == method].sort_values("threshold_kcal_mol")
        value = 100.0 * rows["correct"].to_numpy(float)
        error = np.vstack([value - 100.0 * rows["correct_low"], 100.0 * rows["correct_high"] - value])
        correct_axis.errorbar(np.arange(len(thresholds)) + offset, value, yerr=error, fmt=marker,
                              color=colour, markersize=4.0, elinewidth=0.9, capsize=1.6, capthick=0.8,
                              markerfacecolor="white" if method == "learned_prior" else colour,
                              markeredgewidth=0.9, label=label)
    correct_axis.set_xticks(np.arange(len(thresholds)), [f"{value:.0f}" for value in thresholds])
    correct_axis.set_xlabel(f"Threshold ({KCAL})")
    correct_axis.set_ylabel("Correct decisions (%)")
    correct_axis.set_title("Decision at a threshold")
    correct_axis.set_ylim(95.5, 100)
    correct_axis.grid(axis="y")

    library = np.logspace(2, 6, 200)
    triage = decisions[decisions["method"] == "learned_triage"]["mean_calculations"].max()
    zero = decisions[decisions["method"] == "uma_triage"]["mean_calculations"].max()
    training = report["development_cost"]["1000"]["reference_energies"]
    cost_axis.plot(library, 10.0 * library, color=INK, linewidth=1.3)
    cost_axis.plot(library, training + triage * library, color=BLUE, linewidth=1.5)
    cost_axis.plot(library, zero * library, color=AMBER, linewidth=1.3, linestyle=(0, (3, 1.5)))
    crossing = training / (10.0 - triage)
    cost_axis.plot(crossing, 10.0 * crossing, marker="o", markersize=4.2, color="white",
                   markeredgecolor=INK, markeredgewidth=0.9, zorder=5)
    cost_axis.set_xscale("log")
    cost_axis.set_yscale("log")
    cost_axis.set_xlim(1e2, 1e6)
    cost_axis.set_ylim(1e1, 2e7)
    cost_axis.set_xlabel("Molecules screened")
    cost_axis.set_ylabel("DFT calculations in total")
    cost_axis.set_title("Cost including training")
    cost_axis.grid(True)

    handles, labels = correct_axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=6.3)
    label_panels(fig, [(scatter_axis, "a"), (correct_axis, "b"), (cost_axis, "c")])
    return fig


def _dataset_examples(chars: pd.DataFrame) -> pd.DataFrame:
    """One typical full-circle profile per central-bond class.

    Within each class, among full 24-angle scans of molecules with 12--20 heavy
    atoms whose torsion is drawable, the profile whose energy span is closest to
    the class median is chosen, with ties broken by profile identifier.
    """
    chosen = []
    for bond in BOND_LABELS:
        pool = chars[
            (chars["central_bond_class"] == bond)
            & (chars["candidate_count"] == 24)
            & chars["full_circle"].astype(bool)
            & chars["heavy_atom_count"].between(12, 20)
        ].copy()
        median = pool["target_barrier_kcal_mol"].median()
        pool["distance"] = (pool["target_barrier_kcal_mol"] - median).abs()
        for _, row in pool.sort_values(["distance", "profile"]).iterrows():
            indices = [int(value) for value in str(row["torsion_atom_indices"]).split(";")]
            if torsion_chain(row["molecule"], indices) is not None:
                chosen.append(row)
                break
    return pd.DataFrame(chosen)


def _shape_strata(tables: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    acquisition = pd.read_csv(tables / "e006b_confirmation_sparse_acquisition.csv.gz")
    acquisition = acquisition[acquisition["method"].isin(["learned_active", "zero_shot_active"])]
    acquisition = acquisition.groupby(["method", "budget", "profile"], as_index=False)[
        ["profile_mae", "profile_spearman"]
    ].mean()
    uma = acquisition[(acquisition["method"] == "zero_shot_active") & (acquisition["budget"] == 0)]
    learned = acquisition[(acquisition["method"] == "learned_active") & (acquisition["budget"] == 0)]
    rho_uma = uma.set_index("profile")["profile_spearman"]
    rho_learned = learned.set_index("profile")["profile_spearman"]
    stratum = pd.cut(rho_uma, STRATUM_EDGES, labels=STRATA, right=False)
    active = acquisition[acquisition["method"] == "learned_active"].copy()
    active["stratum"] = active["profile"].map(stratum)
    return active, rho_uma, rho_learned


def shape_agreement(tables: Path) -> plt.Figure:
    active, rho_uma, rho_learned = _shape_strata(tables)
    curves = pd.read_csv(tables / "e024_shape_example_curves.csv")

    fig = plt.figure(figsize=(MAIN_WIDTH, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0])
    ecdf_axis = fig.add_subplot(grid[0, 0])
    stratum_axis = fig.add_subplot(grid[0, 1])
    example_axes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]

    for values, colour, label, linestyle in (
        (rho_uma, AMBER, "Uncorrected UMA", "-"),
        (rho_learned, BLUE, "Learned prior", (0, (3, 1.5))),
    ):
        ordered = np.sort(values.to_numpy(float))
        fraction = 100.0 * np.arange(1, len(ordered) + 1) / len(ordered)
        ecdf_axis.step(ordered, fraction, where="post", color=colour, linewidth=1.3,
                       linestyle=linestyle, label=label)
    ecdf_axis.axvline(SHAPE_THRESHOLD, color=MID, linewidth=0.6, linestyle=":")
    below_uma = 100.0 * float(np.mean(rho_uma < SHAPE_THRESHOLD))
    below_learned = 100.0 * float(np.mean(rho_learned < SHAPE_THRESHOLD))
    ecdf_axis.annotate(f"{below_uma:.1f}%", (SHAPE_THRESHOLD, below_uma), xytext=(-4, 6),
                       textcoords="offset points", ha="right", fontsize=6.2, color=AMBER)
    ecdf_axis.annotate(f"{below_learned:.1f}%", (SHAPE_THRESHOLD, below_learned), xytext=(5, 5),
                       textcoords="offset points", ha="left", fontsize=6.2, color=BLUE)
    ecdf_axis.set_xlim(0.6, 1.0)
    ecdf_axis.set_ylim(0, 100)
    ecdf_axis.set_xlabel("Rank correlation with DFT profile")
    ecdf_axis.set_ylabel("Profiles at or below (%)")
    ecdf_axis.set_title("Shape agreement before any label")
    ecdf_axis.grid(axis="y")
    ecdf_axis.legend(loc="upper left", fontsize=6.2)

    # The one reference scan whose covalent bonding changes between constrained
    # geometries is excluded from the strata (it is a defect of the reference,
    # not of the method, and alone would dominate the lowest group).
    scans = pd.read_csv(tables / "e023_scan_characteristics.csv")
    broken = set(scans.loc[scans["frames_with_bond_change"] > 0, "profile"])
    summary = active[~active["profile"].isin(broken)].groupby(["stratum", "budget"], observed=True).agg(
        mae=("profile_mae", "mean"), n=("profile", "size")
    ).reset_index()
    for stratum, colour in zip(STRATA, STRATUM_COLORS, strict=True):
        rows = summary[summary["stratum"] == stratum].sort_values("budget")
        stratum_axis.plot(rows["budget"], rows["mae"], color=colour, marker="o", markersize=3.4,
                          markeredgecolor="white", markeredgewidth=0.4, linewidth=1.3,
                          label=f"{STRATUM_LABELS[stratum]} (n = {int(rows['n'].iloc[0])})")
    stratum_axis.set_xticks([0, 1, 2, 4, 6])
    stratum_axis.set_xlabel("DFT labels per profile")
    stratum_axis.set_ylabel(f"Mean profile MAE ({KCAL})")
    stratum_axis.set_title("Proposed method, by UMA shape agreement")
    stratum_axis.set_ylim(0, 0.8)
    stratum_axis.grid(axis="y")
    stratum_axis.legend(title="Rank correlation", title_fontsize=6.2, fontsize=6.0,
                        loc="upper right", handlelength=1.2, ncol=2, columnspacing=0.8)

    roles = [
        ("median_learned_profile_mae", "Shape captured"),
        ("lowest_uma_rank_intact_scan", "Shape missed"),
    ]
    for axis, (role, title) in zip(example_axes, roles, strict=True):
        role_curves = curves[curves["role"] == role]
        learned = role_curves[role_curves["method"] == "learned_active"].sort_values("angle_rad")
        zero = role_curves[role_curves["method"] == "zero_shot_active"].sort_values("angle_rad")
        degrees = np.degrees(learned["angle_rad"].to_numpy(float))
        profile = learned["profile"].iloc[0]
        axis.plot(degrees, learned["target_relative_kcal_mol"], color=INK, linewidth=1.2,
                  marker="o", markersize=2.4, label="DFT reference")
        axis.plot(degrees, zero["prior_relative_kcal_mol"], color=AMBER, linewidth=1.1,
                  linestyle=(0, (3, 1.5)), label="Uncorrected UMA")
        axis.plot(degrees, learned["prior_relative_kcal_mol"], color=BLUE, linewidth=1.0,
                  linestyle=":", label="Learned prior")
        axis.plot(degrees, learned["posterior_relative_kcal_mol"], color=BLUE, linewidth=1.4,
                  label="Six-label reconstruction")
        chosen = learned[learned["selected"].astype(str) == "True"]
        axis.plot(np.degrees(chosen["angle_rad"].to_numpy(float)), chosen["target_relative_kcal_mol"],
                  linestyle="None", marker="o", markersize=4.4, markerfacecolor=BLUE,
                  markeredgecolor="white", markeredgewidth=0.6, label="Computed energies", zorder=4)
        axis.set_xticks([-180, -90, 0, 90, 180])
        axis.set_xlim(-185, 185)
        axis.set_xlabel("Torsion angle (°)")
        axis.set_title(f"{title}: rank correlation {rho_uma[profile]:.2f}")
        axis.grid(axis="y")
    example_axes[0].set_ylabel(f"Relative energy ({KCAL})")
    handles, labels = example_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=6.3)
    label_panels(fig, [(ecdf_axis, "a"), (stratum_axis, "b"), (example_axes[0], "c"),
                       (example_axes[1], "d")])
    return fig


def distance_schematic(axis: plt.Axes, example_axes: list[plt.Axes], tables: Path) -> None:
    """Schematic nearest-neighbour distance with two real example torsions."""
    rng = np.random.default_rng(7)
    centres = np.array([[0.30, 0.55], [0.55, 0.35], [0.62, 0.72], [0.38, 0.25]])
    points = np.vstack([centre + 0.07 * rng.standard_normal((9, 2)) for centre in centres])
    radius = 0.085
    for point in points:
        axis.add_patch(Circle(point, radius, facecolor=BLUE_FILL, edgecolor="none", zorder=1))
    axis.scatter(points[:, 0], points[:, 1], s=7, color=NEUTRAL, zorder=3, linewidths=0)
    near = np.array([0.47, 0.50])
    far = np.array([0.88, 0.22])
    for target, filled, label in ((near, True, "accepted"), (far, False, "rejected")):
        nearest = points[np.argmin(np.linalg.norm(points - target, axis=1))]
        axis.plot(*zip(target, nearest), color=INK, linewidth=0.8, zorder=4)
        axis.plot(*target, marker="*", markersize=9, color=BLUE,
                  markerfacecolor=BLUE if filled else "white", markeredgewidth=0.9, zorder=5)
        axis.annotate(label, target, xytext=(6, 4), textcoords="offset points", fontsize=6.4,
                      color=INK)
    axis.annotate("$d$", (near + points[np.argmin(np.linalg.norm(points - near, axis=1))]) / 2,
                  xytext=(-9, -2), textcoords="offset points", fontsize=7, color=INK)
    axis.annotate("$d$", (far + points[np.argmin(np.linalg.norm(points - far, axis=1))]) / 2,
                  xytext=(-2, -11), textcoords="offset points", fontsize=7, color=INK)
    axis.set_xlim(0.05, 1.0)
    axis.set_ylim(0.05, 0.95)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("Torsion descriptor (schematic projection)")
    axis.set_title("Distance to the nearest development torsion")
    axis.text(0.98, 0.98, "● development torsion\nshaded: within cutoff",
              transform=axis.transAxes, fontsize=6.0, color=MID, va="top", ha="right")

    chars = _characteristics(tables)
    quartiles = {
        "torsion_distance_Q1": ("Near: accepted", True),
        "torsion_distance_Q4": ("Far: rejected", False),
    }
    for example_axis, (quartile, (title, _)) in zip(example_axes, quartiles.items(), strict=True):
        pool = chars[
            (chars["torsion_descriptor_distance_quartile"] == quartile)
            & chars["heavy_atom_count"].between(12, 20)
        ].copy()
        median = pool["min_torsion_descriptor_distance"].median()
        pool["gap"] = (pool["min_torsion_descriptor_distance"] - median).abs()
        image, row = None, None
        for _, candidate in pool.sort_values(["gap", "profile"]).iterrows():
            indices = [int(value) for value in str(candidate["torsion_atom_indices"]).split(";")]
            image = molecule_image(candidate["molecule"], indices)
            if image is not None:
                row = candidate
                break
        _show_image(example_axis, image)
        sequence = str(row["torsion_element_sequence"]).replace("-", "–")
        example_axis.set_title(title, fontsize=7.2)
        example_axis.text(
            0.5, -0.04,
            f"torsion {sequence}\n$d$ = {row['min_torsion_descriptor_distance']:.2f} "
            f"({'≤' if row['min_torsion_descriptor_distance'] <= CUTOFF else '>'} cutoff {CUTOFF:.2f})",
            transform=example_axis.transAxes, ha="center", va="top", fontsize=6.3, color=INK,
        )
