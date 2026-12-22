# Changelog

## v0.6.0 (December 2026), second revision of the article

- **Functional groups (E025).** `analysis/functional_groups.py` identifies the
  functional groups of all 2,090,069 unique molecules in the THEMol torsion index
  with three definitions, compares them with the development set and the three
  held-out shards, and relates the errors to functional groups absent from
  development (Figure 1e and Supporting Information, Tables S21 and S22).
- **Screening (E025).** `analysis/transfer_screening.py` evaluates the learned
  prior when many molecules are screened against a barrier threshold, including
  the cost of the training energies (Figure 8 and Table S23).
- **Figures.** Figure 1 has a new panel with functional groups, Figure 8 is new,
  and the molecules in Figures 1 and 7 are drawn with the four torsion atoms
  circled and numbered.
- The method, all previously released result tables and the results reported from
  them are unchanged.

## v0.5.0 (December 2026), revised article

- **Correction of the spin input.** The original predictions passed a spin
  value of 0 to the UMA OMol task, which expects the spin multiplicity (1 for the
  closed-shell THEMol molecules). All UMA predictions were regenerated with
  UMA-S-1.2.1 for both spin inputs, and every evaluation was re-run with
  unchanged code (E024). The corrected derived tables are in
  `results/tables_corrected/`; the original ones remain in `results/tables/`.
  With the original spin input, the newer checkpoint changes the six-label
  confirmation profile MAE from 0.340 to 0.289 kcal/mol; the correct spin input
  lowers it to 0.118 kcal/mol. Applied to the corrected predictions, the
  pre-specified four-criterion decision rule is met for two criteria on the
  confirmation set, three on the external set and four on the accepted profiles
  of the fourth set (Supporting Information, Table S6).
- **Withdrawn screen.** The 32-profile screen with inexpensive input geometries
  (`o001/` in earlier releases) used the same spin input, and its input
  geometries are no longer available for regeneration; it was removed from the
  article and from this release.
- **New analyses.** Searches without a prior up to twelve labels and a census of
  conformational switches and bond changes in the archived scans (E023); an
  offset-invariant re-evaluation of all Gaussian-process methods (E022); a
  learning curve over 250--4,000 development profiles, selection by ensemble
  disagreement, indicators of unreliable reconstructions, a posterior check and
  a single-precision check (E024).
- **Figures and tables.** New and redesigned figures for the revised article,
  including RDKit molecule drawings; new Supporting Information tables. All
  figures are drawn in the cold-blooded palette (`figures/palette.py`, after
  M. Ulmestrand's perfect-cmaps, MIT licence); setting `FIGURE_PALETTE=classic`
  restores the previous colours.
- **Code.** The complete analysis package is now included.

## v0.4.2 (November 2026)

Reproduction package of the original submission.
