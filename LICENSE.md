# Licence

Copyright (c) 2026 Henrik Klein Moberg and Anders Hellman.

Except for the files listed below, the code and data in this repository are
licensed under the Creative Commons Attribution 4.0 International License
(CC BY 4.0): <https://creativecommons.org/licenses/by/4.0/>.

## Files derived from THEMol

The following files contain values derived from the THEMol dataset, which is
licensed under the Creative Commons Attribution-NonCommercial 4.0 International
License. These files are therefore distributed under CC BY-NC 4.0:
<https://creativecommons.org/licenses/by-nc/4.0/>.

- `results/tables/confirmation_representative_curves.csv` and
  `results/tables_corrected/confirmation_representative_curves.csv`: DFT target
  energies of four representative confirmation profiles.
- `results/tables/confirmation_profile_characteristics.csv` and
  `results/tables_corrected/confirmation_profile_characteristics.csv`: target
  barriers and SMILES of the 1,000 confirmation profiles.
- `results/tables/confirmation_representative_profiles.csv` and
  `results/tables_corrected/confirmation_representative_profiles.csv`: SMILES of
  the four representative molecules.
- `results/tables_corrected/e023_dft_profiles.csv.gz`: per-angle DFT energies of
  the 1,000 confirmation profiles.
- `results/tables_corrected/e023_scan_characteristics.csv`: energy spans, energy
  steps and torsion atoms of the 1,000 confirmation scans.
- `results/tables_corrected/e024_shape_example_curves.csv`: DFT target energies
  of the two example profiles in Figure 3.
- `results/tables_corrected/e025_screening_barriers.csv`: DFT barriers of the
  3,000 profiles of shards 1 to 3.
- `results/tables_corrected/e025_functional_group_frequency.csv`,
  `results/tables_corrected/e025_functional_group_coverage.csv` and the group
  tables in `results/e025/`: frequencies of functional groups in THEMol.
- `results/e025/development_scans.csv.gz`: SMILES and number of scan angles of
  the first 4,000 eligible profiles of shard 0.

Attribution for these files: THEMol, ByteDance-Seed,
<https://huggingface.co/datasets/ByteDance-Seed/THEMol>, revision
`e029fa677b2638b29efa5930a1173d4e41abcab8`.

## Colour map

`src/deep_torsion_profile_selection/figures/palette.py` reimplements the
`cold_blooded` colour map of perfect-cmaps by M. Ulmestrand, which is released
under the MIT licence: <https://github.com/m-ulmestrand/perfect-cmaps>.
