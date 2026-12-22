# Torsional Energy Profiles from an Atomistic Foundation Model Corrected by a Few Targeted Calculations

Reproduction package for the article and Supporting Information "Torsional
Energy Profiles from an Atomistic Foundation Model Corrected by a Few Targeted
Calculations" by Henrik Klein Moberg and Anders Hellman (Chalmers University of
Technology), submitted to Advanced Intelligent Discovery (earlier title:
"Few-Shot Active Correction of Atomistic Foundation Models for Torsional Energy
Profiles").

## Correction in this release

Releases up to v0.4.2 accompanied the original submission. Its UMA predictions
were generated with the spin input of the OMol task set to 0 instead of the spin
multiplicity of 1 that describes the closed-shell THEMol molecules. Release
v0.5.0 accompanies the revised article, for which every UMA prediction was
regenerated with UMA-S-1.2.1, once with the original and once with the correct
spin input, and every evaluation was re-run with unchanged code (experiment
E024). Release v0.6.0 accompanies the second revision and adds the analyses of
functional groups and of screening (E025); it changes no earlier result. With the correct input, six targeted DFT energies reconstruct the 1,000
confirmation profiles with a mean profile MAE of 0.118 kcal/mol and a mean
barrier error of 0.039 kcal/mol, compared with 0.340 and 0.152 kcal/mol in the
original submission. The comparison of the three sets of predictions and the
pre-specified decision criteria for both are given in Tables S5 and S6 of the
Supporting Information and in `results/tables_corrected/e024_attribution_*.csv`.
See `CHANGELOG.md` for all changes.

## Contents

- `reproduce.py` regenerates the figures in `results/figures/` and the LaTeX
  tables of the Supporting Information in `paper/tables/` from the corrected
  derived tables; with `--attribution`, it also recomputes the comparison of
  the original and the corrected predictions.
- `results/tables_corrected/` holds the derived tables of the revised article
  (spin multiplicity 1): profile-level metrics for all methods and budgets,
  paired effects, summaries, the searches without a prior (E023), the scan
  census, the offset-invariant re-evaluation (E022), the learning curve,
  committee-based selection, unreliability indicators and the posterior check
  (E024), and the functional-group and screening analyses (E025).
- `results/tables/` holds the derived tables of the original submission (spin
  input 0), unchanged from v0.4.2 except for the added acquisition tables of the
  external and fourth sets, which the comparison requires.
- `results/e024/` holds the profile-level results regenerated with spin inputs
  0 and 1 for the external, confirmation and fourth sets, the run records
  (spin input, input and output hashes, package versions) and the
  single-precision check (E024C). In `inputs_sha256.txt`, the cluster paths of
  the input files are reduced to file names, so that this file alone no longer
  matches its entry in `outputs.sha256`.
- `results/e025/` holds the counts of functional groups in all THEMol torsion
  scans with their run record, and the number of scan angles of the development
  profiles, from which the training cost in the screening analysis follows. The
  hash of `functional_groups.py` in `inputs_sha256.txt` is that of the version
  used for the counts; only the summary of the counts was extended afterwards. As
  above, the paths in this file are reduced to file names.
- `src/deep_torsion_profile_selection/` contains the complete analysis code:
  the representation, residual ensemble, periodic Gaussian-process update and
  extrema-weighted acquisition, the evaluation protocol, the regeneration of the
  UMA predictions (`analysis/revision_uma_extraction.py`), the revision analyses
  (`analysis/revision_uma_analyses.py`, `analysis/raw_reanalysis.py`,
  `analysis/revision_attribution.py`, `analysis/precision_check.py`), the
  analyses of the second revision (`analysis/functional_groups.py`,
  `analysis/transfer_screening.py`) and the figure and table code.
- `configs/experiments/` contains the frozen configurations of the external,
  confirmation and fourth-set evaluations and of E022--E024.

## Reproducing the results

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

Use Python 3.11. With the pinned package versions, the regenerated tables are
identical to those in the Supporting Information. The figures, including the
molecule drawings made with RDKit, are regenerated from the same tables.

Regenerating the UMA predictions themselves requires the raw THEMol HDF5 shards
at the revision given below, the UMA-S-1.2.1 checkpoint
(`uma-s-1p2p1.pt`, SHA-256
`b2673b85037b075674c25f55c34ffe1ff1e15db924be977b10a184765df0d5ce`) with
fairchem-core 2.21.0, PyTorch, h5py and scikit-learn; the raw files and the UMA
embedding caches are not redistributed. The OMol task must receive the total
charge and a spin multiplicity of 1 for these molecules.

## Licence

The code and our results are licensed under CC BY 4.0. Tables that contain
values derived from THEMol, which is licensed under CC BY-NC 4.0, are
distributed under that licence. See `LICENSE.md` for the list of files and the
attribution.

## Data source

THEMol, ByteDance-Seed, available on Hugging Face at
<https://huggingface.co/datasets/ByteDance-Seed/THEMol>, used at revision
`e029fa677b2638b29efa5930a1173d4e41abcab8`.

## Citation

Please cite the article and this archive. All versions of the archive are
collected under <https://doi.org/10.5281/zenodo.22082932>.
