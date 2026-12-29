# OrbitalSolv-Net

Code for **OrbitalSolv-Net: 2D Orbital Priors and Cross-Solvent Supervision for Fluorophore Photophysics**.

The repository includes the complete OrbitalSolv-Net model, its integrated LiGhT encoder,
training and evaluation programs, 13 external baseline runners, four module controls,
and the experimental B1–B4 and 5%–100% learning-curve indices. No separate KPGT source
checkout is needed to run OrbitalSolv-Net. Pretrained weights are downloaded separately.

## Layout

- `orbitalsolv/model.py`: complete model, A0–A5 ablations, and four controls.
- `orbitalsolv/model_v2.py`: orbital anchors, solvent modulation, and EMA.
- `orbitalsolv/encoder.py`, `graph.py`, `backbone.py`: integrated molecular encoder and batching.
- `orbitalsolv/descriptors.py`, `huckel.py`, `rdkit_features/`: orbital, solvent, and standard descriptors.
- `orbitalsolv/electronic_priors.py`, `conformers.py`: controlled E0–E4 electronic-prior inputs, primary-$\pi$ rotor screening, and GFN2-xTB conformer parsing.
- `orbitalsolv/priors_and_losses.py`: calibration, scaling, paired sampling, and losses.
- `scripts/`: data preparation, training, checkpoint inference, and evaluation.
- `scripts/baselines/`: external baseline training and prediction.
- `scripts/priors/`: scaffold-disjoint Chemprop v2 TD-DFT surrogate and GFN2-xTB multi-conformer $\Phi$ runners.
- `splits/`: actual experimental indices, exclusion masks, identity hashes, and SHA-256 manifests.
- `tests/`: descriptor, model, optimizer-group, and split-integrity checks.

## Installation

Use Python 3.10 or later. Install compatible PyTorch and DGL builds for the target
CPU/CUDA environment, then install the project:

```bash
pip install -e ".[graph]"
```

For the tabular baselines (the runner explicitly selects the v2 checkpoint using
`ModelVersion.V2`; the tested TabPFN Python package is 10.2.0):

```bash
pip install -e ".[tabular]"
```

Chemprop and Uni-Mol can use separate environments:

```bash
pip install -e ".[chemprop]"
pip install -e ".[unimol]"
```

For reproducing canonical identity hashes, use RDKit 2026.09.2, the version recorded
in `splits/identity_audit.json`. Do not regenerate indices with a different
canonicalization version.

## Data and pretrained weights

1. Download the FluoDB archive from
   [FLAME/Figshare](https://doi.org/10.6084/m9.figshare.26317933).
   Place `{abs,emi,plqy}_{train,valid,test}.csv` under `data/raw/FluoDB/`.
2. B4 canonicalized xanthene and cyanine records and scaffold-decile membership
   are included in `splits/B4_external_families.npz`. They originate from
   [Fluor-Predictor](https://github.com/wenxiang-Song/fluor_pred), specifically
   `Dataset_Xanthene.csv` and `Dataset_Cyanine.csv` under `1_Data aggregation/`.
   The archive preserves the exact record order used in the experiments.
3. Obtain the ChEMBL29-pretrained `base.pth` checkpoint through
   [KPGT-Fluor](https://github.com/MolAstra/KPGT-Fluor) /
   [KPGT](https://github.com/lihan97/KPGT), and place it at
   `data/pretrained/base.pth`. Alternatively pass `--pretrained-path`.

Check integrity and prepare features:

```bash
python scripts/verify_integrity.py
python scripts/prepare_datasets.py --data-root ./data --workers 4
```

Preparation installs the supplied split archives under `data/splits/`, verifies
FluoDB row identities, and creates both FluoDB and B4 graph/feature caches.
For existing compatible caches, run only:

```bash
python scripts/install_splits.py --data-root ./data
```

The integrity check verifies file digests, all 2,602 sealed-dye identity hashes,
exclusion masks, zero sealed-dye overlap, disjoint B1/B2 dye groups, nested
5%–100% learning-curve subsets across absorption, emission, and quantum yield,
and all 45 fixed-budget 5% whole-scaffold repeated splits. Only identity hashes,
not sealed experimental labels, are included.

## Train OrbitalSolv-Net

```bash
python scripts/train_transformer.py --bench B1 --task emi --fold 0 --seed 42 --arch OrbitalSolv_v2_clean
```

For B1/B2 and within-family B4, run folds 0–4 with seeds 42–46, respectively.
Benchmarks are `B1`, `B2`, `B3`, `B4_xanthene`, and `B4_cyanine`;
tasks are `abs`, `emi`, and `plqy`. B3 uses seeds 42, 43, and 44 and
also exports predictions for both external B4 families.

For low-data B1 absorption, emission, and quantum yield, add `--train-frac 0.05`,
`0.10`, `0.25`, or `0.50` (and `--repeat 0`, `1`, or `2` for the three fixed-budget
5% whole-scaffold repeats); the full-data setting is `1.0`.
The trainer applies the corresponding training-step floors and EMA schedule.

For controlled E0–E4 electronic-prior comparisons under the unanchored `Concat` head,
first train the scaffold-disjoint Chemprop v2 TD-DFT surrogates on UVVisML and then
pass `--electronic-mode {E0,E1,E2,E3,E4}`:

```bash
python scripts/priors/train_tddft_surrogate.py --uvvisml-dir /path/to/uvvisml_wB97XD3 --data-root ./data
python scripts/train_transformer.py --bench B1 --task abs --fold 0 --seed 42 --arch KPGT_Fair_Concat --train-frac 0.05 --repeat 0 --electronic-mode E4 --surrogate-file runs/surrogates/b1_row_aligned_surrogate_ev.npz
```

For the rotatable donor–acceptor versus rigid-control GFN2-xTB multi-conformer $\Phi$ benchmark:

```bash
python scripts/priors/run_conformer_benchmark.py --data-root ./data --xtb-bin xtb
```

Each run writes `model.pt` (weights and fitted preprocessing parameters),
`predictions.npz`, and `result.json` under `runs/<benchmark>/`.
Use `--device cpu` for CPU execution or `--device cuda:0` for a GPU.
`--steps` overrides the experiment budget for debugging.

## Four module controls

Use the same training command, changing only `--arch`:

| Paper name | Architecture argument |
|---|---|
| Concat | `KPGT_Fair_Concat` |
| Concat+Pair | `KPGT_Fair_Concat_PairLoss` |
| Concat+LR | `KPGT_Fair_Concat_PairLoss_HeadLR18` |
| Concat+Mod | `Concat_ChannelRF_PairLoss` |

The A0–A5 ablation ladder is also available; list all architecture arguments with
`python scripts/train_transformer.py --help`.

## Thirteen external baselines

| Methods | Runner |
|---|---|
| RF, LightGBM, XGBoost, TabPFN v2 (4) | `scripts/baselines/run_tabular_suite.py` |
| Dual-GCN, Dual-GIN, AttentiveFP (3) | `scripts/baselines/run_dgl_gnns.py` |
| Chemprop v2 (1) | `scripts/baselines/run_chemprop_v2.py` |
| FLSF / FLAME (1) | `scripts/baselines/run_flame_suite.py` |
| UniMol-3D, UniMol-3D-LGBM (2) | `scripts/baselines/run_unimol_suite.py` |
| LiGhT-Scratch, KPGT-Fair (2) | `scripts/train_transformer.py` with `LiGhT_Scratch` or `KPGT_Fair` |

The non-Transformer suite runners train their methods across B1–B4 and write
prediction archives under `data/predictions/`. Set `ORBITALSOLV_DATA_ROOT`
to use another runtime data directory. The TabPFN, DGL, Chemprop, FLAME, and Uni-Mol
suite runners use a CUDA environment; the core Transformer runner also supports CPU.

Before running Uni-Mol, build conformers with:

```bash
python scripts/prepare_3d.py --data-root ./data
python scripts/baselines/run_unimol_suite.py
```

FLAME uses the official [FLAME implementation](https://github.com/ChemloverYuchen/FLAME).
Install its dependencies and set `FLAME_REPO_ROOT` to that checkout.
This is a baseline dependency, not a dependency of OrbitalSolv-Net.
TabPFN v2 and Uni-Mol additionally require their upstream model weights.

## Predict and evaluate

Input CSVs for inference contain `smiles` and `solvent` columns:

```bash
python scripts/predict.py --checkpoint runs/B1/emi_OrbitalSolv_v2_clean_f0_s42/model.pt --input pairs.csv --output predictions.csv
python scripts/evaluate_benchmarks.py --candidate runs/B1/emi_OrbitalSolv_v2_clean_f0_s42/predictions.npz
```

For baseline archives, select a method and, for cross-validation, a fold:

```bash
python scripts/evaluate_benchmarks.py --candidate data/predictions/B1_tabular_emi.npz --model RF --fold 0
python scripts/evaluate_benchmarks.py --candidate data/predictions/B3_tabular_emi.npz --model RF --seed 42
```

For B3-trained Transformer external predictions, add `--external-family cyanine`
(or `xanthene`) and `--unseen-only` to evaluate dyes absent from FluoDB.
For external baseline archives, use `--model` and `--unseen-only`.

Omitting `--seed` on a B3 baseline archive evaluates its stored three-seed ensemble.
Use `--is-plqy` for quantum-yield predictions. The evaluator reports MAE, RMSE,
R², dye-macro MAE, and same-dye solvent-shift metrics. The optional `--reference`
argument enables paired comparisons on aligned records.

## Checks and attribution

```bash
python -m unittest discover -s tests -v
```

Yilong Kang, Jie Yin, Lijuan Peng, Chunjiang Liu, Linjiang Chen, and Xiaolong Zhang.
Corresponding author: Chunjiang Liu (liucj@clas.ac.cn).

Project code is provided under the [MIT License](LICENSE).
Adapted encoder and descriptor code retains its upstream attribution and notices
in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the source-file headers.
Data-source attribution is given above. Citation metadata is in [CITATION.cff](CITATION.cff).
