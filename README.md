# OrbitalSolv-Net

Model code for **OrbitalSolv-Net: 2D Orbital Priors and Cross-Solvent Supervision for Fluorophore Photophysics**.

OrbitalSolv-Net combines 2D Hückel orbital descriptors, an orbital-energy anchor,
reference-centered solvent modulation, and cross-solvent paired losses with a
pretrained molecular encoder. It supports absorption, emission, and fluorescence
quantum yield (PLQY) prediction.

## Contents

```text
orbitalsolv/
  model_v2.py          Neural modules and OrbitalSolvNetV2
  descriptors.py      28D dye and 12D solvent descriptors
  huckel.py           2D Hückel calculations and conjugated-core utilities
  priors_and_losses.py Feature scaling, anchor calibration, sampling, and losses
  __init__.py         Public Python interface
tests/                Lightweight model and descriptor checks
```

## Installation

Python 3.10 or later:

```bash
pip install -e .
```

The molecular encoder and graph preprocessing are supplied separately by
[KPGT-Fluor](https://github.com/MolAstra/KPGT-Fluor). Install its dependencies and
load its pretrained encoder in your training or inference program. This repository
contains model components; datasets, trained weights, benchmark runners, and
plotting scripts are not bundled.

## Descriptors

```python
from orbitalsolv import dye_orbital_features, solvent_physics_features

orb28 = dye_orbital_features("CN(C)c1ccc(cc1)C=CC=O")
solv12 = solvent_physics_features("CCO")
```

Fit `fit_feature_scaler` on training rows and use `transform_orbital_features`
to obtain the 31D orbital input (28 standardized features and three missingness
indicators). Use `transform_solvent_features` for the 12D solvent input.
Calibrate the anchor with `fit_safe_orbital_anchor` and
`apply_safe_orbital_anchor`. Select reference-solvent vectors using
`fit_nonpolar_reference_solvent`, with training rows only.

## Model integration

The published configuration is `arch_mode="v2_clean"`. Supply:

- `encoder`: a compatible KPGT-Fluor encoder whose
  `forward_tune(graph, fp, md, sd)` returns shape `(batch, 3072)` after its
  predictor is replaced by the model;
- `predictor`: the four-layer readout sequence `Linear(3072, 256)`,
  `Dropout`, `GELU`, `Linear(256, 1)`;
- training-calibrated reference-solvent vectors of sizes 12 and 200, and
  the anchor mean `mean_e`.

The constructor takes ownership of the encoder and replaces its predictor.
Keep a reference to the original predictor before constructing the model.

```python
from orbitalsolv import OrbitalSolvNetV2

# encoder, predictor, and calibration values come from your setup.
model = OrbitalSolvNetV2(
    encoder=encoder,
    predictor=predictor,
    arch_mode="v2_clean",
    task_type="wavelength",  # use "plqy" for quantum yield
    mean_e=mean_e,
    solv12_ref=solv12_ref,
    sd200_ref=sd200_ref,
)
```

Call `forward_wavelength` for transition energy in eV, followed by
`energy_to_nm_torch` for wavelength in nm. The arguments are
`graph, fp, md, sd, orb_x, solv12, e_orb0, leverage_h, has_gap,`
`target_mean, target_scale`. The legacy `leverage_h` argument is unused in
`v2_clean`; supply a zero tensor matching `e_orb0`.

Call `forward_plqy` for quantum-yield outputs. Instantiate wavelength and
PLQY models separately. Losses, paired sampling, optimizer parameter groups,
and `ModelEMA` are available for integration into a training loop.
Save fitted scalers, anchor parameters, reference vectors, and target
normalization alongside trained weights.

## Checks

```bash
python -m unittest discover -s tests -v
```

## Authors and license

Yilong Kang, Jie Yin, Lijuan Peng, Chunjiang Liu, Linjiang Chen, and Xiaolong Zhang.
Corresponding author: Chunjiang Liu (liucj@clas.ac.cn).

Released under the [MIT License](LICENSE).
Citation metadata is in [CITATION.cff](CITATION.cff).
