"""Controlled electronic-prior feature assembly and standardization for E0-E4 comparisons.

Input widths into `concat_mlp` (given 256-dim `h_base` and 12-dim `solv12`):
  - E0: 268 = [h_base(256), solv12(12)]
  - E1: 270 = [h_base(256), pred_ev_z(1), pred_ev_miss(1), solv12(12)]
  - E2: 270 = [h_base(256), hk_gap_z(1), hk_gap_miss(1), solv12(12)]
  - E3: 299 = [h_base(256), orb_x(31), solv12(12)]
  - E4: 301 = [h_base(256), orb_x(31), solv12(12), pred_ev_z(1), pred_ev_miss(1)]

Missingness indicator convention: 1.0 = missing, 0.0 = observed.
Standardization: fit strictly on finite entries of the active training subset `P`; impute missing
entries with the training-subset mean (yielding standardized 0.0) and clip to [-8.0, 8.0].
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

E_MODES = ("E0", "E1", "E2", "E3", "E4")
EXPECTED_INPUT_DIMS = {
    "E0": 268,
    "E1": 270,
    "E2": 270,
    "E3": 299,
    "E4": 301,
}


def get_e0_e4_arch_spec(feature_mode: str, is_wl: bool = True) -> dict:
    """Configuration for matched E0-E4 Concat comparisons (anchor, modulation, and pair loss disabled)."""
    if feature_mode not in E_MODES:
        raise ValueError(f"Unknown electronic feature_mode: {feature_mode!r}")
    if not is_wl:
        raise ValueError("E0-E4 electronic-prior comparison is defined for wavelength tasks (abs/emi).")
    return {
        "feature_mode": feature_mode,
        "base_arch": "KPGT_Fair_Concat",
        "input_dim": EXPECTED_INPUT_DIMS[feature_mode],
        "load_pretrained": True,
        "use_anchor": False,
        "use_channel_rf": False,
        "pair_weight": 0.0,
        "n_aux_pairs": 0,
        "head_lr_mult": 1.8,
        "head_wd_mult": 0.5,
        "dropout": 0.08,
    }


def fit_scalar_scaler(arr_1d: np.ndarray, train_idx: np.ndarray, clip_val: float = 8.0) -> dict:
    """Fit mean and standard deviation strictly on finite entries of `arr_1d[train_idx]`."""
    x = np.asarray(arr_1d, dtype=np.float64).reshape(-1)
    tr = np.asarray(train_idx, dtype=np.int64)
    sub = x[tr]
    fin = np.isfinite(sub)
    if fin.any():
        mean = float(sub[fin].mean())
        std = float(sub[fin].std())
        if std <= 1e-8:
            std = 1.0
    else:
        mean = 0.0
        std = 1.0
    return {
        "mean": mean,
        "std": std,
        "clip": float(clip_val),
        "n_train": int(len(tr)),
        "n_train_finite": int(fin.sum()),
        "n_train_missing": int((~fin).sum()),
    }


def transform_scalar_with_missing(arr_1d: np.ndarray, scaler: dict) -> np.ndarray:
    """Return `[N, 2]` float32 array `[z_clipped, miss_flag]`, where `miss_flag = 1.0` iff non-finite."""
    x = np.asarray(arr_1d, dtype=np.float64).reshape(-1)
    mean = float(scaler["mean"])
    std = float(scaler["std"])
    clip_val = float(scaler.get("clip", 8.0))

    finite = np.isfinite(x)
    miss = (~finite).astype(np.float32)
    imputed = np.where(finite, x, mean)
    z = np.where(finite, (imputed - mean) / std, 0.0)
    z = np.clip(z, -clip_val, clip_val).astype(np.float32)
    return np.stack([z, miss], axis=1)


def assemble_concat_input(
    feature_mode: str,
    h_base: torch.Tensor,
    solv12: torch.Tensor,
    orb_x: torch.Tensor | None = None,
    hk_gap_2d: torch.Tensor | None = None,
    pred_ev_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble exact `concat_mlp` input tensor for `E0..E4` with width assertions."""
    if feature_mode not in E_MODES:
        raise ValueError(f"Unknown feature_mode: {feature_mode!r}")
    assert h_base.shape[-1] == 256, f"Expected h_base dim 256, got {h_base.shape[-1]}"
    assert solv12.shape[-1] == 12, f"Expected solv12 dim 12, got {solv12.shape[-1]}"

    if feature_mode == "E0":
        out = torch.cat([h_base, solv12], dim=-1)
    elif feature_mode == "E1":
        assert pred_ev_2d is not None and pred_ev_2d.shape[-1] == 2
        out = torch.cat([h_base, pred_ev_2d, solv12], dim=-1)
    elif feature_mode == "E2":
        assert hk_gap_2d is not None and hk_gap_2d.shape[-1] == 2
        out = torch.cat([h_base, hk_gap_2d, solv12], dim=-1)
    elif feature_mode == "E3":
        assert orb_x is not None and orb_x.shape[-1] == 31
        out = torch.cat([h_base, orb_x, solv12], dim=-1)
    elif feature_mode == "E4":
        assert orb_x is not None and orb_x.shape[-1] == 31
        assert pred_ev_2d is not None and pred_ev_2d.shape[-1] == 2
        out = torch.cat([h_base, orb_x, solv12, pred_ev_2d], dim=-1)
    else:
        raise ValueError(feature_mode)

    expected = EXPECTED_INPUT_DIMS[feature_mode]
    assert out.shape[-1] == expected, f"{feature_mode}: expected width {expected}, got {out.shape[-1]}"
    return out


def build_concat_mlp(input_dim: int, dropout: float = 0.08) -> nn.Sequential:
    """Zero-initialized 2-layer LayerNorm-GELU residual MLP readout."""
    mlp = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(256, 1),
    )
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    return mlp
