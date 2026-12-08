"""Leakage-free 28D Eigen-Orbital Ridge Prior with Statistical Leverage, Reference Solvent Calibration, and Losses.

Key upgrades over `losses_and_sampling.py`:
1. `fit_leverage_orbital_prior`:
   - Aggregates training split `P` by unique `molecule_id` (dye-equal intrinsic transition energy, removing
     multi-solvent frequency bias).
   - Fits a 5-fold group-cross-validated Ridge prior over all 28 Hückel/ICT/BLA descriptors (resolving
     scaffold-family offsets between BODIPY, cyanine, coumarin, xanthene, and polyene cores that 1D `hk_gap` misses).
   - Computes exact statistical leverage `h(d) = (1/D) * u(d)^T (U^T U / N + lambda/N I)^(-1) u(d)` strictly from `P`,
     eliminating all hand-picked OOD magic constants (`1.5, 1.75, 1.10`).
2. `fit_nonpolar_reference_solvent`:
   - Identifies aprotic nonpolar reference solvent vector `(solv12_ref, sd200_ref)` strictly from training split `P`
     so reaction-field solvation shifts satisfy `Delta E_solv(d, s_ref) == 0` identically.
"""
from __future__ import annotations

import numpy as np

EV_CONST = 1239.84193
E_FLOOR_DEFAULT = 0.65


def fit_feature_scaler(arr: np.ndarray, train_idx: np.ndarray, clip_val: float = 8.0) -> dict:
    """Fit column-wise mean/std strictly on finite entries of `arr[train_idx]`."""
    sub = np.asarray(arr[train_idx], dtype=np.float64)
    d_dim = sub.shape[1]
    means = np.zeros(d_dim, dtype=np.float64)
    stds = np.ones(d_dim, dtype=np.float64)
    for j in range(d_dim):
        col = sub[:, j]
        fin = np.isfinite(col)
        if fin.any():
            means[j] = float(col[fin].mean())
            s = float(col[fin].std())
            stds[j] = s if s > 1e-8 else 1.0
    return {"means": means.tolist(), "stds": stds.tolist(), "clip": float(clip_val)}


def transform_orbital_features(orb28: np.ndarray, scaler: dict) -> np.ndarray:
    """Standardize 28-dim orbital array and append 3 structural missingness indicators -> 31 dims."""
    x = np.asarray(orb28, dtype=np.float64)
    means = np.asarray(scaler["means"], dtype=np.float64)
    stds = np.asarray(scaler["stds"], dtype=np.float64)
    clip_val = float(scaler.get("clip", 8.0))

    miss_gap = (~np.isfinite(x[:, 0:1])).astype(np.float32)
    miss_gap2 = (~np.isfinite(x[:, 3:4])).astype(np.float32)
    miss_sub = (~np.isfinite(x[:, 4:5])).astype(np.float32)

    z = (np.where(np.isfinite(x), x, means) - means) / stds
    z = np.clip(z, -clip_val, clip_val).astype(np.float32)
    return np.concatenate([z, miss_gap, miss_gap2, miss_sub], axis=1)


def transform_solvent_features(solv12: np.ndarray, scaler: dict) -> np.ndarray:
    """Standardize 12-dim explicit solvent physics features."""
    x = np.asarray(solv12, dtype=np.float64)
    means = np.asarray(scaler["means"], dtype=np.float64)
    stds = np.asarray(scaler["stds"], dtype=np.float64)
    clip_val = float(scaler.get("clip", 8.0))
    z = (np.where(np.isfinite(x), x, means) - means) / stds
    return np.clip(z, -clip_val, clip_val).astype(np.float32)


def _soft_saturate_z(z: np.ndarray, n_sigma: float = 3.0) -> np.ndarray:
    """C1-smooth tanh tail compression on standardized z-scores outside [-n_sigma, +n_sigma]."""
    abs_z = np.abs(z)
    tail_scale = 2.0
    excess = np.maximum(0.0, abs_z - n_sigma)
    sat = np.where(abs_z <= n_sigma, abs_z, n_sigma + tail_scale * np.tanh(excess / tail_scale))
    return np.sign(z) * sat


def _design_matrix_from_orb28(orb28: np.ndarray, means: np.ndarray, stds: np.ndarray, n_sigma: float = 3.0) -> np.ndarray:
    """Build smooth standardized 30-dim orbital design matrix (28 z-features + 2 sub-gap indicators)."""
    x = np.asarray(orb28, dtype=np.float64)
    miss_gap2 = (~np.isfinite(x[:, 3:4])).astype(np.float64)
    miss_sub = (~np.isfinite(x[:, 4:5])).astype(np.float64)
    z = (np.where(np.isfinite(x), x, means) - means) / stds
    z_sat = _soft_saturate_z(z, n_sigma=n_sigma)
    # Include mild quadratic terms on primary gap & HOMO/LUMO for curvature (3 dims) -> 33 dims total
    quad = _soft_saturate_z(z_sat[:, :3] ** 2 - 1.0, n_sigma=n_sigma)
    return np.concatenate([z_sat, quad, miss_gap2, miss_sub], axis=1)


def fit_leverage_orbital_prior(
    orb28: np.ndarray,
    y_nm: np.ndarray,
    mol_ids: np.ndarray,
    train_idx: np.ndarray,
    n_sigma: float = 3.0,
) -> dict:
    """Fit dye-equal 28D Eigen-Orbital Ridge Prior & Statistical Leverage strictly on training split `P`."""
    tr = np.asarray(train_idx, dtype=np.int64)
    y_tr = np.asarray(y_nm[tr], dtype=np.float64)
    valid = np.isfinite(y_tr) & (y_tr > 50.0)
    tr_v = tr[valid]
    e_tr_rows = EV_CONST / np.asarray(y_nm[tr_v], dtype=np.float64)
    mean_e_row = float(e_tr_rows.mean())

    # Aggregate to unique training dyes (dye-equal weighting for intrinsic solute energy!)
    m_tr = np.asarray(mol_ids[tr_v], dtype=np.int64)
    uniq_m, first_pos, inv = np.unique(m_tr, return_index=True, return_inverse=True)
    dye_e = np.bincount(inv, e_tr_rows) / np.maximum(1, np.bincount(inv))
    dye_orb = np.asarray(orb28[tr_v[first_pos]], dtype=np.float64)
    mean_e = float(dye_e.mean())

    has_gap = np.isfinite(dye_orb[:, 0])
    fit_m = np.flatnonzero(has_gap)
    orb_fit = dye_orb[fit_m]
    e_fit = dye_e[fit_m]
    n_dyes = len(fit_m)

    # Column-wise standardization on unique conjugated training dyes
    d_raw = orb_fit.shape[1]
    means = np.zeros(d_raw, dtype=np.float64)
    stds = np.ones(d_raw, dtype=np.float64)
    for j in range(d_raw):
        col = orb_fit[:, j]
        fin = np.isfinite(col)
        if fin.any():
            means[j] = float(col[fin].mean())
            s = float(col[fin].std())
            stds[j] = s if s > 1e-8 else 1.0

    U = _design_matrix_from_orb28(orb_fit, means, stds, n_sigma=n_sigma)
    n_feat = U.shape[1]
    y_centered = e_fit - float(e_fit.mean())
    intercept = float(e_fit.mean())

    # Deterministic 5-fold CV over unique dyes (stratified by hk_gap deciles to mimic scaffold/spectral shifts)
    order = np.argsort(orb_fit[:, 0])
    folds = np.zeros(n_dyes, dtype=np.int64)
    folds[order] = np.arange(n_dyes) % 5

    alphas = np.logspace(0.0, 4.5, 30)
    best_alpha = float(alphas[10])
    best_mse = 1e18
    best_oof = np.zeros_like(y_centered)

    eye = np.eye(n_feat, dtype=np.float64)
    for alpha in alphas:
        oof = np.zeros_like(y_centered)
        for k in range(5):
            va = folds == k
            tr_k = ~va
            A = U[tr_k].T @ U[tr_k] + alpha * eye
            b_vec = U[tr_k].T @ y_centered[tr_k]
            w_k = np.linalg.solve(A, b_vec)
            oof[va] = U[va] @ w_k
        mse = float(np.mean((y_centered - oof) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_oof = oof.copy()

    # Refit on all unique conjugated training dyes using CV-selected regularization
    gram = (U.T @ U + best_alpha * eye) / float(max(1, n_dyes))
    gram_inv = np.linalg.inv(gram + 1e-6 * eye)
    w_full = np.linalg.solve(U.T @ U + best_alpha * eye, U.T @ y_centered)

    var_tot = max(1e-6, float(np.var(e_fit)))
    r2_oof = max(0.0, 1.0 - best_mse / var_tot)
    # Calibrated initial trust blending OOF R^2 and Ridge OOF slope (typically ~0.78-0.82 when OOF R^2 ~ 0.65)
    cov_oof = float(np.mean(y_centered * best_oof))
    var_oof = max(1e-8, float(np.mean(best_oof ** 2)))
    slope_oof = float(np.clip(cov_oof / var_oof, 0.15, 0.95))
    alpha_eb = float(np.clip(0.5 * (r2_oof + slope_oof), 0.25, 0.85))

    return {
        "means": means.tolist(),
        "stds": stds.tolist(),
        "n_sigma": float(n_sigma),
        "weights": w_full.tolist(),
        "intercept": intercept,
        "mean_e": mean_e,
        "mean_e_row": mean_e_row,
        "ridge_alpha": best_alpha,
        "oof_mse": best_mse,
        "oof_rmse_ev": float(np.sqrt(best_mse)),
        "oof_r2": r2_oof,
        "alpha_eb": alpha_eb,
        "gram_inv": gram_inv.tolist(),
        "n_unique_dyes": int(n_dyes),
    }


def apply_leverage_orbital_prior(orb28: np.ndarray, meta: dict):
    """Evaluate 28D Ridge orbital prior `e_orb0` (eV), statistical leverage `h`, and `has_gap` mask."""
    x = np.asarray(orb28, dtype=np.float64)
    has_gap = np.isfinite(x[:, 0])
    means = np.asarray(meta["means"], dtype=np.float64)
    stds = np.asarray(meta["stds"], dtype=np.float64)
    w = np.asarray(meta["weights"], dtype=np.float64)
    gram_inv = np.asarray(meta["gram_inv"], dtype=np.float64)

    U = _design_matrix_from_orb28(x, means, stds, n_sigma=float(meta["n_sigma"]))
    pred = float(meta["intercept"]) + U @ w
    e_orb0 = np.where(has_gap, pred, float(meta["mean_e"]))

    # Statistical leverage h(d) = (1 / D) * u^T gram_inv u >= 0 (in-distribution mean ~ 1.0; OOD >> 1.0)
    quad = np.einsum("bi,ij,bj->b", U, gram_inv, U) / float(U.shape[1])
    leverage = np.where(has_gap, np.maximum(0.0, quad), 100.0)
    return e_orb0.astype(np.float32), leverage.astype(np.float32), has_gap.astype(np.float32)


def compute_step0_anchor_numpy(e_orb0: np.ndarray, leverage_h: np.ndarray, has_gap: np.ndarray, mean_e: float, alpha_eb: float) -> np.ndarray:
    """Exact analytical match to PrecisionOrbitalAnchor forward at initialization (step 0)."""
    import math
    alpha_init = float(min(max(alpha_eb, 0.15), 0.92))
    log_nsr_init = math.log((1.0 - alpha_init) / alpha_init)
    nsr_base = math.log1p(math.exp(log_nsr_init)) + 1e-4
    kappa_init = math.log1p(math.exp(-0.5))
    excess = np.maximum(0.0, leverage_h.astype(np.float64) - 1.0)
    alpha = has_gap.astype(np.float64) / (1.0 + nsr_base * (1.0 + kappa_init * excess))
    return (mean_e + alpha * (e_orb0.astype(np.float64) - mean_e)).astype(np.float32)


def fit_nonpolar_reference_solvent(solv12_trans: np.ndarray, sd200: np.ndarray, solv12_raw: np.ndarray, train_idx: np.ndarray):
    """Determine empirical aprotic low-polarity reference solvent vectors strictly from `train_idx`."""
    tr = np.asarray(train_idx, dtype=np.int64)
    raw_tr = np.asarray(solv12_raw[tr], dtype=np.float64)
    # Aprotic: HBD == 0 (col 0) and protic_density == 0 (col 2); rank by lowest polarity (TPSA/MW col 3 + q_span col 8)
    aprotic = (raw_tr[:, 0] <= 1e-6) & (raw_tr[:, 2] <= 1e-6)
    cand = tr[aprotic] if aprotic.any() else tr
    pol_score = np.asarray(solv12_raw[cand, 3], dtype=np.float64) + 0.5 * np.asarray(solv12_raw[cand, 8], dtype=np.float64)
    cutoff = np.quantile(pol_score, 0.15)
    low_pol = cand[pol_score <= cutoff]
    if len(low_pol) == 0:
        low_pol = cand
    s12_ref = np.mean(solv12_trans[low_pol], axis=0).astype(np.float32)
    sd_ref = np.mean(sd200[low_pol], axis=0).astype(np.float32)
    return s12_ref, sd_ref


# Re-export legacy 1D safe anchor & exact v3 schedules/losses so v1 vs v2 uses 100% identical training mechanics
def soft_saturate_gap(gap, mu_g, sigma_g, n_sigma=2.5):
    g = np.asarray(gap, dtype=np.float64)
    thresh = max(1e-6, n_sigma * sigma_g)
    tail_w = max(1e-6, 1.5 * sigma_g)
    d = g - mu_g
    abs_d = np.abs(d)
    excess = np.maximum(0.0, abs_d - thresh)
    sat_abs = np.where(abs_d <= thresh, abs_d, thresh + tail_w * np.tanh(excess / tail_w))
    return mu_g + np.sign(d) * sat_abs


def fit_safe_orbital_anchor(orb28, y_nm, train_idx, n_sigma=3.0):
    tr = np.asarray(train_idx, dtype=np.int64)
    y_tr = np.asarray(y_nm[tr], dtype=np.float64)
    valid_y = np.isfinite(y_tr) & (y_tr > 50.0)
    tr_valid = tr[valid_y]
    e_tr = EV_CONST / np.asarray(y_nm[tr_valid], dtype=np.float64)
    mean_e = float(e_tr.mean())
    gaps_all = np.asarray(orb28[:, 0], dtype=np.float64)
    ok_tr = np.isfinite(gaps_all[tr_valid])
    fit_rows = tr_valid[ok_tr]
    mu_g = float(gaps_all[fit_rows].mean())
    sigma_g = max(1e-4, float(gaps_all[fit_rows].std()))
    safe_tr_gaps = soft_saturate_gap(gaps_all[fit_rows], mu_g, sigma_g, n_sigma=n_sigma)
    a, b = np.polyfit(safe_tr_gaps, EV_CONST / np.asarray(y_nm[fit_rows], dtype=np.float64), 1)
    return {"a": float(a), "b": float(b), "mean_e": mean_e, "mu_g": mu_g, "sigma_g": sigma_g, "n_sigma": float(n_sigma)}


def apply_safe_orbital_anchor(orb28, meta):
    gaps = np.asarray(orb28[:, 0], dtype=np.float64)
    has_gap = np.isfinite(gaps)
    safe_g = soft_saturate_gap(np.nan_to_num(gaps, nan=meta["mu_g"]), meta["mu_g"], meta["sigma_g"], meta["n_sigma"])
    e_lin = np.where(has_gap, meta["a"] * safe_g + meta["b"], meta["mean_e"])
    return e_lin.astype(np.float32), has_gap.astype(np.float32)


def compute_step0_clean_anchor_numpy(orb_x: np.ndarray, e_lin: np.ndarray, has_gap: np.ndarray, mean_e: float) -> np.ndarray:
    """Exact analytical match to CleanOrbitalAnchor forward at step 0."""
    import math
    s_gate = 3.0  # 1.0 + softplus(log(expm1(2.0))) == 3.0
    z_gap = orb_x[:, 0].astype(np.float64)
    w_prior = has_gap.astype(np.float64) / (1.0 + (z_gap / s_gate) ** 4)
    gamma0 = (1.0 / (1.0 + math.exp(-2.0))) * w_prior
    return (mean_e + gamma0 * (e_lin.astype(np.float64) - mean_e)).astype(np.float32)


def _build_train_pair_pool(P, molecule_id, solvent_id, valid_mask, rng):
    p_valid = P[np.asarray(valid_mask[P], dtype=bool)]
    by_mol = {}
    for r in p_valid:
        m = int(molecule_id[r])
        s = int(solvent_id[r])
        if m < 0:
            continue
        by_mol.setdefault(m, []).append((r, s))
    pair_pool = []
    for m, items in by_mol.items():
        if len({s for _, s in items}) < 2:
            continue
        dye_pairs = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][1] != items[j][1]:
                    dye_pairs.append((items[i][0], items[j][0]))
        if len(dye_pairs) > 20:
            pick = rng.choice(len(dye_pairs), size=20, replace=False)
            dye_pairs = [dye_pairs[k] for k in pick]
        pair_pool.extend(dye_pairs)
    return pair_pool


def build_unbiased_pair_schedule(train_idx, molecule_id, solvent_id, valid_mask, steps, batch_size=32, n_aux_pairs=3, seed=42):
    P = np.asarray(train_idx, dtype=np.int64)
    rng_main = np.random.default_rng(seed + 20261011)
    main_batches = np.array([rng_main.choice(P, size=batch_size, replace=True) for _ in range(steps)], dtype=np.int64)
    if n_aux_pairs <= 0:
        return main_batches, np.empty((steps, 0), dtype=np.int64)
    rng_pair = np.random.default_rng(seed + 20261125)
    pair_pool = _build_train_pair_pool(P, molecule_id, solvent_id, valid_mask, rng_pair)
    if not pair_pool:
        return main_batches, np.empty((steps, 0), dtype=np.int64)
    pair_arr = np.asarray(pair_pool, dtype=np.int64)
    aux_batches = np.empty((steps, 2 * n_aux_pairs), dtype=np.int64)
    for step in range(steps):
        pair_ix = rng_pair.choice(len(pair_arr), size=n_aux_pairs, replace=True)
        aux_batches[step] = pair_arr[pair_ix].reshape(-1)
    return main_batches, aux_batches


def energy_to_nm_numpy(e_pred, e_floor=E_FLOOR_DEFAULT, beta=12.0):
    e = np.asarray(e_pred, dtype=np.float64)
    z = beta * (e - e_floor)
    sp = np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -40.0, 30.0)))) / beta
    e_safe = e_floor + sp
    nm = EV_CONST / e_safe
    clipped = int((e < e_floor).sum())
    return nm, clipped


def energy_to_nm_torch(e_pred, e_floor=E_FLOOR_DEFAULT, beta=12.0):
    import torch.nn.functional as F
    e_safe = e_floor + F.softplus(beta * (e_pred - e_floor)) / beta
    return EV_CONST / e_safe


def composite_wavelength_loss(
    pred_e_ev,
    true_nm,
    huber_beta_nm=8.0,
    huber_weight=0.55,
    mse_scale_nm=22.0,
    aux_ev_weight=0.12,
    sample_weights=None,
):
    import torch.nn.functional as F
    pred_nm = energy_to_nm_torch(pred_e_ev)
    true_e_ev = EV_CONST / true_nm
    err_nm = pred_nm - true_nm
    loss_huber = F.smooth_l1_loss(pred_nm, true_nm, beta=huber_beta_nm, reduction="none")
    loss_mse = 0.5 * (err_nm ** 2) / mse_scale_nm
    loss_ev = F.smooth_l1_loss(pred_e_ev, true_e_ev, beta=0.04, reduction="none") * 250.0
    per_row = huber_weight * loss_huber + (1.0 - huber_weight) * loss_mse + aux_ev_weight * loss_ev
    if sample_weights is not None:
        per_row = per_row * sample_weights
    return per_row.mean(), pred_nm


def composite_shift_loss(pred_val, true_val, mol_ids, solv_ids, huber_beta=3.0, huber_weight=0.65, mse_scale=18.0):
    import torch
    import torch.nn.functional as F
    if len(pred_val) < 2:
        return pred_val.new_tensor(0.0)
    same_mol = (mol_ids.unsqueeze(1) == mol_ids.unsqueeze(0)) & (mol_ids.unsqueeze(1) >= 0)
    diff_solv = solv_ids.unsqueeze(1) != solv_ids.unsqueeze(0)
    tri = torch.triu(same_mol & diff_solv, diagonal=1)
    idx_i, idx_j = torch.where(tri)
    if idx_i.numel() == 0:
        return pred_val.new_tensor(0.0)
    pred_shift = pred_val[idx_i] - pred_val[idx_j]
    true_shift = true_val[idx_i] - true_val[idx_j]
    err = pred_shift - true_shift
    l_hub = F.smooth_l1_loss(pred_shift, true_shift, beta=huber_beta, reduction="mean")
    l_mse = (0.5 * (err ** 2) / mse_scale).mean()
    return huber_weight * l_hub + (1.0 - huber_weight) * l_mse


def composite_plqy_loss(pred_q, true_q, q_scale, huber_beta_z=0.20, mse_weight=0.65, sample_weights=None):
    import torch
    import torch.nn.functional as F
    scale = max(float(q_scale), 1e-4)
    z_err = (pred_q - true_q) / scale
    l_mse = z_err ** 2
    l_hub = F.smooth_l1_loss(z_err, torch.zeros_like(z_err), beta=huber_beta_z, reduction="none")
    per_row = mse_weight * l_mse + (1.0 - mse_weight) * l_hub
    if sample_weights is not None:
        per_row = per_row * sample_weights
    return per_row.mean()
