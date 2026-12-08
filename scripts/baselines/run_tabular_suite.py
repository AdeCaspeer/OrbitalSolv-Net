"""Classical Tree & Tabular Foundation Model Suite (+ Plug-and-Play 28D Orbital Prior Transfer).

Trains and evaluates across ALL benchmarks (`B1` 5-fold Murcko Scaffold CV, `B2` 5-fold Conjugated pi-Core CV,
`B3` Protected Official FluoDB `Suite S2`, `B4` Zero-Peek External Xanthene & Cyanine [both Zero-Shot from FluoDB
and Intra-Family 5-Fold Scaffold CV], and `Suite S1` + `S1-Holdout`):
  1. `RF`               : RandomForestRegressor (500 trees, 912D)
  2. `LightGBM`         : LGBMRegressor (early stopping on Q, 912D)
  3. `XGBoost`          : XGBRegressor (hist, early stopping on Q, 912D)
  4. `TabPFN_v2`        : TabPFN v2 foundation model (400D continuous solute + solvent)
  5. `LightGBM_Orbital` : LightGBM + 28D Hückel/ICT + 12D solvent + 1D safe Hückel residual target (Phase 3 transfer)
  6. `XGBoost_Orbital`  : XGBoost + 28D Hückel/ICT + 12D solvent + 1D safe Hückel residual target (Phase 3 transfer)
  7. `TabPFN_v2_Orbital`: TabPFN v2 + 28D Hückel/ICT + 12D solvent + 1D safe Hückel residual target (Phase 3 transfer)

Saves standardized per-row `.npz` prediction archives under `data/predictions/` for unified Bootstrap CI aggregation.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "8"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
import xgboost as xgb
import torch
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from orbitalsolv.backbone import resolve_data_root  # noqa: E402

DATA_ROOT = resolve_data_root()
PROC_DIR = DATA_ROOT / "processed"
SPLIT_DIR = DATA_ROOT / "splits"
CACHE_DIR = DATA_ROOT / "processed"
PRED_DIR = DATA_ROOT / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

from orbitalsolv.priors_and_losses import (  # noqa: E402
    EV_CONST,
    apply_safe_orbital_anchor,
    energy_to_nm_numpy,
    fit_feature_scaler,
    fit_safe_orbital_anchor,
    transform_orbital_features,
    transform_solvent_features,
)


def make_orb_aug(X: np.ndarray, orb28: np.ndarray, solv12: np.ndarray, P: np.ndarray) -> np.ndarray:
    osc = fit_feature_scaler(orb28, P)
    ssc = fit_feature_scaler(solv12, P)
    ox = transform_orbital_features(orb28, osc)
    s12 = transform_solvent_features(solv12, ssc)
    return np.concatenate([X, ox, s12], axis=1).astype(np.float32)


def fit_predict_split(
    X: np.ndarray,
    orb28: np.ndarray,
    solv12: np.ndarray,
    y: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    is_wl: bool,
    seed: int = 42,
    include_rf: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Train all tabular models on (P, Q) and return dict[eval_tag][model_name] -> prediction array."""
    out = {etag: {} for etag in eval_sets}
    osc = fit_feature_scaler(orb28, P)
    ssc = fit_feature_scaler(solv12, P)
    ox_tr = transform_orbital_features(orb28, osc)
    s12_tr = transform_solvent_features(solv12, ssc)
    X_aug = np.concatenate([X, ox_tr, s12_tr], axis=1).astype(np.float32)

    eval_feats = {}
    for etag, (Xe, oe, se) in eval_sets.items():
        oxe = transform_orbital_features(oe, osc)
        s12e = transform_solvent_features(se, ssc)
        Xae = np.concatenate([Xe, oxe, s12e], axis=1).astype(np.float32)
        eval_feats[etag] = (Xe, Xae, oe)

    if is_wl:
        anc_meta = fit_safe_orbital_anchor(orb28, y, P)
        e_lin_all, _ = apply_safe_orbital_anchor(orb28, anc_meta)
        y_res = (EV_CONST / y) - e_lin_all
        eval_elin = {etag: apply_safe_orbital_anchor(eval_feats[etag][2], anc_meta)[0] for etag in eval_sets}
    else:
        y_res = y

    def post_std(raw):
        return np.clip(raw, 0.0, 1.0) if not is_wl else raw

    def post_orb(raw, etag):
        if not is_wl:
            return np.clip(raw, 0.0, 1.0)
        return energy_to_nm_numpy(raw + eval_elin[etag])[0]

    # 1. RF (912D)
    if include_rf:
        rf = RandomForestRegressor(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=8)
        rf.fit(X[P], y[P])
        for etag, (Xe, _, _) in eval_feats.items():
            out[etag]["RF"] = post_std(rf.predict(Xe))
        del rf

    # 2. LightGBM (standard & +Orbital)
    lgb_std = lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.03, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=seed, n_jobs=8, verbose=-1,
    )
    lgb_std.fit(X[P], y[P], eval_set=[(X[Q], y[Q])], callbacks=[lgb.early_stopping(80, verbose=False)])
    for etag, (Xe, _, _) in eval_feats.items():
        out[etag]["LightGBM"] = post_std(lgb_std.predict(Xe))

    lgb_orb = lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.03, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=seed, n_jobs=8, verbose=-1,
    )
    lgb_orb.fit(X_aug[P], y_res[P], eval_set=[(X_aug[Q], y_res[Q])], callbacks=[lgb.early_stopping(80, verbose=False)])
    for etag, (_, Xae, _) in eval_feats.items():
        out[etag]["LightGBM_Orbital"] = post_orb(lgb_orb.predict(Xae), etag)

    # 3. XGBoost (standard & +Orbital)
    xgb_std = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=7,
        colsample_bytree=0.8, subsample=0.8, tree_method="hist", device="cuda",
        random_state=seed, early_stopping_rounds=80,
    )
    xgb_std.fit(X[P], y[P], eval_set=[(X[Q], y[Q])], verbose=False)
    for etag, (Xe, _, _) in eval_feats.items():
        out[etag]["XGBoost"] = post_std(xgb_std.predict(Xe))

    xgb_orb = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=7,
        colsample_bytree=0.8, subsample=0.8, tree_method="hist", device="cuda",
        random_state=seed, early_stopping_rounds=80,
    )
    xgb_orb.fit(X_aug[P], y_res[P], eval_set=[(X_aug[Q], y_res[Q])], verbose=False)
    for etag, (_, Xae, _) in eval_feats.items():
        out[etag]["XGBoost_Orbital"] = post_orb(xgb_orb.predict(Xae), etag)
    del xgb_std, xgb_orb

    # 4. TabPFN v2 (400D continuous descriptors & +Orbital; 5,000-row context, 4 estimators on fast GPU)
    P_tab = np.random.default_rng(seed).choice(P, 5000, replace=False) if len(P) > 5000 else P

    def run_tab(X_tr_mat, y_tr_vec, eval_mat_fn):
        m = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, device="cuda", n_estimators=4, random_state=seed, ignore_pretraining_limits=True
        ).fit(X_tr_mat, y_tr_vec)
        res_map = {}
        for etag in eval_sets:
            Xm = eval_mat_fn(etag)
            preds = np.concatenate([m.predict(Xm[i:i + 1024]) for i in range(0, len(Xm), 1024)])
            res_map[etag] = preds
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return res_map

    tab_std_raw = run_tab(X[P_tab, 512:], y[P_tab], lambda et: eval_feats[et][0][:, 512:])
    for etag, pr in tab_std_raw.items():
        out[etag]["TabPFN_v2"] = post_std(pr)

    tab_orb_raw = run_tab(X_aug[P_tab, 512:], y_res[P_tab], lambda et: eval_feats[et][1][:, 512:])
    for etag, pr in tab_orb_raw.items():
        out[etag]["TabPFN_v2_Orbital"] = post_orb(pr, etag)

    return out


def run_fluodb_benchmarks():
    b4_z = np.load(CACHE_DIR / "b4_features.npz", allow_pickle=False)
    b4_s = np.load(SPLIT_DIR / "B4_external_families.npz", allow_pickle=False)

    for task in ("abs", "emi", "plqy"):
        t0 = time.time()
        is_wl = task in ("abs", "emi")
        zf = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        X, y = zf["X"], zf["y"].astype(np.float64)
        orb28, solv12 = zf["dye_orb28"], zf["solv_phys12"]
        mol_ids, solv_ids = zf["molecule_id"], zf["solvent_id"]

        # --- 1. B3 (Protected Official FluoDB Suite S2, 3 seeds 42/43/44) + Zero-Shot B4 External Transfer ---
        P3, Q3, R3 = zf["P"], zf["Q"], zf["R"]
        if not (PRED_DIR / f"B3_tabular_{task}.npz").exists():
            eval_b3_b4 = {"B3_R": (X[R3], orb28[R3], solv12[R3]), "B3_Q": (X[Q3], orb28[Q3], solv12[Q3])}
            b4_meta = {}
            for fam in ("xanthene", "cyanine"):
                yf = b4_s[f"{fam}_{task}"]
                fin = np.isfinite(yf)
                unseen_f = b4_s[f"{fam}_unseen_in_fluodb"][fin]
                eval_b3_b4[f"B4_zeroshot_{fam}"] = (b4_z[f"{fam}_X"][fin], b4_z[f"{fam}_orb28"][fin], b4_z[f"{fam}_solv12"][fin])
                b4_meta[fam] = (yf[fin], b4_z[f"{fam}_molecule_id"][fin], b4_z[f"{fam}_solvent_id"][fin], np.flatnonzero(fin), unseen_f)

            seeds_b3 = (42, 43, 44)
            by_seed_b3 = {sd: fit_predict_split(X, orb28, solv12, y, P3, Q3, eval_b3_b4, is_wl=is_wl, seed=sd) for sd in seeds_b3}
            model_names = list(by_seed_b3[42]["B3_R"].keys())
            b3_save = dict(rows_R=R3, y_R=y[R3], mol_R=mol_ids[R3], solv_R=solv_ids[R3], rows_Q=Q3, y_Q=y[Q3])
            for m in model_names:
                for sd in seeds_b3:
                    b3_save[f"R_{m}_s{sd}"] = by_seed_b3[sd]["B3_R"][m]
                    b3_save[f"Q_{m}_s{sd}"] = by_seed_b3[sd]["B3_Q"][m]
                b3_save[f"R_{m}"] = np.mean([by_seed_b3[sd]["B3_R"][m] for sd in seeds_b3], axis=0)
                b3_save[f"Q_{m}"] = np.mean([by_seed_b3[sd]["B3_Q"][m] for sd in seeds_b3], axis=0)
            np.savez_compressed(PRED_DIR / f"B3_tabular_{task}.npz", **b3_save)

            for fam in ("xanthene", "cyanine"):
                yb, mb, sb, rb, unseen_b = b4_meta[fam]
                zs_save = dict(rows=rb, y=yb, mol=mb, solv=sb, unseen_in_fluodb=unseen_b)
                for m in model_names:
                    for sd in seeds_b3:
                        zs_save[f"{m}_s{sd}"] = by_seed_b3[sd][f"B4_zeroshot_{fam}"][m]
                    zs_save[m] = np.mean([by_seed_b3[sd][f"B4_zeroshot_{fam}"][m] for sd in seeds_b3], axis=0)
                np.savez_compressed(PRED_DIR / f"B4_zeroshot_{fam}_tabular_{task}.npz", **zs_save)
            print(f"[tabular] B3 + B4-zeroshot {task} (3 seeds) done ({time.time() - t0:.1f}s): B3_R ens MAEs=" +
                  ", ".join(f"{m}:{np.abs(b3_save[f'R_{m}'] - y[R3]).mean():.3f}" for m in model_names), flush=True)

        # --- 2. B1 (5-Fold Murcko Scaffold CV) & B2 (5-Fold Conjugated pi-Core CV) ---
        for btag, sp_prefix in [("B1", "B1_scaffold_5fold"), ("B2", "B2_pi_core_5fold")]:
            if (PRED_DIR / f"{btag}_tabular_{task}.npz").exists():
                continue
            tb = time.time()
            sp_z = np.load(SPLIT_DIR / f"{sp_prefix}_{task}.npz", allow_pickle=False)
            fold_preds = {}
            for k in range(5):
                Pk, Qk, Rk = sp_z[f"P_{k}"], sp_z[f"Q_{k}"], sp_z[f"R_{k}"]
                res_k = fit_predict_split(
                    X, orb28, solv12, y, Pk, Qk,
                    {"Rk": (X[Rk], orb28[Rk], solv12[Rk])},
                    is_wl=is_wl, seed=42 + k,
                )["Rk"]
                fold_preds[f"rows_{k}"] = Rk
                fold_preds[f"y_{k}"] = y[Rk]
                fold_preds[f"mol_{k}"] = mol_ids[Rk]
                fold_preds[f"solv_{k}"] = solv_ids[Rk]
                for m, arr in res_k.items():
                    fold_preds[f"f{k}_{m}"] = arr
            np.savez_compressed(PRED_DIR / f"{btag}_tabular_{task}.npz", **fold_preds)
            maes_5f = {
                m: np.mean([np.abs(fold_preds[f"f{k}_{m}"] - fold_preds[f"y_{k}"]).mean() for k in range(5)])
                for m in ("RF", "LightGBM", "XGBoost", "TabPFN_v2", "LightGBM_Orbital", "XGBoost_Orbital", "TabPFN_v2_Orbital")
            }
            print(f"[tabular] {btag} 5-fold {task} done ({time.time() - tb:.1f}s): " +
                  ", ".join(f"{m}:{v:.3f}" for m, v in maes_5f.items()), flush=True)

        # --- 3. B4 Intra-Family 5-Fold Scaffold CV (Xanthene & Cyanine) ---
        for fam in ("xanthene", "cyanine"):
            if (PRED_DIR / f"B4_5fold_{fam}_tabular_{task}.npz").exists():
                continue
            yf_all = b4_s[f"{fam}_{task}"]
            decs = b4_s[f"{fam}_scaffold_decile"]
            Xf, of, sf = b4_z[f"{fam}_X"], b4_z[f"{fam}_orb28"], b4_z[f"{fam}_solv12"]
            mf, svf = b4_z[f"{fam}_molecule_id"], b4_z[f"{fam}_solvent_id"]
            fin_idx = np.flatnonzero(np.isfinite(yf_all))
            fam_save = {}
            for k in range(5):
                r_m = np.isin(decs[fin_idx], [2 * k, 2 * k + 1])
                q_m = decs[fin_idx] == ((2 * k + 2) % 10)
                p_m = ~(r_m | q_m)
                Pk, Qk, Rk = fin_idx[p_m], fin_idx[q_m], fin_idx[r_m]
                rk_out = fit_predict_split(Xf, of, sf, yf_all, Pk, Qk, {"Rk": (Xf[Rk], of[Rk], sf[Rk])}, is_wl=is_wl, seed=42 + k)["Rk"]
                fam_save[f"rows_{k}"] = Rk
                fam_save[f"y_{k}"] = yf_all[Rk]
                fam_save[f"mol_{k}"] = mf[Rk]
                fam_save[f"solv_{k}"] = svf[Rk]
                for m, arr in rk_out.items():
                    fam_save[f"f{k}_{m}"] = arr
            np.savez_compressed(PRED_DIR / f"B4_5fold_{fam}_tabular_{task}.npz", **fam_save)
            print(f"[tabular] B4 5-fold {fam} {task} done.", flush=True)



if __name__ == "__main__":
    run_fluodb_benchmarks()
    print("TABULAR_SUITE_COMPLETE", flush=True)
