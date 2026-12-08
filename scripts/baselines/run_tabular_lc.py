"""Fast CPU-Only Cross-Paradigm Tabular Learning Curve (`LightGBM` vs `LightGBM_Orbital`)
on the exact same nested B1 scaffold subsplits (`5%, 10%, 25%, 50%, 100%`) across `abs` and `emi`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "8"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import lightgbm as lgb
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from orbitalsolv.backbone import resolve_data_root  # noqa: E402

DATA_ROOT = resolve_data_root()
PROC_DIR = DATA_ROOT / "processed"
SPLIT_DIR = DATA_ROOT / "splits"
SUPP_SPLIT_DIR = DATA_ROOT / "splits"
RES_DIR = DATA_ROOT / "predictions"
RES_DIR.mkdir(parents=True, exist_ok=True)

from orbitalsolv.priors_and_losses import (  # noqa: E402
    EV_CONST,
    apply_safe_orbital_anchor,
    energy_to_nm_numpy,
    fit_feature_scaler,
    fit_safe_orbital_anchor,
    transform_orbital_features,
    transform_solvent_features,
)

from evaluate_benchmarks import compute_metrics, paired_cluster_bootstrap  # noqa: E402


def train_lgbm(X_tr, y_tr, X_va, y_va, X_te, seed: int):
    model = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.035,
        num_leaves=63,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=15,
        random_state=seed,
        n_jobs=8,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    return model.predict(X_te)


def main():
    t0 = time.time()
    out_data = {}
    for task in ("emi", "abs"):
        z = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        X_base = np.nan_to_num(z["X"], nan=0.0).astype(np.float32)
        y = z["y"].astype(np.float64)
        mol_ids = z["molecule_id"].astype(np.int64)
        solv_ids = z["solvent_id"].astype(np.int64)
        orb28 = z["dye_orb28"]
        solv12_raw = z["solv_phys12"]

        sp_lc = np.load(SUPP_SPLIT_DIR / f"B1_lc_subsplits_{task}.npz", allow_pickle=False)
        sp_full = np.load(SPLIT_DIR / f"B1_scaffold_5fold_{task}.npz", allow_pickle=False)

        task_res = {}
        for frac in (0.05, 0.10, 0.25, 0.50, 1.00):
            ftag = f"f{int(round(frac * 100)):02d}"
            label_pct = f"{int(round(frac * 100))}pct"
            preds_base, preds_orb, ys, ms, ss = [], [], [], [], []
            f_base_maes, f_orb_maes = [], []

            for k in range(5):
                if frac < 1.0:
                    P = sp_lc[f"P_{k}_{ftag}"]
                    Q, R = sp_lc[f"Q_{k}"], sp_lc[f"R_{k}"]
                else:
                    P, Q, R = sp_full[f"P_{k}"], sp_full[f"Q_{k}"], sp_full[f"R_{k}"]

                # 1. Plain LightGBM in wavelength space
                p_b = train_lgbm(X_base[P], y[P], X_base[Q], y[Q], X_base[R], seed=42 + k)

                # 2. LightGBM_Orbital: [X_base, orb_x (31D), solv12 (12D)] + safe 1D energy residual (fit strictly on P!)
                osc = fit_feature_scaler(orb28, P)
                ssc = fit_feature_scaler(solv12_raw, P)
                ox = transform_orbital_features(orb28, osc)
                s12 = transform_solvent_features(solv12_raw, ssc)
                X_full = np.concatenate([X_base, ox, s12], axis=1)

                anc_meta = fit_safe_orbital_anchor(orb28, y, P)
                e_orb0, _ = apply_safe_orbital_anchor(orb28, anc_meta)
                res_all = (EV_CONST / y) - e_orb0
                res_pred_R = train_lgbm(X_full[P], res_all[P], X_full[Q], res_all[Q], X_full[R], seed=42 + k)
                p_o, _ = energy_to_nm_numpy(e_orb0[R] + res_pred_R)

                f_base_maes.append(float(np.abs(p_b - y[R]).mean()))
                f_orb_maes.append(float(np.abs(p_o - y[R]).mean()))
                preds_base.append(p_b)
                preds_orb.append(p_o)
                ys.append(y[R])
                ms.append(mol_ids[R])
                ss.append(solv_ids[R])

            y_cat = np.concatenate(ys)
            m_cat = np.concatenate(ms)
            s_cat = np.concatenate(ss)
            pb_cat = np.concatenate(preds_base)
            po_cat = np.concatenate(preds_orb)
            ci = paired_cluster_bootstrap(np.abs(po_cat - y_cat), np.abs(pb_cat - y_cat), m_cat)
            task_res[label_pct] = {
                "LightGBM_5fold_MAE_mean": round(float(np.mean(f_base_maes)), 4),
                "LightGBM_5fold_MAE_sd": round(float(np.std(f_base_maes, ddof=1)), 4),
                "LightGBM_Orbital_5fold_MAE_mean": round(float(np.mean(f_orb_maes)), 4),
                "LightGBM_Orbital_5fold_MAE_sd": round(float(np.std(f_orb_maes, ddof=1)), 4),
                "LightGBM_OOF": compute_metrics(y_cat, pb_cat, m_cat, s_cat, is_wl=True),
                "LightGBM_Orbital_OOF": compute_metrics(y_cat, po_cat, m_cat, s_cat, is_wl=True),
                "ci_Orbital_vs_Plain": ci,
            }
            print(
                f"[tab-lc] {task} {label_pct}: LightGBM={np.mean(f_base_maes):.2f} -> LightGBM_Orbital={np.mean(f_orb_maes):.2f} "
                f"(delta={ci['delta']:+.2f} nm, CI=[{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}])",
                flush=True,
            )
        out_data[task] = task_res

    out_path = RES_DIR / "tabular_learning_curve_b1.json"
    out_path.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"[tab-lc] DONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
