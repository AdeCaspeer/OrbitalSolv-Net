"""Unified Benchmark Metrics & 5,000-Resample Dye-Clustered Paired Bootstrap Evaluator.

Computes overall MAE, RMSE, R^2, dye-macro MAE, same-dye cross-solvent shift metrics
(`Shift_MAE`, `Shift_Sign_Acc`, Spearman rank correlation), and 5,000-resample dye-clustered
paired Bootstrap 95% confidence intervals on out-of-fold `.npz` prediction archives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mol_ids: np.ndarray,
    solv_ids: np.ndarray | None = None,
    is_wl: bool = True,
) -> dict:
    """Compute overall, dye-macro, and intra-dye cross-solvent shift metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    assert np.isfinite(y_p).all(), "NaN/Inf detected in model predictions!"
    err = np.abs(y_p - y_t)
    mae = float(err.mean())
    rmse = float(np.sqrt(np.mean((y_p - y_t) ** 2)))
    ss_tot = float(np.sum((y_t - y_t.mean()) ** 2))
    r2 = float(1.0 - np.sum((y_p - y_t) ** 2) / max(1e-12, ss_tot))

    _, inv = np.unique(mol_ids, return_inverse=True)
    dye_mae = float(np.mean(np.bincount(inv, err) / np.maximum(1, np.bincount(inv))))
    out: dict[str, object] = {
        "N": int(len(y_t)),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Dye_Macro_MAE": dye_mae,
    }

    if solv_ids is not None:
        by_m: dict[object, list[int]] = {}
        for idx, m in enumerate(mol_ids):
            by_m.setdefault(m, []).append(idx)
        dp_l, dt_l = [], []
        for idxs in by_m.values():
            if len(idxs) < 2:
                continue
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    i1, i2 = idxs[a_i], idxs[b_i]
                    if solv_ids[i1] != solv_ids[i2]:
                        dp_l.append(float(y_p[i1] - y_p[i2]))
                        dt_l.append(float(y_t[i1] - y_t[i2]))
        if dp_l:
            dp_arr = np.asarray(dp_l, dtype=np.float64)
            dt_arr = np.asarray(dt_l, dtype=np.float64)
            out["Shift_Pairs"] = int(len(dp_arr))
            out["Shift_MAE"] = float(np.abs(dp_arr - dt_arr).mean())
            thr = 5.0 if is_wl else 0.05
            sig = np.abs(dt_arr) >= thr
            if sig.any():
                out["Shift_Sign_Acc"] = float((np.sign(dp_arr[sig]) == np.sign(dt_arr[sig])).mean())
            if len(dp_arr) >= 5 and np.std(dp_arr) > 1e-8 and np.std(dt_arr) > 1e-8:
                out["Shift_Pearson_r"] = float(pearsonr(dp_arr, dt_arr)[0])
                out["Shift_Spearman_rho"] = float(spearmanr(dp_arr, dt_arr).statistic)
    return out


def paired_cluster_bootstrap(
    err_candidate: np.ndarray,
    err_reference: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20261129,
) -> dict:
    """5,000-resample dye-clustered paired Bootstrap 95% CI for Delta MAE (candidate - reference)."""
    diff = np.asarray(err_candidate, dtype=np.float64) - np.asarray(err_reference, dtype=np.float64)
    delta_obs = float(diff.mean())
    uniq_c, inv = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq_c)
    c_cnt = np.bincount(inv, minlength=n_c).astype(np.float64)
    c_sum = np.bincount(inv, weights=diff, minlength=n_c)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for st in range(0, n_boot, chunk):
        ed = min(n_boot, st + chunk)
        idx = rng.integers(0, n_c, size=(ed - st, n_c))
        boots[st:ed] = c_sum[idx].sum(axis=1) / np.maximum(1.0, c_cnt[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta_mae": round(delta_obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_clusters": int(n_c),
        "significant_95": bool(hi < 0.0 or lo > 0.0),
    }


def load_prediction(path, model=None, fold=None, seed=None, family=None, unseen_only=False):
    with np.load(path, allow_pickle=False) as z:
        prefix = f"B4_zeroshot_{family}" if family else None
        if prefix and prefix + "_y" in z:
            mapping = {"rows_R": "rows", "y_R": "y", "mol_R": "mol", "solv_R": "solv", "pred_R": "pred"}
            result = {k: z[prefix + "_" + v].copy() for k, v in mapping.items()}
            if unseen_only:
                mask = z[prefix + "_unseen_in_fluodb"].astype(bool)
                result = {k: v[mask] for k, v in result.items()}
            return result
        if "pred_R" in z:
            if family or unseen_only:
                raise ValueError("Requested external-family predictions are absent from this archive.")
            return {k: z[k].copy() for k in ("rows_R", "y_R", "mol_R", "solv_R", "pred_R")}
        if model is None:
            raise ValueError("Baseline archives require --model (and --fold for CV files).")
        suffix = f"_s{seed}" if seed is not None else ""
        if fold is not None:
            mapping = {"rows_R": f"rows_{fold}", "y_R": f"y_{fold}",
                "mol_R": f"mol_{fold}", "solv_R": f"solv_{fold}", "pred_R": f"f{fold}_{model}"}
        elif "y_R" in z:
            mapping = {k: k for k in ("rows_R", "y_R", "mol_R", "solv_R")}
            mapping["pred_R"] = f"R_{model}{suffix}"
        else:
            mapping = {"rows_R": "rows", "y_R": "y", "mol_R": "mol", "solv_R": "solv", "pred_R": model + suffix}
        result = {k: z[v].copy() for k, v in mapping.items()}
        if unseen_only:
            mask = z["unseen_in_fluodb"].astype(bool)
            result = {k: v[mask] for k, v in result.items()}
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate candidate vs reference `.npz` prediction files.")
    ap.add_argument("--candidate", type=str, required=True, help="Path to candidate `predictions.npz`.")
    ap.add_argument("--reference", type=str, default=None, help="Optional path to reference `predictions.npz` for paired CI.")
    ap.add_argument("--is-plqy", action="store_true", help="Use PLQY shift threshold (0.05 instead of 5 nm).")
    ap.add_argument("--model", help="Baseline key, e.g. RF, Dual_GCN, Chemprop_v2, FLAME, UniMol_3D")
    ap.add_argument("--fold", type=int, choices=range(5))
    ap.add_argument("--seed", type=int, help="B3 member seed; omit for stored ensemble")
    ap.add_argument("--reference-model", default=None)
    ap.add_argument("--external-family", choices=["xanthene", "cyanine"])
    ap.add_argument("--unseen-only", action="store_true", help="Restrict external transfer to dyes absent from FluoDB")
    ap.add_argument("--cluster-groups-file", default=None, help="Optional `.npz` mapping `rows_R` to scaffold or core group IDs for structural cluster bootstrap.")
    ap.add_argument("--cluster-key", default="group_id", help="Array key inside `--cluster-groups-file`.")
    args = ap.parse_args()

    cand = load_prediction(args.candidate, args.model, args.fold, args.seed, args.external_family, args.unseen_only)
    report: dict[str, object] = {
        "candidate": str(args.candidate),
        "metrics": compute_metrics(
            cand["y_R"], cand["pred_R"], cand["mol_R"], cand["solv_R"], is_wl=not args.is_plqy
        ),
    }
    if args.reference:
        ref = load_prediction(args.reference, args.reference_model, args.fold, args.seed, args.external_family, args.unseen_only)
        for key in ("rows_R", "y_R", "mol_R", "solv_R"):
            assert np.array_equal(cand[key], ref[key]), f"Candidate and reference {key} do not align!"
        report["reference"] = str(args.reference)
        report["reference_metrics"] = compute_metrics(
            ref["y_R"], ref["pred_R"], ref["mol_R"], ref["solv_R"], is_wl=not args.is_plqy
        )
        report["paired_bootstrap_vs_reference"] = paired_cluster_bootstrap(
            np.abs(cand["pred_R"] - cand["y_R"]),
            np.abs(ref["pred_R"] - ref["y_R"]),
            cand["mol_R"],
        )
        if args.cluster_groups_file:
            with np.load(args.cluster_groups_file, allow_pickle=False) as gz:
                grp_all = gz[args.cluster_key]
            report["paired_structural_cluster_bootstrap"] = paired_cluster_bootstrap(
                np.abs(cand["pred_R"] - cand["y_R"]),
                np.abs(ref["pred_R"] - ref["y_R"]),
                grp_all[cand["rows_R"]],
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
