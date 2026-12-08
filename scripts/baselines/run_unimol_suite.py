"""3D Pretrained Uni-Mol Baseline Suite (`UniMol_3D` & `UniMol_3D_LGBM`).

1. Encodes all 19,424 unique clean dyes and 73 solvents using `UniMolRepr(data_type='molecule', remove_hs=True)`
   fed with precomputed RDKit ETKDGv3 + MMFF94 3D coordinates (`cache/rdkit_3d_conformers.pkl`), using official
   `UniMolRepr` SMILES fallback for the 0.21% RDKit embed failures, and caches embeddings to `cache/unimol_3d_repr.npz`.
2. Trains and evaluates on identical splits (`B3` 3 seeds + `B4` Zero-Shot, `B1` 5-fold, `B2` 5-fold,
   `B4` 5-fold, B1–B4 protocols):
   - `UniMol_3D`     : Neural cross-gated 3D solute + 3D solvent + 200D solvent descriptor MLP (AdamW + cosine LR + Q early stopping)
   - `UniMol_3D_LGBM`: KPGT-Fluor (*JCIM* 2026) `unimol_ml` protocol (512D Uni-Mol 3D + solute/solvent descriptors -> LightGBM early-stopped on Q)
"""
from __future__ import annotations

import copy
import math
import os
import sys
import pickle
import random
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "6"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from torch import nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from orbitalsolv.backbone import resolve_data_root  # noqa: E402

DATA_ROOT = resolve_data_root()
PROC_DIR = DATA_ROOT / "processed"
SPLIT_DIR = DATA_ROOT / "splits"
CACHE_DIR = DATA_ROOT / "processed"
EXCL_DIR = REPO_ROOT / "splits" / "exclusions"
PRED_DIR = DATA_ROOT / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def canon_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m, canonical=True) if m is not None else str(smi)


def ensure_unimol_cache() -> dict[str, dict[str, np.ndarray]]:
    cache_npz = CACHE_DIR / "unimol_3d_repr.npz"
    with (CACHE_DIR / "rdkit_3d_conformers.pkl").open("rb") as f:
        cdb = pickle.load(f)

    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        d_map = {str(k): z["dye_emb"][i] for i, k in enumerate(z["dye_vocab"])}
        s_map = {str(k): z["solv_emb"][i] for i, k in enumerate(z["solv_vocab"])}
        if all(k in d_map for k in cdb["dyes"]) and all(k in s_map for k in cdb["solvents"]):
            print(f"[unimol] Loaded cached 3D embeddings: dyes={len(d_map)}, solvents={len(s_map)}", flush=True)
            return {"dyes": d_map, "solvents": s_map}

    from unimol_tools import UniMolRepr
    t0 = time.time()
    clf = UniMolRepr(data_type="molecule", remove_hs=True, batch_size=128)

    def encode_group(group_dict: dict, label: str):
        keys = sorted(group_dict.keys())
        embs = np.zeros((len(keys), 512), dtype=np.float32)
        ok_idx = [i for i, k in enumerate(keys) if group_dict[k].get("coords") is not None and len(group_dict[k].get("atoms", [])) > 0]
        fail_idx = [i for i, k in enumerate(keys) if i not in set(ok_idx)]

        chunk = 1024
        for st in range(0, len(ok_idx), chunk):
            sub = ok_idx[st:st + chunk]
            inp = {
                "atoms": [group_dict[keys[i]]["atoms"] for i in sub],
                "coordinates": [group_dict[keys[i]]["coords"] for i in sub],
            }
            rep = np.asarray(clf.get_repr(inp, return_atomic_reprs=False), dtype=np.float32)
            embs[sub] = rep
            print(f"[unimol] Encoded {label} 3D {min(st + chunk, len(ok_idx))}/{len(ok_idx)} ({time.time() - t0:.1f}s)", flush=True)

        if fail_idx:
            fail_smis = [keys[i] for i in fail_idx]
            try:
                rep_fb = np.asarray(clf.get_repr(fail_smis, return_atomic_reprs=False), dtype=np.float32)
                embs[fail_idx] = rep_fb
            except Exception:
                mean_vec = embs[ok_idx].mean(axis=0) if ok_idx else np.zeros(512, dtype=np.float32)
                embs[fail_idx] = mean_vec
        return keys, embs, np.isin(np.arange(len(keys)), fail_idx)

    d_keys, d_emb, d_fb = encode_group(cdb["dyes"], "dyes")
    s_keys, s_emb, s_fb = encode_group(cdb["solvents"], "solvents")
    np.savez_compressed(
        cache_npz,
        dye_vocab=np.array(d_keys, dtype=str),
        dye_emb=d_emb,
        dye_fallback=d_fb,
        solv_vocab=np.array(s_keys, dtype=str),
        solv_emb=s_emb,
        solv_fallback=s_fb,
    )
    print(f"[unimol] Saved unimol_3d_repr.npz in {time.time() - t0:.1f}s (fallbacks={int(d_fb.sum())})", flush=True)
    return {
        "dyes": {k: d_emb[i] for i, k in enumerate(d_keys)},
        "solvents": {k: s_emb[i] for i, k in enumerate(s_keys)},
    }


class UniMolDualRegressor(nn.Module):
    """Bilinear + Concatenated 3D Solute-Solvent Predictor over 512D Pretrained Uni-Mol Representations."""

    def __init__(self, d_emb: int = 512, sd_dim: int = 200, hidden: int = 384, dropout: float = 0.15):
        super().__init__()
        self.solute_proj = nn.Sequential(nn.LayerNorm(d_emb), nn.Linear(d_emb, hidden), nn.GELU())
        self.solv_proj = nn.Sequential(nn.LayerNorm(d_emb + sd_dim), nn.Linear(d_emb + sd_dim, hidden), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, e_dye: torch.Tensor, e_solv: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
        hd = self.solute_proj(e_dye)
        hs = self.solv_proj(torch.cat([e_solv, sd], dim=-1))
        feat = torch.cat([hd, hs, hd * hs], dim=-1)
        return self.head(feat).squeeze(-1)


def fit_predict_unimol_split(
    E_dye: np.ndarray,
    E_solv: np.ndarray,
    X_912: np.ndarray,
    y: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    eval_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    is_wl: bool,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, dict[str, np.ndarray]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out = {etag: {} for etag in eval_sets}
    sd_all = X_912[:, 712:]

    y_mean = float(y[P].mean())
    y_std = max(1e-4, float(y[P].std()))
    y_z = ((y - y_mean) / y_std).astype(np.float32)

    sd_mean = sd_all[P].mean(axis=0, keepdims=True)
    sd_std = np.where(sd_all[P].std(axis=0, keepdims=True) > 1e-6, sd_all[P].std(axis=0, keepdims=True), 1.0)
    sd_norm = np.clip((sd_all - sd_mean) / sd_std, -8.0, 8.0).astype(np.float32)

    batch_size = 32 if len(P) < 1500 else 128
    max_epochs = 80 if len(P) < 1500 else 55
    patience = 14 if len(P) < 1500 else 10

    net = UniMolDualRegressor().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1e-3)
    rng = np.random.default_rng(seed + 303)

    Ed_t = torch.from_numpy(E_dye).to(device)
    Es_t = torch.from_numpy(E_solv).to(device)
    SD_t = torch.from_numpy(sd_norm).to(device)
    yz_t = torch.from_numpy(y_z).to(device)

    best_q = float("inf")
    best_w = copy.deepcopy(net.state_dict())
    bad = 0

    for ep in range(1, max_epochs + 1):
        lr_f = ep / 3.0 if ep <= 3 else 0.02 + 0.49 * (1.0 + math.cos(math.pi * (ep - 3) / max(1, max_epochs - 3)))
        for pg in opt.param_groups:
            pg["lr"] = 8e-4 * lr_f
        net.train()
        perm = rng.permutation(P)
        for st in range(0, len(perm), batch_size):
            b = perm[st:st + batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            bt = torch.from_numpy(b).to(device)
            pred = net(Ed_t[bt], Es_t[bt], SD_t[bt])
            loss = F.smooth_l1_loss(pred, yz_t[bt], beta=0.20)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

        net.eval()
        with torch.no_grad():
            qt = torch.from_numpy(Q).to(device)
            qp = net(Ed_t[qt], Es_t[qt], SD_t[qt]).cpu().numpy() * y_std + y_mean
            if not is_wl:
                qp = np.clip(qp, 0.0, 1.0)
            q_mae = float(np.abs(qp - y[Q]).mean())
        if q_mae < best_q - 1e-6:
            best_q = q_mae
            best_w = copy.deepcopy(net.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    net.load_state_dict(best_w, strict=True)
    net.eval()
    with torch.no_grad():
        for etag, (ed_e, es_e, x_e) in eval_sets.items():
            sd_e = np.clip((x_e[:, 712:] - sd_mean) / sd_std, -8.0, 8.0).astype(np.float32)
            preds = []
            for st in range(0, len(ed_e), 512):
                p = net(
                    torch.from_numpy(ed_e[st:st + 512]).to(device),
                    torch.from_numpy(es_e[st:st + 512]).to(device),
                    torch.from_numpy(sd_e[st:st + 512]).to(device),
                ).cpu().numpy()
                preds.append(p)
            raw = np.concatenate(preds, axis=0) * y_std + y_mean
            out[etag]["UniMol_3D"] = raw if is_wl else np.clip(raw, 0.0, 1.0)

    # Also run KPGT-Fluor unimol_ml protocol: 3D Uni-Mol + Solute/Solvent Descriptors -> LightGBM
    X_um = np.concatenate([E_dye, E_solv, X_912[:, 512:]], axis=1).astype(np.float32)
    gbm = lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.03, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=seed, n_jobs=6, verbose=-1,
    )
    gbm.fit(X_um[P], y[P], eval_set=[(X_um[Q], y[Q])], callbacks=[lgb.early_stopping(80, verbose=False)])
    for etag, (ed_e, es_e, x_e) in eval_sets.items():
        Xe_um = np.concatenate([ed_e, es_e, x_e[:, 512:]], axis=1).astype(np.float32)
        pr = gbm.predict(Xe_um)
        out[etag]["UniMol_3D_LGBM"] = pr if is_wl else np.clip(pr, 0.0, 1.0)

    return out


def lookup_embs(smis, emb_dict: dict[str, np.ndarray]) -> np.ndarray:
    out = np.zeros((len(smis), 512), dtype=np.float32)
    for i, s in enumerate(smis):
        if not s:
            continue
        cs = canon_smiles(str(s))
        v = emb_dict.get(cs)
        if v is None:
            v = emb_dict.get(str(s))
        if v is not None:
            out[i] = v
    return out


def main():
    db = ensure_unimol_cache()
    b4_s = np.load(SPLIT_DIR / "B4_external_families.npz", allow_pickle=False)
    b4_z = np.load(CACHE_DIR / "b4_features.npz", allow_pickle=False)

    b4_ed = {fam: lookup_embs(b4_s[f"{fam}_smiles"], db["dyes"]) for fam in ("xanthene", "cyanine")}
    b4_es = {fam: lookup_embs(b4_s[f"{fam}_solvent"], db["solvents"]) for fam in ("xanthene", "cyanine")}

    for task in ("abs", "emi", "plqy"):
        is_wl = task in ("abs", "emi")
        raw_z = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        ex = np.load(EXCL_DIR / f"{task}_exclusions.npz", allow_pickle=False)["excluded"]
        zf = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        X, y = zf["X"], zf["y"].astype(np.float64)
        mol_ids, solv_ids = zf["molecule_id"], zf["solvent_id"]
        P3, Q3, R3 = zf["P"], zf["Q"], zf["R"]

        raw_smis_arr = raw_z["smiles"]
        raw_solvs_arr = raw_z["solvent"]
        d_smis = ["" if ex[i] else str(raw_smis_arr[i]) for i in range(len(ex))]
        s_smis = [str(raw_solvs_arr[i]) for i in range(len(ex))]
        Ed = lookup_embs(d_smis, db["dyes"])
        Es = lookup_embs(s_smis, db["solvents"])

        # 1. B3 (3 seeds) + B4 Zero-Shot
        b3_out = PRED_DIR / f"B3_unimol_{task}.npz"
        if not b3_out.exists():
            t0 = time.time()
            ev = {"B3_R": (Ed[R3], Es[R3], X[R3]), "B3_Q": (Ed[Q3], Es[Q3], X[Q3])}
            b4_meta = {}
            for fam in ("xanthene", "cyanine"):
                yf = b4_s[f"{fam}_{task}"]
                fin = np.isfinite(yf)
                ev[f"B4_zeroshot_{fam}"] = (b4_ed[fam][fin], b4_es[fam][fin], b4_z[f"{fam}_X"][fin])
                b4_meta[fam] = (yf[fin], b4_z[f"{fam}_molecule_id"][fin], b4_z[f"{fam}_solvent_id"][fin], np.flatnonzero(fin), b4_s[f"{fam}_unseen_in_fluodb"][fin])

            seeds = (42, 43, 44)
            by_sd = {sd: fit_predict_unimol_split(Ed, Es, X, y, P3, Q3, ev, is_wl=is_wl, seed=sd) for sd in seeds}
            m_names = ("UniMol_3D", "UniMol_3D_LGBM")
            s_b3 = dict(rows_R=R3, y_R=y[R3], mol_R=mol_ids[R3], solv_R=solv_ids[R3], rows_Q=Q3, y_Q=y[Q3])
            for m in m_names:
                for sd in seeds:
                    s_b3[f"R_{m}_s{sd}"] = by_sd[sd]["B3_R"][m]
                    s_b3[f"Q_{m}_s{sd}"] = by_sd[sd]["B3_Q"][m]
                s_b3[f"R_{m}"] = np.mean([by_sd[sd]["B3_R"][m] for sd in seeds], axis=0)
                s_b3[f"Q_{m}"] = np.mean([by_sd[sd]["B3_Q"][m] for sd in seeds], axis=0)
            np.savez_compressed(b3_out, **s_b3)

            for fam in ("xanthene", "cyanine"):
                yb, mb, sb, rb, ub = b4_meta[fam]
                zs = dict(rows=rb, y=yb, mol=mb, solv=sb, unseen_in_fluodb=ub)
                for m in m_names:
                    for sd in seeds:
                        zs[f"{m}_s{sd}"] = by_sd[sd][f"B4_zeroshot_{fam}"][m]
                    zs[m] = np.mean([by_sd[sd][f"B4_zeroshot_{fam}"][m] for sd in seeds], axis=0)
                np.savez_compressed(PRED_DIR / f"B4_zeroshot_{fam}_unimol_{task}.npz", **zs)
            print(f"[unimol] B3 + B4-zeroshot {task} done ({time.time() - t0:.1f}s): " +
                  ", ".join(f"{m}:{np.abs(s_b3[f'R_{m}'] - y[R3]).mean():.4f}" for m in m_names), flush=True)

        # 2. B1 & B2 5-Fold
        for btag, sp_prefix in [("B1", "B1_scaffold_5fold"), ("B2", "B2_pi_core_5fold")]:
            out_p = PRED_DIR / f"{btag}_unimol_{task}.npz"
            if out_p.exists():
                continue
            tb = time.time()
            sp_z = np.load(SPLIT_DIR / f"{sp_prefix}_{task}.npz", allow_pickle=False)
            fold_s = {}
            for k in range(5):
                Pk, Qk, Rk = sp_z[f"P_{k}"], sp_z[f"Q_{k}"], sp_z[f"R_{k}"]
                rk_res = fit_predict_unimol_split(Ed, Es, X, y, Pk, Qk, {"Rk": (Ed[Rk], Es[Rk], X[Rk])}, is_wl=is_wl, seed=42 + k)["Rk"]
                fold_s[f"rows_{k}"] = Rk
                fold_s[f"y_{k}"] = y[Rk]
                fold_s[f"mol_{k}"] = mol_ids[Rk]
                fold_s[f"solv_{k}"] = solv_ids[Rk]
                for m, arr in rk_res.items():
                    fold_s[f"f{k}_{m}"] = arr
            np.savez_compressed(out_p, **fold_s)
            print(f"[unimol] {btag} 5-fold {task} done ({time.time() - tb:.1f}s): " +
                  ", ".join(f"{m}:{np.mean([np.abs(fold_s[f'f{k}_{m}'] - fold_s[f'y_{k}']).mean() for k in range(5)]):.4f}" for m in ("UniMol_3D", "UniMol_3D_LGBM")), flush=True)

        # 3. B4 Intra-Family 5-Fold
        for fam in ("xanthene", "cyanine"):
            out_f = PRED_DIR / f"B4_5fold_{fam}_unimol_{task}.npz"
            if out_f.exists():
                continue
            yf_all = b4_s[f"{fam}_{task}"].astype(np.float64)
            decs = b4_s[f"{fam}_scaffold_decile"]
            Xf = b4_z[f"{fam}_X"]
            mf, svf = b4_z[f"{fam}_molecule_id"], b4_z[f"{fam}_solvent_id"]
            fin_idx = np.flatnonzero(np.isfinite(yf_all))
            fam_s = {}
            for k in range(5):
                r_m = np.isin(decs[fin_idx], [2 * k, 2 * k + 1])
                q_m = decs[fin_idx] == ((2 * k + 2) % 10)
                p_m = ~(r_m | q_m)
                Pk, Qk, Rk = fin_idx[p_m], fin_idx[q_m], fin_idx[r_m]
                rk_res = fit_predict_unimol_split(
                    b4_ed[fam], b4_es[fam], Xf, yf_all, Pk, Qk,
                    {"Rk": (b4_ed[fam][Rk], b4_es[fam][Rk], Xf[Rk])}, is_wl=is_wl, seed=42 + k
                )["Rk"]
                fam_s[f"rows_{k}"] = Rk
                fam_s[f"y_{k}"] = yf_all[Rk]
                fam_s[f"mol_{k}"] = mf[Rk]
                fam_s[f"solv_{k}"] = svf[Rk]
                for m, arr in rk_res.items():
                    fam_s[f"f{k}_{m}"] = arr
            np.savez_compressed(out_f, **fam_s)
            print(f"[unimol] B4 5-fold {fam} {task} done.", flush=True)

    print("UNIMOL_3D_SUITE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
