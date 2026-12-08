"""Chemprop v2 Dual-Molecule Directed Message Passing Neural Network (`MulticomponentMPNN`).

Trains and evaluates `Chemprop_v2` (solute D-MPNN + solvent D-MPNN, *JCIM* 2024) from scratch on identical
training/validation/test folds across:
  - `B3` (Protected Official FluoDB `Suite S2`, 3 seeds 42/43/44) + Zero-Shot `B4` (`Xanthene` & `Cyanine`)
  - `B1` (5-Fold Bemis-Murcko Scaffold CV: `abs`, `emi`, `plqy`)
  - `B2` (5-Fold Active Conjugated pi-Core-Disjoint CV: `abs`, `emi`, `plqy`)
  - `B4` Intra-Family 5-Fold Scaffold CV (`Xanthene` & `Cyanine`: `abs`, `emi`, `plqy`)

Pre-featurizes all unique canonical solute and solvent SMILES into Chemprop `MolGraph` objects ONCE in RAM,
avoiding redundant RDKit parsing across folds. Resumable per output `.npz` file.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import random
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "6"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from chemprop import data, featurizers, models, nn as cpnn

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


class MolGraphBank:
    """One-time RAM cache mapping SMILES -> Chemprop v2 `MolGraph`."""

    def __init__(self):
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self._cache: dict[str, object] = {}

    def get(self, smi: str):
        s = str(smi)
        mg = self._cache.get(s)
        if mg is None:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                mol = Chem.MolFromSmiles("C")
            mg = self.featurizer(mol)
            self._cache[s] = mg
        return mg

    def warm(self, smiles_iter):
        for s in smiles_iter:
            if s:
                self.get(str(s))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_chemprop_model(seed: int, device: str = "cuda:0") -> models.MulticomponentMPNN:
    set_seed(seed)
    blocks = [
        cpnn.BondMessagePassing(d_h=300, depth=3, dropout=0.10),
        cpnn.BondMessagePassing(d_h=128, depth=2, dropout=0.10),
    ]
    mcmp = cpnn.MulticomponentMessagePassing(blocks=blocks, n_components=2)
    agg = cpnn.MeanAggregation()
    ffn = cpnn.RegressionFFN(
        input_dim=mcmp.output_dim,
        hidden_dim=300,
        n_layers=2,
        dropout=0.10,
    )
    return models.MulticomponentMPNN(mcmp, agg, ffn).to(device)


def make_bmg_pair(bank: MolGraphBank, dye_smis: list[str], solv_smis: list[str], rows: np.ndarray, device: str):
    bmg_d = data.BatchMolGraph([bank.get(dye_smis[int(r)]) for r in rows])
    bmg_s = data.BatchMolGraph([bank.get(solv_smis[int(r)]) for r in rows])
    bmg_d.to(device)
    bmg_s.to(device)
    return [bmg_d, bmg_s]


@torch.no_grad()
def predict_chemprop(
    model: models.MulticomponentMPNN,
    bank: MolGraphBank,
    dye_smis: list[str],
    solv_smis: list[str],
    rows: np.ndarray,
    y_mean: float,
    y_std: float,
    is_wl: bool,
    device: str = "cuda:0",
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(rows), batch_size):
        sub = rows[start:start + batch_size]
        bmgs = make_bmg_pair(bank, dye_smis, solv_smis, sub, device)
        pred_z = model(bmgs, [None, None], None).squeeze(-1)
        outs.append(pred_z.detach().cpu().numpy())
    raw = np.concatenate(outs, axis=0) * y_std + y_mean
    return raw if is_wl else np.clip(raw, 0.0, 1.0)


def train_eval_chemprop_split(
    bank: MolGraphBank,
    dye_smis: list[str],
    solv_smis: list[str],
    y: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    eval_sets: dict[str, tuple[list[str], list[str], np.ndarray]],
    is_wl: bool,
    seed: int = 42,
    max_epochs: int = 45,
    batch_size: int = 128,
    patience: int = 10,
    device: str = "cuda:0",
) -> dict[str, np.ndarray]:
    y_mean = float(y[P].mean())
    y_std = max(1e-4, float(y[P].std()))
    y_z = ((y - y_mean) / y_std).astype(np.float32)

    if len(P) < 1500:
        batch_size = 32
        max_epochs = 65
        patience = 14

    model = build_chemprop_model(seed, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 101)

    best_q_mae = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        if epoch <= 2:
            lr_mult = epoch / 2.0
        else:
            prog = (epoch - 2) / float(max(1, max_epochs - 2))
            lr_mult = 0.03 + 0.485 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * lr_mult

        model.train()
        perm = rng.permutation(P)
        for start in range(0, len(perm), batch_size):
            sub = perm[start:start + batch_size]
            if len(sub) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            bmgs = make_bmg_pair(bank, dye_smis, solv_smis, sub, device)
            yb = torch.from_numpy(y_z[sub]).to(device)
            pred_z = model(bmgs, [None, None], None).squeeze(-1)
            loss = F.smooth_l1_loss(pred_z, yb, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        q_pred = predict_chemprop(model, bank, dye_smis, solv_smis, Q, y_mean, y_std, is_wl, device=device)
        q_mae = float(np.abs(q_pred - y[Q]).mean())
        if q_mae < best_q_mae - 1e-6:
            best_q_mae = q_mae
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state, strict=True)
    res = {}
    for etag, (d_e, s_e, r_e) in eval_sets.items():
        res[etag] = predict_chemprop(model, bank, d_e, s_e, r_e, y_mean, y_std, is_wl, device=device)
    return res


def run_all():
    bank = MolGraphBank()
    b4_s = np.load(SPLIT_DIR / "B4_external_families.npz", allow_pickle=False)
    b4_z = np.load(CACHE_DIR / "b4_features.npz", allow_pickle=False)

    for fam in ("xanthene", "cyanine"):
        bank.warm(b4_s[f"{fam}_smiles"])
        bank.warm(b4_s[f"{fam}_solvent"])

    # 1. Protected FluoDB (B3, B4-zeroshot, B1, B2) + B4 5-fold
    for task in ("abs", "emi", "plqy"):
        is_wl = task in ("abs", "emi")
        raw_z = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        ex = np.load(EXCL_DIR / f"{task}_exclusions.npz", allow_pickle=False)["excluded"]
        zf = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)

        raw_smis_arr = raw_z["smiles"]
        raw_solvs_arr = raw_z["solvent"]
        dye_smis = ["" if ex[i] else str(raw_smis_arr[i]) for i in range(len(ex))]
        solv_smis = [str(raw_solvs_arr[i]) for i in range(len(ex))]
        bank.warm(dye_smis)
        bank.warm(solv_smis)

        y = zf["y"].astype(np.float64)
        mol_ids, solv_ids = zf["molecule_id"], zf["solvent_id"]
        P3, Q3, R3 = zf["P"], zf["Q"], zf["R"]
        assert not ex[P3].any() and not ex[Q3].any() and not ex[R3].any()

        # --- B3 (3 seeds) + B4 Zero-Shot ---
        b3_out = PRED_DIR / f"B3_chemprop_{task}.npz"
        if not b3_out.exists():
            t0 = time.time()
            eval_b3 = {"B3_R": (dye_smis, solv_smis, R3), "B3_Q": (dye_smis, solv_smis, Q3)}
            b4_meta = {}
            for fam in ("xanthene", "cyanine"):
                yf = b4_s[f"{fam}_{task}"]
                fin = np.flatnonzero(np.isfinite(yf))
                d_f = [str(s) for s in b4_s[f"{fam}_smiles"]]
                s_f = [str(s) for s in b4_s[f"{fam}_solvent"]]
                eval_b3[f"B4_zeroshot_{fam}"] = (d_f, s_f, fin)
                b4_meta[fam] = (yf[fin], b4_z[f"{fam}_molecule_id"][fin], b4_z[f"{fam}_solvent_id"][fin], fin, b4_s[f"{fam}_unseen_in_fluodb"][fin])

            seeds = (42, 43, 44)
            by_sd = {sd: train_eval_chemprop_split(bank, dye_smis, solv_smis, y, P3, Q3, eval_b3, is_wl=is_wl, seed=sd) for sd in seeds}
            save_b3 = dict(rows_R=R3, y_R=y[R3], mol_R=mol_ids[R3], solv_R=solv_ids[R3], rows_Q=Q3, y_Q=y[Q3])
            for sd in seeds:
                save_b3[f"R_Chemprop_v2_s{sd}"] = by_sd[sd]["B3_R"]
                save_b3[f"Q_Chemprop_v2_s{sd}"] = by_sd[sd]["B3_Q"]
            save_b3["R_Chemprop_v2"] = np.mean([by_sd[sd]["B3_R"] for sd in seeds], axis=0)
            save_b3["Q_Chemprop_v2"] = np.mean([by_sd[sd]["B3_Q"] for sd in seeds], axis=0)
            np.savez_compressed(b3_out, **save_b3)

            for fam in ("xanthene", "cyanine"):
                yb, mb, sb, rb, ub = b4_meta[fam]
                zs = dict(rows=rb, y=yb, mol=mb, solv=sb, unseen_in_fluodb=ub)
                for sd in seeds:
                    zs[f"Chemprop_v2_s{sd}"] = by_sd[sd][f"B4_zeroshot_{fam}"]
                zs["Chemprop_v2"] = np.mean([by_sd[sd][f"B4_zeroshot_{fam}"] for sd in seeds], axis=0)
                np.savez_compressed(PRED_DIR / f"B4_zeroshot_{fam}_chemprop_{task}.npz", **zs)
            print(f"[chemprop] B3 + B4-zeroshot {task} done ({time.time() - t0:.1f}s): R_MAE={np.abs(save_b3['R_Chemprop_v2'] - y[R3]).mean():.4f}", flush=True)

        # --- B1 & B2 5-Fold ---
        for btag, sp_prefix in [("B1", "B1_scaffold_5fold"), ("B2", "B2_pi_core_5fold")]:
            out_p = PRED_DIR / f"{btag}_chemprop_{task}.npz"
            if out_p.exists():
                continue
            tb = time.time()
            sp_z = np.load(SPLIT_DIR / f"{sp_prefix}_{task}.npz", allow_pickle=False)
            fold_save = {}
            for k in range(5):
                Pk, Qk, Rk = sp_z[f"P_{k}"], sp_z[f"Q_{k}"], sp_z[f"R_{k}"]
                pred_rk = train_eval_chemprop_split(
                    bank, dye_smis, solv_smis, y, Pk, Qk,
                    {"Rk": (dye_smis, solv_smis, Rk)}, is_wl=is_wl, seed=42 + k
                )["Rk"]
                fold_save[f"rows_{k}"] = Rk
                fold_save[f"y_{k}"] = y[Rk]
                fold_save[f"mol_{k}"] = mol_ids[Rk]
                fold_save[f"solv_{k}"] = solv_ids[Rk]
                fold_save[f"f{k}_Chemprop_v2"] = pred_rk
            np.savez_compressed(out_p, **fold_save)
            m5 = np.mean([np.abs(fold_save[f"f{k}_Chemprop_v2"] - fold_save[f"y_{k}"]).mean() for k in range(5)])
            print(f"[chemprop] {btag} 5-fold {task} done ({time.time() - tb:.1f}s): 5f_MAE={m5:.4f}", flush=True)

        # --- B4 Intra-Family 5-Fold ---
        for fam in ("xanthene", "cyanine"):
            out_f = PRED_DIR / f"B4_5fold_{fam}_chemprop_{task}.npz"
            if out_f.exists():
                continue
            yf_all = b4_s[f"{fam}_{task}"].astype(np.float64)
            decs = b4_s[f"{fam}_scaffold_decile"]
            d_f = [str(s) for s in b4_s[f"{fam}_smiles"]]
            s_f = [str(s) for s in b4_s[f"{fam}_solvent"]]
            mf, svf = b4_z[f"{fam}_molecule_id"], b4_z[f"{fam}_solvent_id"]
            fin_idx = np.flatnonzero(np.isfinite(yf_all))
            fam_save = {}
            for k in range(5):
                r_m = np.isin(decs[fin_idx], [2 * k, 2 * k + 1])
                q_m = decs[fin_idx] == ((2 * k + 2) % 10)
                p_m = ~(r_m | q_m)
                Pk, Qk, Rk = fin_idx[p_m], fin_idx[q_m], fin_idx[r_m]
                pr = train_eval_chemprop_split(bank, d_f, s_f, yf_all, Pk, Qk, {"Rk": (d_f, s_f, Rk)}, is_wl=is_wl, seed=42 + k)["Rk"]
                fam_save[f"rows_{k}"] = Rk
                fam_save[f"y_{k}"] = yf_all[Rk]
                fam_save[f"mol_{k}"] = mf[Rk]
                fam_save[f"solv_{k}"] = svf[Rk]
                fam_save[f"f{k}_Chemprop_v2"] = pr
            np.savez_compressed(out_f, **fam_save)
            m5 = np.mean([np.abs(fam_save[f"f{k}_Chemprop_v2"] - fam_save[f"y_{k}"]).mean() for k in range(5)])
            print(f"[chemprop] B4 5-fold {fam} {task} done: 5f_MAE={m5:.4f}", flush=True)

    print("CHEMPROP_V2_SUITE_COMPLETE", flush=True)


if __name__ == "__main__":
    run_all()
