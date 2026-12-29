"""Scaffold-disjoint Chemprop v2 D-MPNN surrogate for vacuum TD-DFT excitation energies (`E1`/`E4`).

Prepares leakage-free per-fold UVVisML splits (excluding the 2,602 sealed prospective dyes, all FluoDB dye
identities, and the union of downstream absorption and emission validation/test Murcko scaffolds for each B1 fold),
trains three-seed single-molecule Chemprop v2 D-MPNN ensembles without fallback substitution, evaluates outer
test-scaffold accuracy, and exports row-aligned surrogate predictions (`b1_row_aligned_surrogate_ev.npz`) for
`scripts/train_transformer.py --arch KPGT_Fair_Concat --electronic-mode E1` (or `E4`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
from functools import lru_cache
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbitalsolv.backbone import resolve_data_root  # noqa: E402
from orbitalsolv.integrity import SPLITS, identity_hash  # noqa: E402

RDLogger.DisableLog("rdApp.*")


@lru_cache(None)
def canon_smiles(raw: str) -> str | None:
    mol = Chem.MolFromSmiles(str(raw).strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


@lru_cache(None)
def murcko_key(c_smi: str) -> str:
    mol = Chem.MolFromSmiles(c_smi)
    if mol is None:
        return f"RAW:{c_smi}"
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    if not scaf:
        return f"ACYCLIC:{c_smi}"
    ms = Chem.MolFromSmiles(scaf)
    return Chem.MolToSmiles(ms, canonical=True) if ms is not None else scaf


def scaffold_90_10_split(smiles_list: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic ~90/10 train/val partition grouped strictly by Murcko scaffold."""
    scaf_to_idx: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        scaf_to_idx[murcko_key(smi)].append(idx)

    sorted_scafs = sorted(
        scaf_to_idx.keys(),
        key=lambda g: (-len(scaf_to_idx[g]), hashlib.sha256(f"{seed}:{g}".encode("utf-8")).hexdigest()),
    )
    bin_loads = np.zeros(10, dtype=np.int64)
    bin_tie = np.random.default_rng(seed).permutation(10)
    tr, va = [], []
    for g in sorted_scafs:
        b = min(range(10), key=lambda x: (int(bin_loads[x]), int(bin_tie[x])))
        rows = scaf_to_idx[g]
        bin_loads[b] += len(rows)
        (va if b == 0 else tr).extend(rows)
    return np.sort(np.asarray(tr, dtype=np.int64)), np.sort(np.asarray(va, dtype=np.int64))


def load_uvvisml_table(uv_dir: Path) -> tuple[list[str], np.ndarray]:
    """Load UVVisML `highest_tddft_peak` (`wB97X-D3`) CSV splits and merge duplicate canonical SMILES by mean."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for fn in ("smiles_target_train.csv", "smiles_target_val.csv", "smiles_target_test.csv"):
        fp = uv_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing UVVisML split file: {fp}")
        with fp.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                val = float(row["energy_max_osc"])
                cs = canon_smiles(row["smiles"])
                if math.isfinite(val) and cs is not None:
                    grouped[cs].append(val)
    smiles_sorted = sorted(grouped.keys())
    energies = np.asarray([float(np.mean(grouped[s])) for s in smiles_sorted], dtype=np.float64)
    return smiles_sorted, energies


def load_fluodb_smiles(raw_fluodb_dir: Path, task: str) -> list[str]:
    """Load raw FluoDB `{task}_{train,valid,test}.csv` row-aligned SMILES."""
    rows: list[str] = []
    for part in ("train", "valid", "test"):
        fp = raw_fluodb_dir / f"{task}_{part}.csv"
        with fp.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            col = "Chromophore" if "Chromophore" in (reader.fieldnames or []) else "smiles"
            for r in reader:
                cs = canon_smiles(r[col])
                rows.append(cs if cs is not None else str(r[col]).strip())
    return rows


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_export(args: argparse.Namespace) -> None:
    from chemprop import data, featurizers, models, nn as cpnn

    data_root = resolve_data_root(args.data_root)
    raw_fluodb = data_root / "raw" / "FluoDB"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    uv_smiles, uv_ev = load_uvvisml_table(Path(args.uvvisml_dir))
    uv_lookup = dict(zip(uv_smiles, uv_ev.tolist()))

    id_npz = np.load(SPLITS / "identity_hashes.npz", allow_pickle=False)
    sealed_hashes = set(id_npz["sealed_sha256"].tolist())

    task_smiles = {t: load_fluodb_smiles(raw_fluodb, t) for t in ("abs", "emi")}
    fluodb_all_dyes: set[str] = set()
    fold_qr_scafs: dict[int, set[str]] = {k: set() for k in range(5)}

    for t in ("abs", "emi"):
        ex = np.load(SPLITS / "exclusions" / f"{t}_exclusions.npz")["excluded"].astype(bool)
        sp = np.load(SPLITS / f"B1_scaffold_5fold_{t}.npz", allow_pickle=False)
        for idx, smi in enumerate(task_smiles[t]):
            if not ex[idx]:
                fluodb_all_dyes.add(smi)
        for k in range(5):
            qr = np.concatenate([sp[f"Q_{k}"], sp[f"R_{k}"]])
            fold_qr_scafs[k].update(murcko_key(task_smiles[t][int(r)]) for r in qr)

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=featurizers.MultiHotAtomFeaturizer.v1()
    )
    mg_cache: dict[str, object | None] = {}

    def get_mg(smi: str):
        if smi not in mg_cache:
            mol = Chem.MolFromSmiles(smi)
            mg_cache[smi] = featurizer(mol) if (mol is not None and mol.GetNumAtoms() > 0) else None
        return mg_cache[smi]

    @torch.no_grad()
    def predict_smiles(model, smiles_seq: list[str], y_mean: float, y_std: float) -> np.ndarray:
        model.eval()
        out = np.full(len(smiles_seq), np.nan, dtype=np.float64)
        valid = [(i, get_mg(s)) for i, s in enumerate(smiles_seq)]
        valid = [(i, mg) for i, mg in valid if mg is not None]
        for st in range(0, len(valid), 256):
            chunk = valid[st : st + 256]
            bmg = data.BatchMolGraph([mg for _, mg in chunk])
            bmg.to(args.device)
            pz = model(bmg, None, None).squeeze(-1).detach().cpu().numpy().astype(np.float64)
            out[[i for i, _ in chunk]] = pz * y_std + y_mean
        return out

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    export_arrays: dict[str, np.ndarray] = {}
    fold_summaries = []

    for k in range(5):
        cand_idx = [
            i for i, s in enumerate(uv_smiles)
            if identity_hash(s) not in sealed_hashes
            and s not in fluodb_all_dyes
            and murcko_key(s) not in fold_qr_scafs[k]
        ]
        cand_smiles = [uv_smiles[i] for i in cand_idx]
        cand_y = uv_ev[cand_idx]
        tr_i, va_i = scaffold_90_10_split(cand_smiles, seed=20261229 + k)
        tr_smiles = [cand_smiles[i] for i in tr_i]
        va_smiles = [cand_smiles[i] for i in va_i]
        tr_y, va_y = cand_y[tr_i], cand_y[va_i]
        tr_mgs = [get_mg(s) for s in tr_smiles]
        y_mean, y_std = float(tr_y.mean()), max(1e-6, float(tr_y.std()))
        tr_yz = ((tr_y - y_mean) / y_std).astype(np.float32)

        models_k = []
        for sd in seeds:
            set_seed(sd)
            mp = cpnn.BondMessagePassing(d_v=featurizer.atom_fdim, d_e=featurizer.bond_fdim, d_h=300, depth=3, dropout=0.10)
            ffn = cpnn.RegressionFFN(n_tasks=1, input_dim=mp.output_dim, hidden_dim=300, n_layers=2, dropout=0.10)
            model = models.MPNN(mp, cpnn.MeanAggregation(), ffn, batch_norm=False).to(args.device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
            rng = np.random.default_rng(sd + 1009)
            best_mae, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0

            for ep in range(1, args.max_epochs + 1):
                lr_mult = (ep / 2.0) if ep <= 2 else (0.03 + 0.485 * (1.0 + math.cos(math.pi * (ep - 2) / max(1, args.max_epochs - 2))))
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * lr_mult
                model.train()
                perm = rng.permutation(len(tr_mgs))
                for st in range(0, len(tr_mgs), args.batch_size):
                    sub = perm[st : st + args.batch_size]
                    if len(sub) < 2:
                        continue
                    opt.zero_grad(set_to_none=True)
                    bmg = data.BatchMolGraph([tr_mgs[int(j)] for j in sub])
                    bmg.to(args.device)
                    loss = F.mse_loss(model(bmg, None, None).squeeze(-1), torch.from_numpy(tr_yz[sub]).to(args.device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                va_pred = predict_smiles(model, va_smiles, y_mean, y_std)
                va_mae = float(np.nanmean(np.abs(va_pred - va_y)))
                if va_mae < best_mae - 1e-6:
                    best_mae, best_state, bad = va_mae, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
            model.load_state_dict(best_state)
            models_k.append((model, y_mean, y_std))

        va_ens = np.mean([predict_smiles(m, va_smiles, ym, ys) for m, ym, ys in models_k], axis=0)
        for t in ("abs", "emi"):
            uniq = sorted(set(task_smiles[t]))
            uniq_pred = np.mean([predict_smiles(m, uniq, ym, ys) for m, ym, ys in models_k], axis=0)
            s_to_p = dict(zip(uniq, uniq_pred.tolist()))
            export_arrays[f"{t}_f{k}_pred_ev"] = np.asarray([s_to_p[s] for s in task_smiles[t]], dtype=np.float32)

        sp_abs = np.load(SPLITS / "B1_scaffold_5fold_abs.npz", allow_pickle=False)
        test_dyes = sorted({task_smiles["abs"][int(r)] for r in sp_abs[f"R_{k}"] if task_smiles["abs"][int(r)] in uv_lookup})
        outer_true = np.asarray([uv_lookup[s] for s in test_dyes], dtype=np.float64)
        outer_pred = np.mean([predict_smiles(m, test_dyes, ym, ys) for m, ym, ys in models_k], axis=0)
        fold_summaries.append({
            "fold": k,
            "n_train": int(len(tr_smiles)),
            "n_val": int(len(va_smiles)),
            "val_mae_ev": round(float(np.mean(np.abs(va_ens - va_y))), 5),
            "n_outer_test_dyes_with_qc": int(len(test_dyes)),
            "outer_test_mae_ev": round(float(np.mean(np.abs(outer_pred - outer_true))), 5),
        })

    out_npz = out_dir / "b1_row_aligned_surrogate_ev.npz"
    np.savez_compressed(out_npz, **export_arrays)
    (out_dir / "surrogate_summary.json").write_text(json.dumps({"folds": fold_summaries}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_npz}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train scaffold-disjoint Chemprop v2 TD-DFT surrogates for B1 E1/E4.")
    ap.add_argument("--uvvisml-dir", required=True, help="Directory containing UVVisML `smiles_target_{train,val,test}.csv`.")
    ap.add_argument("--data-root", default=None, help="OrbitalSolv-Net runtime data directory (default `./data`).")
    ap.add_argument("--output-dir", default="runs/surrogates")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--max-epochs", type=int, default=45)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train_and_export(ap.parse_args())


if __name__ == "__main__":
    main()
