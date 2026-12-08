"""From-Scratch Dual-Molecule 2D GNN Suite (`AttentiveFP`, `Dual_GCN`, `Dual_GIN`).

Trains and evaluates on identical splits (`B3` 3 seeds + `B4` Zero-Shot, `B1` 5-fold, `B2` 5-fold,
`B4` 5-fold, B1–B4 protocols):
  1. `AttentiveFP` : Verbatim `GraphFingerprintsModel` from Song et al. (*Fluor-Predictor*, *JCIM* 2025:
                     solute `AttentiveFPGNN` + `AttentiveFPReadout` + 1024-bit solvent Morgan FP)
  2. `Dual_GCN`    : Dual-branch Graph Convolutional Network (*DLOS* *JACS Au* 2021 paradigm: solute GCN + solvent GCN)
  3. `Dual_GIN`    : Dual-branch Edge-Aware Graph Isomorphism Network (GINEConv over 74D atom + 12D bond features)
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
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import dgl
import dgl.function as fn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from dgllife.utils import (
    smiles_to_bigraph,
    AttentiveFPAtomFeaturizer,
    AttentiveFPBondFeaturizer,
    CanonicalAtomFeaturizer,
    CanonicalBondFeaturizer,
)
from dgllife.model.gnn import AttentiveFPGNN, GCN
from dgllife.model.readout import AttentiveFPReadout, WeightedSumAndMax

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


class DGLFeatureBank:
    """One-time RAM cache for AttentiveFP graphs, Canonical graphs (with self-loops & edges), and 1024-bit Morgan FPs."""

    def __init__(self):
        self.afp_atom = AttentiveFPAtomFeaturizer(atom_data_field="hv")
        self.afp_bond = AttentiveFPBondFeaturizer(bond_data_field="he", self_loop=False)
        self.can_atom = CanonicalAtomFeaturizer(atom_data_field="h")
        self.can_bond = CanonicalBondFeaturizer(bond_data_field="e", self_loop=True)
        self.afp_graphs: dict[str, dgl.DGLGraph] = {}
        self.can_graphs: dict[str, dgl.DGLGraph] = {}
        self.morgan1024: dict[str, np.ndarray] = {}

    def get_afp(self, smi: str) -> dgl.DGLGraph:
        s = str(smi) or "CC"
        g = self.afp_graphs.get(s)
        if g is None:
            g = smiles_to_bigraph(s, add_self_loop=False, node_featurizer=self.afp_atom, edge_featurizer=self.afp_bond)
            if g is None or g.number_of_edges() == 0:
                g = smiles_to_bigraph("CC", add_self_loop=False, node_featurizer=self.afp_atom, edge_featurizer=self.afp_bond)
            self.afp_graphs[s] = g
        return g

    def get_can(self, smi: str) -> dgl.DGLGraph:
        s = str(smi) or "C"
        g = self.can_graphs.get(s)
        if g is None:
            g = smiles_to_bigraph(s, add_self_loop=True, node_featurizer=self.can_atom, edge_featurizer=self.can_bond)
            if g is None:
                g = smiles_to_bigraph("C", add_self_loop=True, node_featurizer=self.can_atom, edge_featurizer=self.can_bond)
            self.can_graphs[s] = g
        return g

    def get_morgan(self, smi: str) -> np.ndarray:
        s = str(smi) or "C"
        fp = self.morgan1024.get(s)
        if fp is None:
            m = Chem.MolFromSmiles(s) or Chem.MolFromSmiles("C")
            fp = np.array(list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)), dtype=np.float32)
            self.morgan1024[s] = fp
        return fp

    def warm_dyes(self, smis):
        for s in set(smis):
            if s:
                self.get_afp(str(s))
                self.get_can(str(s))

    def warm_solvents(self, smis):
        for s in set(smis):
            if s:
                self.get_can(str(s))
                self.get_morgan(str(s))


# 1. Verbatim Song et al. (*JCIM* 2025 Fluor-Predictor) `GraphFingerprintsModel`
class FluorPredictorAttentiveFP(nn.Module):
    def __init__(self, node_feat_size: int = 39, edge_feat_size: int = 11, fp_size: int = 1024, graph_feat_size: int = 256):
        super().__init__()
        self.e_feats = edge_feat_size
        self.gnn = AttentiveFPGNN(
            node_feat_size=node_feat_size,
            edge_feat_size=edge_feat_size,
            num_layers=2,
            graph_feat_size=graph_feat_size,
            dropout=0.25,
        )
        self.readout = AttentiveFPReadout(feat_size=graph_feat_size, num_timesteps=2, dropout=0.25)
        self.fp_fc = nn.Sequential(
            nn.Linear(fp_size, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, graph_feat_size),
        )
        self.predict = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(graph_feat_size * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, g_dye: dgl.DGLGraph, solv_fp: torch.Tensor) -> torch.Tensor:
        nf = g_dye.ndata["hv"]
        ef = g_dye.edata["he"] if "he" in g_dye.edata else torch.zeros((g_dye.number_of_edges(), self.e_feats), device=nf.device)
        h = self.gnn(g_dye, nf, ef)
        gf = self.readout(g_dye, h)
        sf = self.fp_fc(solv_fp)
        return self.predict(torch.cat([gf, sf], dim=-1)).squeeze(-1)


# 2. Dual-Branch GCN (*DLOS* paradigm)
class DualGCNModel(nn.Module):
    def __init__(self, in_feats: int = 74):
        super().__init__()
        self.gcn_d = GCN(in_feats, hidden_feats=[128, 128, 128], activation=[F.relu] * 3, dropout=[0.10] * 3)
        self.ro_d = WeightedSumAndMax(128)
        self.gcn_s = GCN(in_feats, hidden_feats=[64, 64], activation=[F.relu] * 2, dropout=[0.10] * 2)
        self.ro_s = WeightedSumAndMax(64)
        self.head = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )

    def forward(self, g_d: dgl.DGLGraph, g_s: dgl.DGLGraph) -> torch.Tensor:
        hd = self.ro_d(g_d, self.gcn_d(g_d, g_d.ndata["h"]))
        hs = self.ro_s(g_s, self.gcn_s(g_s, g_s.ndata["h"]))
        return self.head(torch.cat([hd, hs], dim=-1)).squeeze(-1)


# 3. Dual-Branch GINE (Edge-Aware Graph Isomorphism Network, Xu et al. / Hu et al.)
class GINELayer(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.10):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, g: dgl.DGLGraph, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        with g.local_scope():
            g.ndata["h"] = h
            g.edata["e"] = e
            g.update_all(fn.u_add_e("h", "e", "m"), fn.sum("m", "neigh"))
            msg = F.relu(g.ndata["neigh"])
            return h + self.mlp((1.0 + self.eps) * h + msg)


class GINEBranch(nn.Module):
    def __init__(self, node_in: int = 74, edge_in: int = 13, dim: int = 128, n_layers: int = 3):
        super().__init__()
        self.n_proj = nn.Linear(node_in, dim)
        self.e_proj = nn.Linear(edge_in, dim)
        self.layers = nn.ModuleList([GINELayer(dim) for _ in range(n_layers)])
        self.ro = WeightedSumAndMax(dim)

    def forward(self, g: dgl.DGLGraph) -> torch.Tensor:
        h = F.gelu(self.n_proj(g.ndata["h"]))
        e = F.gelu(self.e_proj(g.edata["e"]))
        for layer in self.layers:
            h = layer(g, h, e)
        return self.ro(g, h)


class DualGINModel(nn.Module):
    def __init__(self, node_in: int = 74, edge_in: int = 13):
        super().__init__()
        self.dye_enc = GINEBranch(node_in, edge_in, dim=128, n_layers=3)
        self.solv_enc = GINEBranch(node_in, edge_in, dim=64, n_layers=2)
        self.head = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )

    def forward(self, g_d: dgl.DGLGraph, g_s: dgl.DGLGraph) -> torch.Tensor:
        return self.head(torch.cat([self.dye_enc(g_d), self.solv_enc(g_s)], dim=-1)).squeeze(-1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _IdxDataset(Dataset):
    def __init__(self, rows: np.ndarray):
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> int:
        return int(self.rows[i])


def train_eval_single_gnn(
    arch_name: str,
    bank: DGLFeatureBank,
    dye_smis: list[str],
    solv_smis: list[str],
    y: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    eval_sets: dict[str, tuple[list[str], list[str], np.ndarray]],
    is_wl: bool,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, np.ndarray]:
    set_seed(seed)
    y_mean = float(y[P].mean())
    y_std = max(1e-4, float(y[P].std()))
    y_z = ((y - y_mean) / y_std).astype(np.float32)

    n_afp_n = bank.afp_atom.feat_size("hv")
    n_afp_e = bank.afp_bond.feat_size("he")
    n_can_n = bank.can_atom.feat_size("h")
    n_can_e = bank.can_bond.feat_size("e")

    if arch_name == "AttentiveFP":
        model = FluorPredictorAttentiveFP(n_afp_n, n_afp_e, 1024, 256).to(device)
    elif arch_name == "Dual_GCN":
        model = DualGCNModel(n_can_n).to(device)
    elif arch_name == "Dual_GIN":
        model = DualGINModel(n_can_n, n_can_e).to(device)
    else:
        raise ValueError(arch_name)

    small_ds = len(P) < 1500
    batch_size = 32 if small_ds else 256
    max_epochs = 65 if small_ds else 40
    eval_every = 1 if small_ds else 2
    patience_evals = 12 if small_ds else 5

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3 if not small_ds else 1e-3, weight_decay=1e-4)

    def build_batch_tuple(batch_rows, d_list: list[str], s_list: list[str], with_y: bool = False):
        if arch_name == "AttentiveFP":
            bg = dgl.batch([bank.get_afp(d_list[int(r)]) for r in batch_rows]).to(device)
            sfp = torch.from_numpy(np.stack([bank.get_morgan(s_list[int(r)]) for r in batch_rows])).to(device)
            if with_y:
                return bg, sfp, torch.from_numpy(y_z[batch_rows]).to(device)
            return bg, sfp
        bg_d = dgl.batch([bank.get_can(d_list[int(r)]) for r in batch_rows]).to(device)
        bg_s = dgl.batch([bank.get_can(s_list[int(r)]) for r in batch_rows]).to(device)
        if with_y:
            return bg_d, bg_s, torch.from_numpy(y_z[batch_rows]).to(device)
        return bg_d, bg_s

    # Pre-collate K=4 independent random mini-batch partitions on GPU once (~150 MB total VRAM, ~15x faster!)
    rng_p = np.random.default_rng(seed + 505)
    n_parts = 4
    cached_partitions = []
    for _ in range(n_parts):
        perm = rng_p.permutation(P)
        batches = []
        for st in range(0, len(perm), batch_size):
            sub = perm[st:st + batch_size]
            if len(sub) >= 2:
                batches.append(build_batch_tuple(sub, dye_smis, solv_smis, with_y=True))
        cached_partitions.append(batches)

    q_batches = [
        build_batch_tuple(Q[st:st + 512], dye_smis, solv_smis, with_y=False)
        for st in range(0, len(Q), 512)
    ]

    @torch.no_grad()
    def pred_q_fast() -> np.ndarray:
        model.eval()
        chunks = [model(b1, b2).detach().cpu().numpy() for b1, b2 in q_batches]
        raw = np.concatenate(chunks, axis=0) * y_std + y_mean
        return raw if is_wl else np.clip(raw, 0.0, 1.0)

    @torch.no_grad()
    def pred_rows(d_list: list[str], s_list: list[str], idx: np.ndarray) -> np.ndarray:
        model.eval()
        chunks = []
        for st in range(0, len(idx), 512):
            b1, b2 = build_batch_tuple(idx[st:st + 512], d_list, s_list, with_y=False)
            chunks.append(model(b1, b2).detach().cpu().numpy())
        raw = np.concatenate(chunks, axis=0) * y_std + y_mean
        return raw if is_wl else np.clip(raw, 0.0, 1.0)

    best_q = float("inf")
    best_w = copy.deepcopy(model.state_dict())
    bad = 0
    base_lr = 1.2e-3 if not small_ds else 1e-3

    for ep in range(1, max_epochs + 1):
        lr_f = ep / 2.0 if ep <= 2 else 0.03 + 0.485 * (1.0 + math.cos(math.pi * (ep - 2) / max(1, max_epochs - 2)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * lr_f
        model.train()
        part = cached_partitions[(ep - 1) % n_parts]
        order = rng_p.permutation(len(part))
        for bi in order:
            b1, b2, yb_d = part[int(bi)]
            opt.zero_grad(set_to_none=True)
            p_z = model(b1, b2)
            loss = F.mse_loss(p_z, yb_d) if arch_name == "AttentiveFP" else F.smooth_l1_loss(p_z, yb_d, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        if ep % eval_every == 0 or ep == max_epochs:
            qp = pred_q_fast()
            q_mae = float(np.abs(qp - y[Q]).mean())
            if q_mae < best_q - 1e-6:
                best_q = q_mae
                best_w = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience_evals:
                    break

    del cached_partitions, q_batches
    model.load_state_dict(best_w, strict=True)
    res_out = {etag: pred_rows(de, se, re) for etag, (de, se, re) in eval_sets.items()}
    del model
    torch.cuda.empty_cache()
    return res_out


def fit_predict_all_dgl(bank, dye_smis, solv_smis, y, P, Q, eval_sets, is_wl: bool, seed: int = 42):
    out = {etag: {} for etag in eval_sets}
    for arch in ("AttentiveFP", "Dual_GCN", "Dual_GIN"):
        res = train_eval_single_gnn(arch, bank, dye_smis, solv_smis, y, P, Q, eval_sets, is_wl=is_wl, seed=seed)
        for etag, arr in res.items():
            out[etag][arch] = arr
    return out


def main():
    bank = DGLFeatureBank()
    b4_s = np.load(SPLIT_DIR / "B4_external_families.npz", allow_pickle=False)
    b4_z = np.load(CACHE_DIR / "b4_features.npz", allow_pickle=False)
    for fam in ("xanthene", "cyanine"):
        bank.warm_dyes(b4_s[f"{fam}_smiles"])
        bank.warm_solvents(b4_s[f"{fam}_solvent"])

    m_names = ("AttentiveFP", "Dual_GCN", "Dual_GIN")

    for task in ("abs", "emi", "plqy"):
        is_wl = task in ("abs", "emi")
        raw_z = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        ex = np.load(EXCL_DIR / f"{task}_exclusions.npz", allow_pickle=False)["excluded"]
        zf = np.load(PROC_DIR / f"protected_fluo_{task}.npz", allow_pickle=False)
        y = zf["y"].astype(np.float64)
        mol_ids, solv_ids = zf["molecule_id"], zf["solvent_id"]
        P3, Q3, R3 = zf["P"], zf["Q"], zf["R"]

        raw_smis_arr = raw_z["smiles"]
        raw_solvs_arr = raw_z["solvent"]
        dye_smis = ["" if ex[i] else str(raw_smis_arr[i]) for i in range(len(ex))]
        solv_smis = [str(raw_solvs_arr[i]) for i in range(len(ex))]
        bank.warm_dyes(dye_smis)
        bank.warm_solvents(solv_smis)

        # 1. B3 (3 seeds) + B4 Zero-Shot
        b3_out = PRED_DIR / f"B3_dgl_gnn_{task}.npz"
        if not b3_out.exists():
            t0 = time.time()
            ev = {"B3_R": (dye_smis, solv_smis, R3), "B3_Q": (dye_smis, solv_smis, Q3)}
            b4_meta = {}
            for fam in ("xanthene", "cyanine"):
                yf = b4_s[f"{fam}_{task}"]
                fin = np.flatnonzero(np.isfinite(yf))
                ev[f"B4_zeroshot_{fam}"] = ([str(s) for s in b4_s[f"{fam}_smiles"]], [str(s) for s in b4_s[f"{fam}_solvent"]], fin)
                b4_meta[fam] = (yf[fin], b4_z[f"{fam}_molecule_id"][fin], b4_z[f"{fam}_solvent_id"][fin], fin, b4_s[f"{fam}_unseen_in_fluodb"][fin])

            seeds = (42, 43, 44)
            by_sd = {sd: fit_predict_all_dgl(bank, dye_smis, solv_smis, y, P3, Q3, ev, is_wl=is_wl, seed=sd) for sd in seeds}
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
                np.savez_compressed(PRED_DIR / f"B4_zeroshot_{fam}_dgl_gnn_{task}.npz", **zs)
            print(f"[dgl_gnn] B3 + B4-zeroshot {task} done ({time.time() - t0:.1f}s): " +
                  ", ".join(f"{m}:{np.abs(s_b3[f'R_{m}'] - y[R3]).mean():.4f}" for m in m_names), flush=True)

        # 2. B1 & B2 5-Fold
        for btag, sp_prefix in [("B1", "B1_scaffold_5fold"), ("B2", "B2_pi_core_5fold")]:
            out_p = PRED_DIR / f"{btag}_dgl_gnn_{task}.npz"
            if out_p.exists():
                continue
            tb = time.time()
            sp_z = np.load(SPLIT_DIR / f"{sp_prefix}_{task}.npz", allow_pickle=False)
            fold_s = {}
            for k in range(5):
                Pk, Qk, Rk = sp_z[f"P_{k}"], sp_z[f"Q_{k}"], sp_z[f"R_{k}"]
                rk_res = fit_predict_all_dgl(bank, dye_smis, solv_smis, y, Pk, Qk, {"Rk": (dye_smis, solv_smis, Rk)}, is_wl=is_wl, seed=42 + k)["Rk"]
                fold_s[f"rows_{k}"] = Rk
                fold_s[f"y_{k}"] = y[Rk]
                fold_s[f"mol_{k}"] = mol_ids[Rk]
                fold_s[f"solv_{k}"] = solv_ids[Rk]
                for m, arr in rk_res.items():
                    fold_s[f"f{k}_{m}"] = arr
            np.savez_compressed(out_p, **fold_s)
            print(f"[dgl_gnn] {btag} 5-fold {task} done ({time.time() - tb:.1f}s): " +
                  ", ".join(f"{m}:{np.mean([np.abs(fold_s[f'f{k}_{m}'] - fold_s[f'y_{k}']).mean() for k in range(5)]):.4f}" for m in m_names), flush=True)

        # 3. B4 Intra-Family 5-Fold
        for fam in ("xanthene", "cyanine"):
            out_f = PRED_DIR / f"B4_5fold_{fam}_dgl_gnn_{task}.npz"
            if out_f.exists():
                continue
            yf_all = b4_s[f"{fam}_{task}"].astype(np.float64)
            decs = b4_s[f"{fam}_scaffold_decile"]
            d_f = [str(s) for s in b4_s[f"{fam}_smiles"]]
            s_f = [str(s) for s in b4_s[f"{fam}_solvent"]]
            mf, svf = b4_z[f"{fam}_molecule_id"], b4_z[f"{fam}_solvent_id"]
            fin_idx = np.flatnonzero(np.isfinite(yf_all))
            fam_s = {}
            for k in range(5):
                r_m = np.isin(decs[fin_idx], [2 * k, 2 * k + 1])
                q_m = decs[fin_idx] == ((2 * k + 2) % 10)
                p_m = ~(r_m | q_m)
                Pk, Qk, Rk = fin_idx[p_m], fin_idx[q_m], fin_idx[r_m]
                rk_res = fit_predict_all_dgl(bank, d_f, s_f, yf_all, Pk, Qk, {"Rk": (d_f, s_f, Rk)}, is_wl=is_wl, seed=42 + k)["Rk"]
                fam_s[f"rows_{k}"] = Rk
                fam_s[f"y_{k}"] = yf_all[Rk]
                fam_s[f"mol_{k}"] = mf[Rk]
                fam_s[f"solv_{k}"] = svf[Rk]
                for m, arr in rk_res.items():
                    fam_s[f"f{k}_{m}"] = arr
            np.savez_compressed(out_f, **fam_s)
            print(f"[dgl_gnn] B4 5-fold {fam} {task} done.", flush=True)

    print("DGL_GNN_SUITE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
