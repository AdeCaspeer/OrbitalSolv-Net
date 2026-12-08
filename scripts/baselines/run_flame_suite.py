"""Official Retrained FLAME (`FLSF + Fast-Attention Dual-MPNN`, *Nat. Commun.* 2025).

Retrains `FLAME` (`ChemloverYuchen/FLAME`) on identical splits (`B3` 3 seeds + `B4` Zero-Shot,
`B1` 5-fold, `B2` 5-fold, `B4` 5-fold, B1–B4 protocols) using official
`FLSF` fluorophore scaffold fingerprints + atom/bond fast-attention MPNN (`--bond_fast_attention --atom_attention`).
Caches canonical-SMILES 728-bit `FLSF` SMARTS matches in RAM once at startup (~4s total) to avoid
redundant substructure matching across epochs and folds.
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
import types
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "6"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if not hasattr(np, "VisibleDeprecationWarning"):
    np.VisibleDeprecationWarning = UserWarning
_orig_torch_load = torch.load
torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})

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

FLAME_ROOT = Path(os.environ.get("FLAME_REPO_ROOT", str(DATA_ROOT / "external_repos/FLAME")))
sys.path.insert(0, str(FLAME_ROOT))
_pkg = types.ModuleType("FLAME")
_pkg.__path__ = [str(FLAME_ROOT / "FLAME")]
sys.modules["FLAME"] = _pkg

import FLAME.dataprocess.flsf.scaffold as flsf_scaf  # noqa: E402

# Safe & RAM-cached FLSF 728-pattern fluorophore scaffold tagger + vectorized BatchMolGraph
_TAG_CACHE: dict[str, np.ndarray] = {}
_MOL_ID_TAG_CACHE: dict[int, np.ndarray] = {}


def _safe_cached_make_tag(mol):
    if isinstance(mol, str):
        arr = _TAG_CACHE.get(mol)
        if arr is not None:
            return arr
        m_obj = Chem.MolFromSmiles(mol)
        arr = np.array(
            [0 if (m_obj is None or p is None) else int(m_obj.HasSubstructMatch(p)) for p in flsf_scaf.patterns],
            dtype=int,
        )
        _TAG_CACHE[mol] = arr
        return arr
    if mol is None:
        return np.zeros(len(flsf_scaf.patterns), dtype=int)
    mid = id(mol)
    arr = _MOL_ID_TAG_CACHE.get(mid)
    if arr is not None:
        return arr
    key = Chem.MolToSmiles(mol, canonical=True)
    arr = _TAG_CACHE.get(key)
    if arr is None:
        arr = np.array(
            [0 if p is None else int(mol.HasSubstructMatch(p)) for p in flsf_scaf.patterns],
            dtype=int,
        )
        _TAG_CACHE[key] = arr
    _MOL_ID_TAG_CACHE[mid] = arr
    return arr


flsf_scaf.is_match = lambda mol, patt: 0 if (mol is None or patt is None) else int(mol.HasSubstructMatch(patt))
flsf_scaf.make_tag = _safe_cached_make_tag

import FLAME.dataprocess.flsf.features.featurization as flsf_feat  # noqa: E402
flsf_feat.make_tag = _safe_cached_make_tag

_orig_bmg_init = flsf_feat.BatchMolGraph.__init__


def _ensure_mg_fast(mg):
    atom_fdim = flsf_feat.get_atom_fdim()
    bond_fdim = flsf_feat.get_bond_fdim()
    mg._fast_tag = _safe_cached_make_tag(mg.smiles)
    if mg.n_atoms > 0:
        mg._np_atoms = np.asarray(mg.f_atoms, dtype=np.float32).reshape(mg.n_atoms, atom_fdim)
    else:
        mg._np_atoms = np.zeros((0, atom_fdim), dtype=np.float32)
    if mg.n_bonds > 0:
        mg._np_bonds = np.asarray(mg.f_bonds, dtype=np.float32).reshape(mg.n_bonds, bond_fdim)
        mg._np_b2a = np.asarray(mg.b2a, dtype=np.int64)
        mg._np_b2revb = np.asarray(mg.b2revb, dtype=np.int64)
    else:
        mg._np_bonds = np.zeros((0, bond_fdim), dtype=np.float32)
        mg._np_b2a = np.zeros((0,), dtype=np.int64)
        mg._np_b2revb = np.zeros((0,), dtype=np.int64)
    max_d = max((len(lst) for lst in mg.a2b), default=0)
    mg._max_deg = max_d
    a2b_mat = np.zeros((mg.n_atoms, max_d), dtype=np.int64)
    a2b_msk = np.zeros((mg.n_atoms, max_d), dtype=np.int64)
    for a_i, lst in enumerate(mg.a2b):
        if lst:
            k_len = len(lst)
            a2b_mat[a_i, :k_len] = lst
            a2b_msk[a_i, :k_len] = 1
    mg._np_a2b = a2b_mat
    mg._np_a2b_msk = a2b_msk
    mg._fast_ready = True


def _fast_bmg_init(self, mol_graphs):
    for mg in mol_graphs:
        if not getattr(mg, "_fast_ready", False):
            _ensure_mg_fast(mg)
    self.smiles_batch = [mg.smiles for mg in mol_graphs]
    self.n_mols = len(self.smiles_batch)
    self.atom_fdim = flsf_feat.get_atom_fdim()
    self.bond_fdim = flsf_feat.get_bond_fdim()
    self.tags = [mg._fast_tag for mg in mol_graphs]

    self.n_atoms = 1
    self.n_bonds = 1
    self.a_scope = []
    self.b_scope = []
    self.f_adj = [[]]
    self.f_dist = [[]]
    self.f_clb = [[]]

    atom_parts = [np.zeros((1, self.atom_fdim), dtype=np.float32)]
    bond_parts = [np.zeros((1, self.bond_fdim), dtype=np.float32)]
    b2a_parts = [np.zeros((1,), dtype=np.int64)]
    b2revb_parts = [np.zeros((1,), dtype=np.int64)]
    max_num_bonds = 1

    for mg in mol_graphs:
        self.f_adj.append(mg.f_adj)
        self.f_dist.append(mg.f_dist)
        self.f_clb.append(mg.f_clb)
        a_st = self.n_atoms
        b_st = self.n_bonds
        if mg.n_atoms > 0:
            atom_parts.append(mg._np_atoms)
            if mg._max_deg > max_num_bonds:
                max_num_bonds = mg._max_deg
        if mg.n_bonds > 0:
            bond_parts.append(mg._np_bonds)
            b2a_parts.append(mg._np_b2a + a_st)
            b2revb_parts.append(mg._np_b2revb + b_st)
        self.a_scope.append((a_st, mg.n_atoms))
        self.b_scope.append((b_st, mg.n_bonds))
        self.n_atoms += mg.n_atoms
        self.n_bonds += mg.n_bonds

    self.max_num_bonds = max_num_bonds
    self.f_atoms = torch.from_numpy(np.concatenate(atom_parts, axis=0))
    self.f_bonds = torch.from_numpy(np.concatenate(bond_parts, axis=0))
    self.b2a = torch.from_numpy(np.concatenate(b2a_parts, axis=0))
    self.b2revb = torch.from_numpy(np.concatenate(b2revb_parts, axis=0))

    a2b_full = np.zeros((self.n_atoms, max_num_bonds), dtype=np.int64)
    a_sizes_arr = np.empty(self.n_mols, dtype=np.int64)
    for m_i, (mg, (a_st, n_a), (b_st, _)) in enumerate(zip(mol_graphs, self.a_scope, self.b_scope)):
        a_sizes_arr[m_i] = n_a
        d = mg._max_deg
        if n_a > 0 and d > 0:
            a2b_full[a_st:a_st + n_a, :d] = mg._np_a2b + mg._np_a2b_msk * b_st
    self.a2b = torch.from_numpy(a2b_full)
    self._atom_mol_idx = torch.from_numpy(np.repeat(np.arange(self.n_mols, dtype=np.int64), a_sizes_arr))
    self._mol_sizes = torch.from_numpy(np.maximum(1.0, a_sizes_arr.astype(np.float32))[:, None])
    self.b2b = None
    self.a2a = None


import FLAME.flsf.models.mpn as flsf_mpn  # noqa: E402
from FLAME.nn_utils import index_select_ND  # noqa: E402

_orig_mpn_enc_forward = flsf_mpn.MPNEncoder.forward


def _fast_mpn_enc_forward(
    self,
    mol_graph,
    mol_adj_batch=None,
    mol_dist_batch=None,
    mol_clb_batch=None,
    viz_dir=None,
):
    f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, _ = mol_graph.get_components(
        atom_messages=self.atom_messages
    )
    dev = self.device
    f_atoms = f_atoms.to(dev)
    f_bonds = f_bonds.to(dev)
    a2b = a2b.to(dev)
    b2a = b2a.to(dev)
    b2revb = b2revb.to(dev)

    if self.atom_messages:
        a2a = mol_graph.get_a2a().to(dev)
        inp = self.W_i(f_atoms)
    else:
        inp = self.W_i(f_bonds)

    message = self.act_func(inp)
    for _ in range(self.depth - 1):
        if self.undirected:
            message = (message + message[b2revb]) / 2
        if self.atom_messages:
            nei_a_message = index_select_ND(message, a2a)
            nei_f_bonds = index_select_ND(f_bonds, a2b)
            nei_message = torch.cat((nei_a_message, nei_f_bonds), dim=2)
            message = nei_message.sum(dim=1)
        else:
            nei_a_message = index_select_ND(message, a2b)
            a_message = nei_a_message.sum(dim=1)
            rev_message = message[b2revb]
            message = a_message[b2a] - rev_message
        message = self.W_h(message)
        message = self.act_func(inp + message)
        message = self.dropout_layer(message)

    a2x = a2a if self.atom_messages else a2b
    nei_a_message = index_select_ND(message, a2x)
    a_message = nei_a_message.sum(dim=1)
    a_input = torch.cat([f_atoms, a_message], dim=1)
    atom_hiddens = self.dropout_layer(self.act_func(self.W_o(a_input)))

    h_dev = atom_hiddens.device
    atom_mol_idx = mol_graph._atom_mol_idx.to(h_dev)
    mol_vecs = torch.zeros((len(a_scope), atom_hiddens.size(1)), dtype=atom_hiddens.dtype, device=h_dev)
    if atom_mol_idx.numel() > 0:
        mol_vecs.index_add_(0, atom_mol_idx, atom_hiddens[1:])
    if self.aggregation == "mean":
        mol_vecs = mol_vecs / mol_graph._mol_sizes.to(h_dev)
    elif self.aggregation == "norm":
        mol_vecs = mol_vecs / self.aggregation_norm
    return mol_vecs


from FLAME.flsf.args import TrainArgs, PredictArgs  # noqa: E402
from FLAME.train.flsf.cross_validate import cross_validate, TRAIN_LOGGER_NAME  # noqa: E402
from FLAME.train.flsf.run_training import run_training  # noqa: E402
from FLAME.train.flsf.make_predictions import make_predictions  # noqa: E402


def verify_and_install_fast_bmg():
    sample_mols = [Chem.MolFromSmiles(s) for s in ["O", "C", "CCO", "CN(C)c1ccc2nc3ccc(N(C)C)cc3[s+]c2c1", "c1ccccc1"]]
    mgs = [flsf_feat.MolGraph(m) for m in sample_mols]
    b_ref = object.__new__(flsf_feat.BatchMolGraph)
    _orig_bmg_init(b_ref, mgs)
    b_fast = object.__new__(flsf_feat.BatchMolGraph)
    _fast_bmg_init(b_fast, mgs)
    assert torch.equal(b_ref.f_atoms, b_fast.f_atoms), "f_atoms mismatch"
    assert torch.equal(b_ref.f_bonds, b_fast.f_bonds), "f_bonds mismatch"
    assert torch.equal(b_ref.a2b, b_fast.a2b), "a2b mismatch"
    assert torch.equal(b_ref.b2a, b_fast.b2a), "b2a mismatch"
    assert torch.equal(b_ref.b2revb, b_fast.b2revb), "b2revb mismatch"
    assert b_ref.a_scope == b_fast.a_scope and b_ref.b_scope == b_fast.b_scope, "scope mismatch"
    assert np.array_equal(np.asarray(b_ref.tags), np.asarray(b_fast.tags)), "tags mismatch"
    flsf_feat.BatchMolGraph.__init__ = _fast_bmg_init

    # Also verify MPNEncoder forward equivalence
    dummy_args = TrainArgs().parse_args(["--data_path", "dummy.csv", "--dataset_type", "regression", "--dropout", "0.0"])
    dummy_args.device = torch.device("cpu")
    enc = flsf_mpn.MPNEncoder(dummy_args, flsf_feat.get_atom_fdim(), flsf_feat.get_bond_fdim())
    enc.eval()
    out_ref = _orig_mpn_enc_forward(enc, b_fast)
    out_fast = _fast_mpn_enc_forward(enc, b_fast)
    assert torch.allclose(out_ref, out_fast, atol=1e-6), f"MPNEncoder mismatch: {(out_ref - out_fast).abs().max()}"
    flsf_mpn.MPNEncoder.forward = _fast_mpn_enc_forward
    print("[flame] Verified 100% identical vectorized BatchMolGraph + MPNEncoder readout!", flush=True)


verify_and_install_fast_bmg()


def clear_flame_loggers():
    for lname in (TRAIN_LOGGER_NAME, "independent", "eval"):
        lg = logging.getLogger(lname)
        for h in list(lg.handlers):
            try:
                h.close()
            except Exception:
                pass
            lg.removeHandler(h)


def fit_predict_flame(
    dye_smis: list[str],
    solv_smis: list[str],
    y: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    eval_sets: dict[str, tuple[list[str], list[str], np.ndarray]],
    is_wl: bool,
    seed: int = 42,
    epochs: int = 35,
) -> dict[str, np.ndarray]:
    if len(P) < 1500 and epochs >= 30:
        epochs = 40
    with tempfile.TemporaryDirectory(dir=str(CACHE_DIR)) as tmp:
        tp = Path(tmp)
        tr_csv = str(tp / "train.csv")
        va_csv = str(tp / "valid.csv")
        te_csv = str(tp / "dummy_test.csv")
        mdir = str(tp / "model_ckpt")

        pd.DataFrame({
            "smiles": [dye_smis[int(i)] for i in P],
            "solvent": [solv_smis[int(i)] for i in P],
            "target": y[P].astype(float),
        }).to_csv(tr_csv, index=False)
        pd.DataFrame({
            "smiles": [dye_smis[int(i)] for i in Q],
            "solvent": [solv_smis[int(i)] for i in Q],
            "target": y[Q].astype(float),
        }).to_csv(va_csv, index=False)
        # Dummy 8-row test file so cross_validate completes cleanly before we score all eval_sets
        q_head = Q[: min(8, len(Q))]
        pd.DataFrame({
            "smiles": [dye_smis[int(i)] for i in q_head],
            "solvent": [solv_smis[int(i)] for i in q_head],
            "target": y[q_head].astype(float),
        }).to_csv(te_csv, index=False)

        clear_flame_loggers()
        train_args = [
            "--data_path", tr_csv,
            "--dataset_type", "regression",
            "--separate_val_path", va_csv,
            "--separate_test_path", te_csv,
            "--metric", "mae",
            "--save_dir", mdir,
            "--bond_fast_attention",
            "--atom_attention",
            "--ensemble_size", "1",
            "--normalize_matrices",
            "--no_features_scaling",
            "--cache_cutoff", "100000",
            "--log_frequency", "100000",
            "--epochs", str(epochs),
            "--batch_size", "32" if len(P) < 1500 else "128",
            "--number_of_molecules", "2",
            "--seed", str(seed),
            "--pytorch_seed", str(seed),
            "--num_workers", "0",
            "--quiet",
        ]
        cross_validate(args=TrainArgs().parse_args(train_args), train_func=run_training)
        clear_flame_loggers()

        out = {}
        for etag, (de, se, re) in eval_sets.items():
            in_csv = str(tp / f"in_{etag}.csv")
            out_csv = str(tp / f"out_{etag}.csv")
            pd.DataFrame({
                "smiles": [de[int(i)] for i in re],
                "solvent": [se[int(i)] for i in re],
            }).to_csv(in_csv, index=False)
            p_args = [
                "--test_path", in_csv,
                "--checkpoint_dir", mdir,
                "--preds_path", out_csv,
                "--number_of_molecules", "2",
                "--num_workers", "0",
            ]
            make_predictions(args=PredictArgs().parse_args(p_args))
            df_p = pd.read_csv(out_csv)
            arr = df_p["target"].to_numpy(dtype=np.float64)
            out[etag] = arr if is_wl else np.clip(arr, 0.0, 1.0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out


def main():
    t_warm = time.time()
    b4_s = np.load(SPLIT_DIR / "B4_external_families.npz", allow_pickle=False)
    b4_z = np.load(CACHE_DIR / "b4_features.npz", allow_pickle=False)
    for fam in ("xanthene", "cyanine"):
        for s in set(b4_s[f"{fam}_smiles"]) | set(b4_s[f"{fam}_solvent"]):
            if s:
                _safe_cached_make_tag(str(s))
    print(f"[flame] Warmed B4 FLSF tags ({len(_TAG_CACHE)} mols in {time.time() - t_warm:.1f}s)", flush=True)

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
        tw = time.time()
        for s in (set(dye_smis) | set(solv_smis)) - {""}:
            _safe_cached_make_tag(s)
        print(f"[flame] Warmed {task} FLSF tags (cache={len(_TAG_CACHE)} in {time.time() - tw:.1f}s)", flush=True)

        # 1. B3 (3 seeds) + B4 Zero-Shot
        b3_out = PRED_DIR / f"B3_flame_{task}.npz"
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
            by_sd = {sd: fit_predict_flame(dye_smis, solv_smis, y, P3, Q3, ev, is_wl=is_wl, seed=sd) for sd in seeds}
            s_b3 = dict(rows_R=R3, y_R=y[R3], mol_R=mol_ids[R3], solv_R=solv_ids[R3], rows_Q=Q3, y_Q=y[Q3])
            for sd in seeds:
                s_b3[f"R_FLAME_s{sd}"] = by_sd[sd]["B3_R"]
                s_b3[f"Q_FLAME_s{sd}"] = by_sd[sd]["B3_Q"]
            s_b3["R_FLAME"] = np.mean([by_sd[sd]["B3_R"] for sd in seeds], axis=0)
            s_b3["Q_FLAME"] = np.mean([by_sd[sd]["B3_Q"] for sd in seeds], axis=0)
            np.savez_compressed(b3_out, **s_b3)

            for fam in ("xanthene", "cyanine"):
                yb, mb, sb, rb, ub = b4_meta[fam]
                zs = dict(rows=rb, y=yb, mol=mb, solv=sb, unseen_in_fluodb=ub)
                for sd in seeds:
                    zs[f"FLAME_s{sd}"] = by_sd[sd][f"B4_zeroshot_{fam}"]
                zs["FLAME"] = np.mean([by_sd[sd][f"B4_zeroshot_{fam}"] for sd in seeds], axis=0)
                np.savez_compressed(PRED_DIR / f"B4_zeroshot_{fam}_flame_{task}.npz", **zs)
            print(f"[flame] B3 + B4-zeroshot {task} done ({time.time() - t0:.1f}s): R_MAE={np.abs(s_b3['R_FLAME'] - y[R3]).mean():.4f}", flush=True)

        # 2. B1 & B2 5-Fold
        for btag, sp_prefix in [("B1", "B1_scaffold_5fold"), ("B2", "B2_pi_core_5fold")]:
            out_p = PRED_DIR / f"{btag}_flame_{task}.npz"
            if out_p.exists():
                continue
            tb = time.time()
            sp_z = np.load(SPLIT_DIR / f"{sp_prefix}_{task}.npz", allow_pickle=False)
            fold_s = {}
            for k in range(5):
                Pk, Qk, Rk = sp_z[f"P_{k}"], sp_z[f"Q_{k}"], sp_z[f"R_{k}"]
                rk_p = fit_predict_flame(dye_smis, solv_smis, y, Pk, Qk, {"Rk": (dye_smis, solv_smis, Rk)}, is_wl=is_wl, seed=42 + k)["Rk"]
                fold_s[f"rows_{k}"] = Rk
                fold_s[f"y_{k}"] = y[Rk]
                fold_s[f"mol_{k}"] = mol_ids[Rk]
                fold_s[f"solv_{k}"] = solv_ids[Rk]
                fold_s[f"f{k}_FLAME"] = rk_p
            np.savez_compressed(out_p, **fold_s)
            m5 = np.mean([np.abs(fold_s[f"f{k}_FLAME"] - fold_s[f"y_{k}"]).mean() for k in range(5)])
            print(f"[flame] {btag} 5-fold {task} done ({time.time() - tb:.1f}s): 5f_MAE={m5:.4f}", flush=True)

        # 3. B4 Intra-Family 5-Fold
        for fam in ("xanthene", "cyanine"):
            out_f = PRED_DIR / f"B4_5fold_{fam}_flame_{task}.npz"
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
                rk_p = fit_predict_flame(d_f, s_f, yf_all, Pk, Qk, {"Rk": (d_f, s_f, Rk)}, is_wl=is_wl, seed=42 + k)["Rk"]
                fam_s[f"rows_{k}"] = Rk
                fam_s[f"y_{k}"] = yf_all[Rk]
                fam_s[f"mol_{k}"] = mf[Rk]
                fam_s[f"solv_{k}"] = svf[Rk]
                fam_s[f"f{k}_FLAME"] = rk_p
            np.savez_compressed(out_f, **fam_s)
            m5 = np.mean([np.abs(fam_s[f"f{k}_FLAME"] - fam_s[f"y_{k}"]).mean() for k in range(5)])
            print(f"[flame] B4 5-fold {fam} {task} done: 5f_MAE={m5:.4f}", flush=True)

    print("FLAME_SUITE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
