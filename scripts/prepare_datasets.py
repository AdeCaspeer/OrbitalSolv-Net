"""Dataset featurization from FluoDB (FLAME Figshare 10.6084/m9.figshare.26317933).

Expected raw CSV layout under `<data-root>/raw/`:
  - FluoDB/{abs,emi,plqy}_{train,valid,test}.csv
B4 uses the canonicalized family records distributed in splits/B4_external_families.npz.

Outputs under `<data-root>/processed/`:
  - fluo_graphs.bin
  - protected_fluo_{abs,emi,plqy}.npz
  - b4_graphs.bin, b4_features.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import dgl
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbitalsolv.integrity import verify_input_rows, canonical_smiles
from install_splits import install
from orbitalsolv.backbone import resolve_data_root  # noqa: E402
from orbitalsolv.descriptors import (  # noqa: E402
    DYE_NAMES_28,
    SOLV_NAMES_12,
    dye_orbital_features,
    sequential_featurize,
    solvent_physics_features,
)
from orbitalsolv.rdkit_features.rdNormalizedDescriptors import RDKit2DNormalized  # noqa: E402
from orbitalsolv.graph import smiles_to_graph_tune  # noqa: E402

_RDK_GEN = None


def _featurize_standard_912_part(smi: str) -> tuple[np.ndarray, np.ndarray]:
    global _RDK_GEN
    if _RDK_GEN is None:
        _RDK_GEN = RDKit2DNormalized()
    mol = Chem.MolFromSmiles(str(smi))
    fp = np.array(list(Chem.RDKFingerprint(mol, minPath=1, maxPath=7, fpSize=512)), dtype=np.uint8)
    md = np.asarray(_RDK_GEN.process(str(smi))[1:], dtype=np.float32)
    return fp, md


def _build_light_graph(smi: str):
    return smiles_to_graph_tune(str(smi), max_length=5, n_virtual_nodes=3)


def prepare_fluodb(raw_dir: Path, proc_dir: Path, excl_dir: Path, workers: int = 4) -> None:
    fluo_raw = raw_dir / "FluoDB"
    frames = {
        t: [pd.read_csv(fluo_raw / f"{t}_{sp}.csv") for sp in ("train", "valid", "test")]
        for t in ("abs", "emi", "plqy")
    }
    dyes = sorted({str(s) for fs in frames.values() for f in fs for s in f["smiles"]})
    solvents = sorted({str(s) for fs in frames.values() for f in fs for s in f["solvent"]})
    all_smiles = list(dict.fromkeys(dyes + solvents))

    print(f"[prepare] Featurizing {len(dyes)} unique FluoDB dyes and {len(solvents)} solvents...")
    if workers > 1:
        with Pool(workers) as pool:
            std_parts = pool.map(_featurize_standard_912_part, all_smiles, chunksize=16)
    else:
        std_parts = [_featurize_standard_912_part(s) for s in all_smiles]
    std_table = dict(zip(all_smiles, std_parts))
    dye_to_gidx = {s: i for i, s in enumerate(dyes)}

    graphs = []
    for i, s in enumerate(dyes):
        g = _build_light_graph(s)
        if g is None:
            raise RuntimeError(f"Failed to build DGL line graph for SMILES: {s}")
        graphs.append(g)
        if (i + 1) % 2000 == 0 or (i + 1) == len(dyes):
            print(f"[prepare] Built {i + 1}/{len(dyes)} DGL line graphs", flush=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    dgl.save_graphs(str(proc_dir / "fluo_graphs.bin"), graphs)

    # Apply pre-registered boolean exclusion masks BEFORE orbital featurization
    retained_dyes: dict[str, int] = {}
    retained_solvs: dict[str, int] = {}
    task_packs = {}

    for t, fs in frames.items():
        df = pd.concat(fs, ignore_index=True)
        verify_input_rows(t, df["smiles"].astype(str))
        n_tr, n_va = len(fs[0]), len(fs[1])
        P0 = np.arange(0, n_tr, dtype=np.int64)
        Q0 = np.arange(n_tr, n_tr + n_va, dtype=np.int64)
        R0 = np.arange(n_tr + n_va, len(df), dtype=np.int64)

        ex_path = excl_dir / f"{t}_exclusions.npz"
        ex = np.load(ex_path, allow_pickle=False)["excluded"].astype(bool)
        if len(ex) != len(df):
            raise ValueError(f"Row count mismatch on {t}: CSV has {len(df)} rows, exclusion mask has {len(ex)} rows.")

        P = P0[~ex[P0]]
        Q = Q0[~ex[Q0]]
        R = R0[~ex[R0]]
        assert not ex[P].any() and not ex[Q].any() and not ex[R].any()

        smis = df["smiles"].astype(str).tolist()
        sols = df["solvent"].astype(str).tolist()
        for idx_row in np.flatnonzero(ex):
            smis[idx_row] = ""

        for s in sorted(set(smis) - {""}):
            retained_dyes.setdefault(s, len(retained_dyes))
        for s in sorted(set(sols)):
            retained_solvs.setdefault(s, len(retained_solvs))

        X = np.stack(
            [np.r_[std_table[s0][0], std_table[s0][1], std_table[v0][1]] for s0, v0 in zip(df["smiles"].astype(str), sols)],
            axis=0,
        ).astype(np.float32)
        X = np.nan_to_num(X, nan=0.0)
        y = df[t].to_numpy(dtype=np.float32).copy()
        y[ex] = np.nan
        g_idx = np.array([dye_to_gidx[s0] for s0 in df["smiles"].astype(str)], dtype=np.int64)
        task_packs[t] = (smis, sols, X, y, g_idx, P, Q, R, int(R0[0]))

    dye_list = [None] * len(retained_dyes)
    for s, idx in retained_dyes.items():
        dye_list[idx] = s
    solv_list = [None] * len(retained_solvs)
    for s, idx in retained_solvs.items():
        solv_list[idx] = s

    orb_arr = np.stack(
        sequential_featurize(
            dye_orbital_features,
            dye_list,
            default_factory=lambda: np.full(len(DYE_NAMES_28), np.nan, dtype=np.float64),
            label="fluodb_dyes",
            log_every=2000,
        )
    ).astype(np.float32)
    solv_arr = np.stack(
        sequential_featurize(
            solvent_physics_features,
            solv_list,
            default_factory=lambda: np.zeros(len(SOLV_NAMES_12), dtype=np.float64),
            label="fluodb_solvents",
            log_every=200,
        )
    ).astype(np.float32)

    for t, (smis, sols, X, y, g_idx, P, Q, R, r_offset) in task_packs.items():
        d_ids = np.array([retained_dyes.get(s, -1) for s in smis], dtype=np.int64)
        s_ids = np.array([retained_solvs[s] for s in sols], dtype=np.int64)
        row_orb = np.full((len(smis), len(DYE_NAMES_28)), np.nan, dtype=np.float32)
        valid_d = d_ids >= 0
        row_orb[valid_d] = orb_arr[d_ids[valid_d]]
        row_solv = solv_arr[s_ids]
        np.savez_compressed(
            proc_dir / f"protected_fluo_{t}.npz",
            X=X,
            y=y,
            smiles=np.array(smis, dtype=str),
            solvent=np.array(sols, dtype=str),
            graph_index=g_idx,
            molecule_id=d_ids,
            solvent_id=s_ids,
            dye_orb28=row_orb,
            solv_phys12=row_solv,
            P=P,
            Q=Q,
            R=R,
            R_offset=np.array(r_offset, dtype=np.int64),
        )
        print(f"[prepare] Saved protected_fluo_{t}.npz (P={len(P)}, Q={len(Q)}, R={len(R)})")

    (proc_dir / "feature_names.json").write_text(
        json.dumps({"dye_orb28": DYE_NAMES_28, "solv_phys12": SOLV_NAMES_12}, indent=2) + "\n",
        encoding="utf-8",
    )


def prepare_b4(proc_dir: Path, split_dir: Path):
    b4 = np.load(split_dir / "B4_external_families.npz", allow_pickle=False)
    all_dyes = set()
    all_solvs = set()
    for fam in ("xanthene", "cyanine"):
        for s in b4[f"{fam}_smiles"]:
            cs = canonical_smiles(str(s))
            all_dyes.add(cs)
        for sv in b4[f"{fam}_solvent"]:
            all_solvs.add(canonical_smiles(str(sv)))

    dye_list = sorted(all_dyes)
    solv_list = sorted(all_solvs)
    dye_to_idx = {s: i for i, s in enumerate(dye_list)}
    solv_to_idx = {s: i for i, s in enumerate(solv_list)}
    print(f"[b4_cache] Featurizing {len(dye_list)} unique B4 dyes & {len(solv_list)} solvents...", flush=True)

    gen = RDKit2DNormalized()
    dye_fp = np.zeros((len(dye_list), 512), dtype=np.float32)
    dye_md = np.zeros((len(dye_list), 200), dtype=np.float32)
    dye_orb = np.full((len(dye_list), len(DYE_NAMES_28)), np.nan, dtype=np.float32)
    graphs = []

    for i, s in enumerate(dye_list):
        m = Chem.MolFromSmiles(s)
        dye_fp[i] = np.array(list(Chem.RDKFingerprint(m, minPath=1, maxPath=7, fpSize=512)), dtype=np.float32)
        dye_md[i] = np.nan_to_num(np.asarray(gen.process(s)[1:], dtype=np.float32), nan=0.0)
        dye_orb[i] = dye_orbital_features(s).astype(np.float32)
        g = smiles_to_graph_tune(s, max_length=5, n_virtual_nodes=3)
        assert g is not None, f"Failed DGL graph for {s}"
        graphs.append(g)

    solv_sd = np.zeros((len(solv_list), 200), dtype=np.float32)
    solv_p12 = np.zeros((len(solv_list), len(SOLV_NAMES_12)), dtype=np.float32)
    for j, sv in enumerate(solv_list):
        solv_sd[j] = np.nan_to_num(np.asarray(gen.process(sv)[1:], dtype=np.float32), nan=0.0)
        solv_p12[j] = solvent_physics_features(sv).astype(np.float32)

    out_arrays = {"dye_vocab": np.array(dye_list, dtype=str), "solv_vocab": np.array(solv_list, dtype=str)}
    for fam in ("xanthene", "cyanine"):
        smis = [canonical_smiles(str(s)) for s in b4[f"{fam}_smiles"]]
        sols = [canonical_smiles(str(s)) for s in b4[f"{fam}_solvent"]]
        d_ix = np.array([dye_to_idx[s] for s in smis], dtype=np.int64)
        s_ix = np.array([solv_to_idx[s] for s in sols], dtype=np.int64)
        X = np.concatenate([dye_fp[d_ix], dye_md[d_ix], solv_sd[s_ix]], axis=1).astype(np.float32)
        out_arrays[f"{fam}_X"] = X
        out_arrays[f"{fam}_orb28"] = dye_orb[d_ix]
        out_arrays[f"{fam}_solv12"] = solv_p12[s_ix]
        out_arrays[f"{fam}_graph_index"] = d_ix
        out_arrays[f"{fam}_molecule_id"] = d_ix
        out_arrays[f"{fam}_solvent_id"] = s_ix

    dgl.save_graphs(str(proc_dir / "b4_graphs.bin"), graphs)
    np.savez_compressed(proc_dir / "b4_features.npz", **out_arrays)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare FluoDB and B4 graph/descriptor caches.")
    ap.add_argument("--data-root", type=str, default=None, help="Dataset root directory (default: ./data or $ORBITALSOLV_DATA_ROOT).")
    ap.add_argument("--workers", type=int, default=4, help="Number of worker processes for RDKit descriptor calculation.")
    args = ap.parse_args()

    data_root = resolve_data_root(args.data_root)
    raw_dir = data_root / "raw"
    proc_dir = data_root / "processed"
    excl_dir = REPO_ROOT / "splits" / "exclusions"
    split_dir = install(data_root)
    prepare_fluodb(raw_dir=raw_dir, proc_dir=proc_dir, excl_dir=excl_dir, workers=args.workers)
    prepare_b4(proc_dir, split_dir)


if __name__ == "__main__":
    main()
