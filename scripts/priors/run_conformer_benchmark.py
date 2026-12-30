"""Rotatable donor-acceptor vs rigid-control GFN2-xTB multi-conformer benchmark for quantum yield (`D0/D3D/D1/D2`).

Screens all B1 quantum-yield dyes for active rotatable C-C/C-N donor-acceptor pathways versus rotor-free primary-pi
controls, optimizes up to eight ETKDGv3 conformers per dye with GFN2-xTB (`xtb --gfn 2 --opt normal`) weighted at
298.15 K, fits paired three-seed LightGBM ensembles across the five B1 folds (`D0`, `D3D`, `D1`, `D2`), and computes
dye- and union-scaffold-clustered 95% confidence intervals including the between-group Difference-in-Differences test.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbitalsolv.backbone import resolve_data_root  # noqa: E402
from orbitalsolv.conformers import (  # noqa: E402
    ENSEMBLE_3D_EXTRA_NAMES,
    STATIC_3D_NAMES,
    identify_donors_acceptors_and_axes,
    optimize_dye_conformers_xtb,
    primary_pi_component_atoms,
    union_cluster_did_bootstrap,
)
from orbitalsolv.integrity import SPLITS  # noqa: E402
from orbitalsolv.priors_and_losses import (  # noqa: E402
    fit_feature_scaler,
    transform_orbital_features,
    transform_solvent_features,
)
from scripts.evaluate_benchmarks import paired_cluster_bootstrap  # noqa: E402

RDLogger.DisableLog("rdApp.*")


@lru_cache(None)
def canon_smiles(raw: str) -> str:
    mol = Chem.MolFromSmiles(str(raw).strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else str(raw).strip()


@lru_cache(None)
def murcko_key(c_smi: str) -> str:
    mol = Chem.MolFromSmiles(c_smi)
    if mol is None:
        return f"RAW:{c_smi}"
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    if not sc:
        return f"ACYCLIC:{c_smi}"
    ms = Chem.MolFromSmiles(sc)
    return Chem.MolToSmiles(ms, canonical=True) if ms is not None else sc


def load_plqy_row_smiles(raw_fluodb_dir: Path) -> list[str]:
    out: list[str] = []
    for part in ("train", "valid", "test"):
        with (raw_fluodb_dir / f"plqy_{part}.csv").open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            col = "Chromophore" if "Chromophore" in (reader.fieldnames or []) else "smiles"
            for row in reader:
                out.append(canon_smiles(row[col]))
    return out


def select_matched_cohort(row_smiles: list[str], sp_npz, target_per_group: int = 700) -> dict[str, dict]:
    """Select balanced rotatable C-C/C-N D-A candidates and covariate-matched rigid controls across B1 folds."""
    dye_to_fold: dict[str, int] = {}
    for k in range(5):
        for r in sp_npz[f"R_{k}"]:
            dye_to_fold[row_smiles[int(r)]] = k

    meta: dict[str, dict] = {}
    da_by_fold: dict[int, list[str]] = defaultdict(list)
    rig_by_fold: dict[int, list[str]] = defaultdict(list)
    for smi, fold in sorted(dye_to_fold.items()):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        prim = primary_pi_component_atoms(mol)
        info = identify_donors_acceptors_and_axes(mol, prim)
        uhf = int(Descriptors.NumRadicalElectrons(mol))
        is_da = bool(len(info["active_da_quads"]) >= 1 and uhf == 0)
        is_rig = bool((not is_da) and len(info["primary_pi_quads"]) == 0 and len(prim) >= 6 and uhf == 0)
        meta[smi] = {
            "canonical_smiles": smi,
            "fold": fold,
            "n_heavy": int(mol.GetNumAtoms()),
            "n_prim_pi": int(len(prim)),
            "has_donor": len(info["donors"]) > 0,
            "has_acceptor": len(info["acceptors"]) > 0,
            "is_twisted_da": is_da,
            "is_rigid_control": is_rig,
        }
        if is_da:
            da_by_fold[fold].append(smi)
        elif is_rig:
            rig_by_fold[fold].append(smi)

    max_per_fold = [min(len(da_by_fold[k]), len(rig_by_fold[k])) for k in range(5)]
    cap_total_each = min(target_per_group, sum(max_per_fold))
    raw_quotas = [cap_total_each * max_per_fold[k] / max(1, sum(max_per_fold)) for k in range(5)]
    quotas = [min(max_per_fold[k], int(math.floor(q))) for k, q in enumerate(raw_quotas)]
    rem_q = cap_total_each - sum(quotas)
    for k in sorted(range(5), key=lambda idx: (-(raw_quotas[idx] - quotas[idx]), idx)):
        if rem_q <= 0:
            break
        if quotas[k] < max_per_fold[k]:
            quotas[k] += 1
            rem_q -= 1

    cohort: dict[str, dict] = {}
    for k in range(5):
        q_k = quotas[k]
        scaf_groups: dict[str, list[str]] = defaultdict(list)
        for s in sorted(da_by_fold[k]):
            scaf_groups[murcko_key(s)].append(s)
        scafs_sorted = sorted(
            scaf_groups.keys(),
            key=lambda sc: hashlib.sha256(f"20261229:fold{k}:DA:{sc}".encode("utf-8")).hexdigest(),
        )
        chosen_da: list[str] = []
        for sc in scafs_sorted:
            grp = scaf_groups[sc]
            if len(chosen_da) + len(grp) <= q_k:
                chosen_da.extend(grp)
            elif len(chosen_da) < q_k:
                need = q_k - len(chosen_da)
                grp_sorted = sorted(grp, key=lambda x: hashlib.sha256(f"20261229:{x}".encode("utf-8")).hexdigest())
                chosen_da.extend(grp_sorted[:need])
            if len(chosen_da) >= q_k:
                break

        cand_rig = sorted(
            rig_by_fold[k],
            key=lambda x: hashlib.sha256(f"20261229:fold{k}:RIG:{x}".encode("utf-8")).hexdigest(),
        )
        nh_sd = max(1.0, float(np.std([meta[x]["n_heavy"] for x in chosen_da + cand_rig])))
        np_sd = max(1.0, float(np.std([meta[x]["n_prim_pi"] for x in chosen_da + cand_rig])))

        def vec(x: str) -> np.ndarray:
            m = meta[x]
            return np.array([m["n_heavy"] / nh_sd, m["n_prim_pi"] / np_sd,
                             0.6 * float(m["has_donor"]), 0.6 * float(m["has_acceptor"])], dtype=np.float64)

        rig_mat = np.stack([vec(x) for x in cand_rig], axis=0)
        used = np.zeros(len(cand_rig), dtype=bool)
        chosen_rig: list[str] = []
        for d_smi in chosen_da:
            dists = np.sum((rig_mat - vec(d_smi)) ** 2, axis=1)
            dists[used] = 1e18
            best = int(np.argmin(dists))
            used[best] = True
            chosen_rig.append(cand_rig[best])

        for s in chosen_da:
            cohort[s] = {**meta[s], "group": "rotatable_da"}
        for s in chosen_rig:
            cohort[s] = {**meta[s], "group": "rigid_control"}
    return cohort


def main() -> None:
    ap = argparse.ArgumentParser(description="Run GFN2-xTB multi-conformer quantum-yield benchmark (D0/D3D/D1/D2).")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--xtb-bin", default="xtb", help="Path or command name for `xtb` (>= 6.7).")
    ap.add_argument("--output-dir", default="runs/conformers")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--target-per-group", type=int, default=700)
    args = ap.parse_args()

    import lightgbm as lgb

    data_root = resolve_data_root(args.data_root)
    out_dir = Path(args.output_dir)
    cache_dir = out_dir / "xtb_cache"
    raw_dir = out_dir / "xtb_raw_confs"
    cache_dir.mkdir(parents=True, exist_ok=True)

    row_smiles = load_plqy_row_smiles(data_root / "raw" / "FluoDB")
    sp_npz = np.load(SPLITS / "B1_scaffold_5fold_plqy.npz", allow_pickle=False)
    ex = np.load(SPLITS / "exclusions" / "plqy_exclusions.npz", allow_pickle=False)["excluded"].astype(bool)
    zp = np.load(data_root / "processed" / "protected_fluo_plqy.npz", allow_pickle=False)

    cohort = select_matched_cohort(row_smiles, sp_npz, target_per_group=args.target_per_group)

    def process_one(smi: str) -> tuple[str, dict]:
        h = hashlib.sha256(smi.encode("utf-8")).hexdigest()[:20]
        cf = cache_dir / f"{h}.json"
        if cf.is_file():
            return smi, json.loads(cf.read_text(encoding="utf-8"))
        res = optimize_dye_conformers_xtb(smi, xtb_bin=args.xtb_bin, raw_save_dir=raw_dir / h)
        cf.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return smi, res

    xtb_ok: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_one, smi) for smi in sorted(cohort)]
        for fut in as_completed(futs):
            smi, rec = fut.result()
            if rec.get("ok"):
                xtb_ok[smi] = rec

    X_base = np.nan_to_num(zp["X"].astype(np.float32), nan=0.0)
    y_all = zp["y"].astype(np.float64)
    orb28_all = zp["dye_orb28"]
    solv12_all = zp["solv_phys12"]

    n_tot = len(y_all)
    st_raw = np.full((n_tot, len(STATIC_3D_NAMES)), np.nan, dtype=np.float64)
    en_raw = np.full((n_tot, len(ENSEMBLE_3D_EXTRA_NAMES)), np.nan, dtype=np.float64)
    valid_row = np.zeros(n_tot, dtype=bool)
    is_da_row = np.zeros(n_tot, dtype=bool)
    for idx, smi in enumerate(row_smiles):
        if smi in xtb_ok:
            st_raw[idx] = xtb_ok[smi]["static_9d"]
            en_raw[idx] = xtb_ok[smi]["ens_extra_10d"]
            valid_row[idx] = True
            is_da_row[idx] = cohort[smi]["group"] == "rotatable_da"

    arms = ("D0", "D3D", "D1", "D2")
    oof_y, oof_dyes, oof_scafs, oof_da = [], [], [], []
    oof_preds = {a: [] for a in arms}

    for k in range(5):
        Pk = sp_npz[f"P_{k}"][valid_row[sp_npz[f"P_{k}"]]]
        Qk = sp_npz[f"Q_{k}"][valid_row[sp_npz[f"Q_{k}"]]]
        Rk = sp_npz[f"R_{k}"][valid_row[sp_npz[f"R_{k}"]]]
        assert not ex[Pk].any() and not ex[Qk].any() and not ex[Rk].any()

        solv12_z = transform_solvent_features(solv12_all, fit_feature_scaler(solv12_all, Pk))
        orb31_z = transform_orbital_features(orb28_all, fit_feature_scaler(orb28_all, Pk))
        st_z = transform_solvent_features(st_raw, fit_feature_scaler(st_raw, Pk))
        en_z = transform_solvent_features(en_raw, fit_feature_scaler(en_raw, Pk))
        common = np.c_[X_base, solv12_z].astype(np.float32)
        X_arms = {
            "D0": np.c_[common, orb31_z].astype(np.float32),
            "D3D": np.c_[common, st_z, en_z].astype(np.float32),
            "D1": np.c_[common, orb31_z, st_z].astype(np.float32),
            "D2": np.c_[common, orb31_z, st_z, en_z].astype(np.float32),
        }
        oof_y.append(y_all[Rk])
        rk_dyes = [row_smiles[int(i)] for i in Rk]
        oof_dyes.extend(rk_dyes)
        oof_scafs.extend([murcko_key(s) for s in rk_dyes])
        oof_da.append(is_da_row[Rk])

        for a_nm in arms:
            member_preds = []
            for sd in (42, 43, 44):
                reg = lgb.LGBMRegressor(
                    n_estimators=2000, learning_rate=0.03, num_leaves=63,
                    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                    random_state=sd, n_jobs=4, verbose=-1,
                )
                reg.fit(X_arms[a_nm][Pk], y_all[Pk], eval_set=[(X_arms[a_nm][Qk], y_all[Qk])],
                        callbacks=[lgb.early_stopping(80, verbose=False)])
                member_preds.append(np.clip(reg.predict(X_arms[a_nm][Rk]), 0.0, 1.0))
            oof_preds[a_nm].append(np.mean(member_preds, axis=0))

    y_cat = np.concatenate(oof_y)
    da_mask = np.concatenate(oof_da)
    p_cat = {a: np.concatenate(oof_preds[a]) for a in arms}
    scaf_arr = np.asarray(oof_scafs, dtype=object)

    err_d0 = np.abs(p_cat["D0"] - y_cat)
    err_d2 = np.abs(p_cat["D2"] - y_cat)
    summary = {
        "n_valid_dyes": len(xtb_ok),
        "rotatable_da_mae": {a: round(float(np.mean(np.abs(p_cat[a][da_mask] - y_cat[da_mask]))), 5) for a in arms},
        "rigid_control_mae": {a: round(float(np.mean(np.abs(p_cat[a][~da_mask] - y_cat[~da_mask]))), 5) for a in arms},
        "d2_minus_d0_rotatable_da": paired_cluster_bootstrap(err_d2[da_mask], err_d0[da_mask], scaf_arr[da_mask]),
        "d2_minus_d0_rigid_control": paired_cluster_bootstrap(err_d2[~da_mask], err_d0[~da_mask], scaf_arr[~da_mask]),
        "between_group_did_d2_minus_d0": union_cluster_did_bootstrap(
            scaf_arr[da_mask].tolist(), (err_d2 - err_d0)[da_mask],
            scaf_arr[~da_mask].tolist(), (err_d2 - err_d0)[~da_mask],
        ),
    }
    (out_dir / "conformer_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
