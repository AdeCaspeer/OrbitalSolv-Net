"""Unified Graph Transformer Trainer for OrbitalSolv-Net, Fair Baselines, Ablations, and Factorial Controls.

Supported architectures (`--arch`):
  - `LiGhT_Scratch`                       : Unpretrained LiGhT backbone
  - `KPGT_Fair`                           : Pretrained KPGT-Fluor under identical fine-tuning protocol (`A0`)
  - `A1_linear_huckel`                    : `A0` + Unprotected raw 1D linear Hückel energy anchor
  - `A2_gated_1d_huckel`                  : `A1` + Smooth tail saturation & learnable quartic prior gate `w_prior`
  - `A3_full_28d_orbital`                 : `A2` + Full 28D heteroatom Hückel/ICT/BLA `CleanOrbitalAnchor`
  - `A4_shift_loss`                       : `A3` + Cross-solvent shift-pair supervision (`pair_weight=0.20`)
  - `OrbitalSolv_v2_clean`                : Full `OrbitalSolv-Net` (`A5`)
  - `Scratch_v2_clean`                    : Unpretrained LiGhT + full `OrbitalSolv-Net` modules (`2x2` factorial)
  - `KPGT_Fair_Concat`                    : `Concat` control (`[h_base, orb_x, solv12]`, `pair_weight=0`)
  - `KPGT_Fair_Concat_PairLoss`           : `Concat+Pair` control (paired loss; base-rate linear readout)
  - `KPGT_Fair_Concat_PairLoss_HeadLR18`  : `Concat+LR` control (`head_lr_mult=1.8`, `pair_weight=0.20/0.08`)
  - `Concat_ChannelRF_PairLoss`           : `Concat+Mod` control (anchor-free channel modulation + paired loss)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import dgl
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbitalsolv.backbone import (  # noqa: E402
    build_light_backbone,
    collate_light_graphs,
    resolve_data_root,
)
from orbitalsolv.model_v2 import CleanOrbitalAnchor, ModelEMA, PretrainedTrunkReactionField  # noqa: E402
from orbitalsolv.priors_and_losses import (  # noqa: E402
    EV_CONST,
    apply_safe_orbital_anchor,
    build_unbiased_pair_schedule,
    composite_plqy_loss,
    composite_shift_loss,
    composite_wavelength_loss,
    compute_step0_clean_anchor_numpy,
    energy_to_nm_numpy,
    fit_feature_scaler,
    fit_nonpolar_reference_solvent,
    fit_safe_orbital_anchor,
    transform_orbital_features,
    transform_solvent_features,
)

from orbitalsolv.electronic_priors import (  # noqa: E402
    E_MODES,
    fit_scalar_scaler,
    transform_scalar_with_missing,
)
from orbitalsolv.model import (ARCH_CHOICES, CONCAT_ARMS, UnifiedBenchTransformer,
    fit_raw_unprotected_1d_huckel, apply_raw_unprotected_1d_huckel,
    compute_step0_1d_anchor_numpy, get_arch_spec)

def cosine_lr_factor(step: int, steps: int, warmup: int = 250, min_ratio: float = 0.02) -> float:
    if step <= warmup:
        return step / float(max(1, warmup))
    prog = (step - warmup) / float(max(1, steps - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def batch_tensors(graphs, pack: dict, rows: np.ndarray, device: torch.device):
    idx = np.asarray(rows, dtype=np.int64)
    g = collate_light_graphs(graphs, pack["graph_index"][idx], device=device)
    fp = torch.from_numpy(pack["fp"][idx]).to(device)
    md = torch.from_numpy(pack["md"][idx]).to(device)
    sd = torch.from_numpy(pack["sd"][idx]).to(device)
    ox = torch.from_numpy(pack["orb_x"][idx]).to(device)
    s12 = torch.from_numpy(pack["solv12"][idx]).to(device)
    hk2 = torch.from_numpy(pack["hk_gap_2d"][idx]).to(device) if "hk_gap_2d" in pack else None
    ev2 = torch.from_numpy(pack["pred_ev_2d"][idx]).to(device) if "pred_ev_2d" in pack else None
    return g, fp, md, sd, ox, s12, hk2, ev2


@torch.no_grad()
def eval_pack_wl(model: UnifiedBenchTransformer, graphs, pack: dict, rows: np.ndarray, t_mean: float, t_scale: float, device: torch.device, want_decomp: bool = False):
    model.eval()
    e_l, int_l, anc_l, alp_l, dip_l, hb_l = [], [], [], [], [], []
    for st in range(0, len(rows), 64):
        sub = rows[st : st + 64]
        g, fp, md, sd, ox, s12, hk2, ev2 = batch_tensors(graphs, pack, sub, device=device)
        eo = torch.from_numpy(pack["e_orb0"][sub]).to(device)
        hg = torch.from_numpy(pack["has_gap"][sub]).to(device)
        if want_decomp:
            pe, dec = model.forward_wavelength(g, fp, md, sd, ox, s12, eo, hg, t_mean, t_scale, return_decomposition=True, hk_gap_2d=hk2, pred_ev_2d=ev2)
            e_l.append(pe.cpu().numpy())
            int_l.append(dec["e_intrinsic"].cpu().numpy())
            anc_l.append(dec["e_anchor"].cpu().numpy())
            alp_l.append(dec["alpha"].cpu().numpy())
            dip_l.append(dec["d_dipolar"].cpu().numpy())
            hb_l.append(dec["d_hbond"].cpu().numpy())
        else:
            pe = model.forward_wavelength(g, fp, md, sd, ox, s12, eo, hg, t_mean, t_scale, return_decomposition=False, hk_gap_2d=hk2, pred_ev_2d=ev2)
            e_l.append(pe.cpu().numpy())
    e_tot = np.concatenate(e_l, axis=0)
    pred_nm, n_clip = energy_to_nm_numpy(e_tot)
    decomp = None
    if want_decomp:
        decomp = {
            "e_tot": e_tot,
            "e_intrinsic": np.concatenate(int_l, axis=0),
            "e_anchor": np.concatenate(anc_l, axis=0),
            "alpha": np.concatenate(alp_l, axis=0),
            "d_dipolar": np.concatenate(dip_l, axis=0),
            "d_hbond": np.concatenate(hb_l, axis=0),
        }
    return pred_nm, n_clip, decomp


@torch.no_grad()
def eval_pack_plqy(model: UnifiedBenchTransformer, graphs, pack: dict, rows: np.ndarray, t_mean: float, t_scale: float, device: torch.device):
    model.eval()
    outs = []
    for st in range(0, len(rows), 64):
        sub = rows[st : st + 64]
        g, fp, md, sd, ox, s12, _, _ = batch_tensors(graphs, pack, sub, device=device)
        outs.append(model.forward_plqy(g, fp, md, sd, ox, s12, t_mean, t_scale).cpu().numpy())
    raw = np.concatenate(outs, axis=0)
    cl = np.clip(raw, 0.0, 1.0)
    return cl, int((raw != cl).sum()), raw


def schedule_for_fraction(n_train: int, train_frac: float) -> tuple[int, int, float]:
    raw_steps = round(16.8 * n_train / 32)
    if train_frac >= 0.99:
        return raw_steps, 250, 0.9975
    if train_frac >= 0.49:
        return max(3600, raw_steps), 250, 0.9970
    if train_frac >= 0.24:
        return max(3000, raw_steps), 200, 0.9960
    if train_frac >= 0.09:
        return max(2200, raw_steps), 150, 0.9950
    return max(1600, raw_steps), 120, 0.9920


def load_benchmark_data(
    data_root: Path,
    bench: str,
    task: str,
    fold: int,
    train_frac: float,
    repeat: int | None = None,
    electronic_mode: str | None = None,
    surrogate_file: str | None = None,
):
    proc_dir = data_root / "processed"
    split_dir = data_root / "splits"
    excl_dir = REPO_ROOT / "splits" / "exclusions"
    ext_evals = {}

    if bench in ("B1", "B2", "B3"):
        z = np.load(proc_dir / f"protected_fluo_{task}.npz", allow_pickle=False)
        ex = np.load(excl_dir / f"{task}_exclusions.npz", allow_pickle=False)["excluded"].astype(bool)
        if bench == "B3":
            P, Q, R = z["P"], z["Q"], z["R"]
        elif bench == "B1":
            if repeat is not None:
                if abs(train_frac - 0.05) > 1e-6:
                    raise ValueError("--repeat is defined for fixed 5% (--train-frac 0.05) B1 splits.")
                rep_src = split_dir / "B1_fixed05_repeats.npz"
                if not rep_src.exists():
                    rep_src = REPO_ROOT / "splits" / "B1_fixed05_repeats.npz"
                rep_z = np.load(rep_src, allow_pickle=False)
                P = rep_z[f"P_{task}_r{repeat}_f{fold}"]
                Q = rep_z[f"Q_{task}_f{fold}"]
                R = rep_z[f"R_{task}_f{fold}"]
            elif train_frac < 0.999:
                lc_src = split_dir / f"B1_lc_subsplits_{task}.npz"
                if not lc_src.exists():
                    lc_src = REPO_ROOT / "splits" / f"B1_lc_subsplits_{task}.npz"
                lc = np.load(lc_src, allow_pickle=False)
                tag = f"f{int(round(train_frac * 100)):02d}"
                P, Q, R = lc[f"P_{fold}_{tag}"], lc[f"Q_{fold}"], lc[f"R_{fold}"]
            else:
                sp = np.load(split_dir / f"B1_scaffold_5fold_{task}.npz", allow_pickle=False)
                P, Q, R = sp[f"P_{fold}"], sp[f"Q_{fold}"], sp[f"R_{fold}"]
        else:
            sp = np.load(split_dir / f"B2_pi_core_5fold_{task}.npz", allow_pickle=False)
            P, Q, R = sp[f"P_{fold}"], sp[f"Q_{fold}"], sp[f"R_{fold}"]
        assert not ex[P].any() and not ex[Q].any() and not ex[R].any()
        X = z["X"]
        y = z["y"].astype(np.float64)
        mol_ids = z["molecule_id"].astype(np.int64)
        solv_ids = z["solvent_id"].astype(np.int64)
        orb28 = z["dye_orb28"]
        solv12_raw = z["solv_phys12"]
        fp, md, sd = X[:, :512], X[:, 512:712], X[:, 712:]
        g_idx = z["graph_index"].astype(np.int64)
        graphs, _ = dgl.load_graphs(str(proc_dir / "fluo_graphs.bin"))
        row_R = R.astype(np.int64)
        steps_def, warmup_def, ema_decay = schedule_for_fraction(len(P), train_frac)

        b4_split_path = split_dir / "B4_external_families.npz"
        b4_feat_path = proc_dir / "b4_features.npz"
        b4_graph_path = proc_dir / "b4_graphs.bin"
        if bench == "B3" and b4_split_path.exists() and b4_feat_path.exists() and b4_graph_path.exists():
            b4_s = np.load(b4_split_path, allow_pickle=False)
            b4_z = np.load(b4_feat_path, allow_pickle=False)
            b4_g, _ = dgl.load_graphs(str(b4_graph_path))
            for fam in ("xanthene", "cyanine"):
                yf = b4_s[f"{fam}_{task}"]
                fin = np.flatnonzero(np.isfinite(yf))
                Xf = b4_z[f"{fam}_X"][fin]
                ext_evals[f"B4_zeroshot_{fam}"] = {
                    "graphs": b4_g,
                    "fp": Xf[:, :512],
                    "md": Xf[:, 512:712],
                    "sd": Xf[:, 712:],
                    "graph_index": b4_z[f"{fam}_graph_index"][fin],
                    "orb28": b4_z[f"{fam}_orb28"][fin],
                    "solv12_raw": b4_z[f"{fam}_solv12"][fin],
                    "y": yf[fin].astype(np.float64),
                    "mol": b4_z[f"{fam}_molecule_id"][fin],
                    "solv": b4_z[f"{fam}_solvent_id"][fin],
                    "rows": fin,
                    "unseen_in_fluodb": b4_s[f"{fam}_unseen_in_fluodb"][fin],
                }
    else:
        fam = bench.split("_", 1)[1]
        b4_s = np.load(split_dir / "B4_external_families.npz", allow_pickle=False)
        b4_z = np.load(proc_dir / "b4_features.npz", allow_pickle=False)
        graphs, _ = dgl.load_graphs(str(proc_dir / "b4_graphs.bin"))
        X = b4_z[f"{fam}_X"]
        y = b4_s[f"{fam}_{task}"].astype(np.float64)
        mol_ids = b4_z[f"{fam}_molecule_id"].astype(np.int64)
        solv_ids = b4_z[f"{fam}_solvent_id"].astype(np.int64)
        orb28 = b4_z[f"{fam}_orb28"]
        solv12_raw = b4_z[f"{fam}_solv12"]
        fp, md, sd = X[:, :512], X[:, 512:712], X[:, 712:]
        g_idx = b4_z[f"{fam}_graph_index"].astype(np.int64)
        decs = b4_s[f"{fam}_scaffold_decile"]
        fin_idx = np.flatnonzero(np.isfinite(y))
        r_m = np.isin(decs[fin_idx], [2 * fold, 2 * fold + 1])
        q_m = decs[fin_idx] == ((2 * fold + 2) % 10)
        p_m = ~(r_m | q_m)
        P, Q, R = fin_idx[p_m], fin_idx[q_m], fin_idx[r_m]
        row_R = R.astype(np.int64)
        steps_def = max(1000, round(24.0 * len(P) / 32))
        warmup_def, ema_decay = 120, 0.992

    osc = fit_feature_scaler(orb28, P)
    ssc = fit_feature_scaler(solv12_raw, P)
    orb_x = transform_orbital_features(orb28, osc)
    solv12 = transform_solvent_features(solv12_raw, ssc)
    s12_ref, sd_ref = fit_nonpolar_reference_solvent(solv12, sd, solv12_raw, P)

    pack = {
        "fp": fp, "md": md, "sd": sd, "graph_index": g_idx,
        "orb_x": orb_x, "solv12": solv12,
        "mol_id": mol_ids, "solv_id": solv_ids,
        "s12_ref": s12_ref, "sd_ref": sd_ref,
        "orb_scaler": osc, "solv_scaler": ssc,
    }
    if electronic_mode is not None:
        if electronic_mode in ("E2",):
            gap_sc = fit_scalar_scaler(orb28[:, 0], P)
            pack["hk_gap_2d"] = transform_scalar_with_missing(orb28[:, 0], gap_sc)
            pack["hk_gap_scaler"] = gap_sc
        if electronic_mode in ("E1", "E4"):
            if not surrogate_file:
                raise ValueError(f"--surrogate-file is required for --electronic-mode {electronic_mode}.")
            with np.load(surrogate_file, allow_pickle=False) as sz:
                key = f"{task}_f{fold}_pred_ev"
                pred_ev = sz[key].astype(np.float64) if key in sz else sz["pred_ev"].astype(np.float64)
            ev_sc = fit_scalar_scaler(pred_ev, P)
            pack["pred_ev_2d"] = transform_scalar_with_missing(pred_ev, ev_sc)
            pack["pred_ev_scaler"] = ev_sc
    for ep in ext_evals.values():
        ep["orb_x"] = transform_orbital_features(ep["orb28"], osc)
        ep["solv12"] = transform_solvent_features(ep["solv12_raw"], ssc)
    return graphs, pack, P, Q, R, row_R, y, orb28, steps_def, warmup_def, ema_decay, ext_evals


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train OrbitalSolv-Net or controlled baselines/ablations.")
    ap.add_argument("--bench", choices=["B1", "B2", "B3", "B4_xanthene", "B4_cyanine"], required=True)
    ap.add_argument("--task", choices=["abs", "emi", "plqy"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="OrbitalSolv_v2_clean")
    ap.add_argument("--train-frac", type=float, default=1.0, choices=[0.05, 0.10, 0.25, 0.50, 1.0])
    ap.add_argument("--repeat", type=int, default=None, choices=[0, 1, 2], help="Fixed-budget 5% whole-scaffold repeat index (0..2).")
    ap.add_argument("--electronic-mode", choices=list(E_MODES), default=None, help="Optional E0..E4 electronic-prior control on KPGT_Fair_Concat.")
    ap.add_argument("--surrogate-file", type=str, default=None, help="Row-aligned surrogate eV archive for E1/E4.")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.597e-4)
    ap.add_argument("--wd", type=float, default=0.0219)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--pretrained-path", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default="runs")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    is_wl = args.task in ("abs", "emi")
    spec = get_arch_spec(args.arch, is_wl)
    data_root = resolve_data_root(args.data_root)

    frac_tag = f"_lc{int(round(args.train_frac * 100)):02d}" if args.train_frac < 0.999 else ""
    rep_tag = f"_r{args.repeat}" if args.repeat is not None else ""
    elec_tag = f"_{args.electronic_mode}" if args.electronic_mode is not None else ""
    out_dir = Path(args.output_dir) / args.bench / f"{args.task}_{args.arch}{elec_tag}_f{args.fold}_s{args.seed}{frac_tag}{rep_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "result.json").exists():
        print(f"SKIP_DONE {out_dir}")
        return

    graphs, pack, P, Q, R, row_R, y, orb28, steps_def, warmup_def, ema_decay, ext_evals = load_benchmark_data(
        data_root, args.bench, args.task, args.fold, args.train_frac,
        repeat=args.repeat, electronic_mode=args.electronic_mode, surrogate_file=args.surrogate_file,
    )
    steps = args.steps if args.steps > 0 else steps_def
    mol_ids, solv_ids = pack["mol_id"], pack["solv_id"]

    main_sched, aux_sched = build_unbiased_pair_schedule(
        P, mol_ids, solv_ids, np.isfinite(y), steps=steps, batch_size=32, n_aux_pairs=spec["n_aux_pairs"], seed=args.seed
    )

    anc_meta = raw_meta = None
    if is_wl:
        if args.arch in ("LiGhT_Scratch", "KPGT_Fair") or args.arch in CONCAT_ARMS:
            e_orb0 = np.zeros(len(y), dtype=np.float32)
            has_gap = np.zeros(len(y), dtype=np.float32)
            e_P = EV_CONST / y[P]
            t_mean, t_scale = float(e_P.mean()), max(1e-4, float(e_P.std()))
            mean_e_val = t_mean
            for ep in ext_evals.values():
                ep["e_orb0"] = np.zeros(len(ep["y"]), dtype=np.float32)
                ep["has_gap"] = np.zeros(len(ep["y"]), dtype=np.float32)
        elif args.arch == "A1_linear_huckel":
            raw_meta = fit_raw_unprotected_1d_huckel(orb28, y, P)
            e_orb0, has_gap = apply_raw_unprotected_1d_huckel(orb28, raw_meta)
            mean_e_val = float(raw_meta["mean_e"])
            e_step0 = compute_step0_1d_anchor_numpy(pack["orb_x"], e_orb0, has_gap, mean_e_val, use_quartic=False)
            res_P = (EV_CONST / y[P]) - e_step0[P]
            t_mean, t_scale = float(res_P.mean()), max(1e-4, float(res_P.std()))
            for ep in ext_evals.values():
                ep["e_orb0"], ep["has_gap"] = apply_raw_unprotected_1d_huckel(ep["orb28"], raw_meta)
        elif args.arch == "A2_gated_1d_huckel":
            anc_meta = fit_safe_orbital_anchor(orb28, y, P)
            e_orb0, has_gap = apply_safe_orbital_anchor(orb28, anc_meta)
            mean_e_val = float(anc_meta["mean_e"])
            e_step0 = compute_step0_1d_anchor_numpy(pack["orb_x"], e_orb0, has_gap, mean_e_val, use_quartic=True)
            res_P = (EV_CONST / y[P]) - e_step0[P]
            t_mean, t_scale = float(res_P.mean()), max(1e-4, float(res_P.std()))
            for ep in ext_evals.values():
                ep["e_orb0"], ep["has_gap"] = apply_safe_orbital_anchor(ep["orb28"], anc_meta)
        else:
            anc_meta = fit_safe_orbital_anchor(orb28, y, P)
            e_orb0, has_gap = apply_safe_orbital_anchor(orb28, anc_meta)
            mean_e_val = float(anc_meta["mean_e"])
            e_step0 = compute_step0_clean_anchor_numpy(pack["orb_x"], e_orb0, has_gap, mean_e_val)
            res_P = (EV_CONST / y[P]) - e_step0[P]
            t_mean, t_scale = float(res_P.mean()), max(1e-4, float(res_P.std()))
            for ep in ext_evals.values():
                ep["e_orb0"], ep["has_gap"] = apply_safe_orbital_anchor(ep["orb28"], anc_meta)
        pack.update({"e_orb0": e_orb0, "has_gap": has_gap})
    else:
        t_mean, t_scale = float(y[P].mean()), max(1e-4, float(y[P].std()))
        mean_e_val = 0.0

    torch.manual_seed(args.seed)
    encoder = build_light_backbone(
        device="cpu",
        load_pretrained=spec["load_pretrained"],
        pretrained_path=args.pretrained_path or (data_root / "pretrained" / "base.pth"),
    )
    predictor = copy.deepcopy(encoder.predictor)
    model = UnifiedBenchTransformer(
        encoder=encoder,
        predictor=predictor,
        arch=args.arch,
        task_type="wavelength" if is_wl else "plqy",
        seed=args.seed,
        mean_e=mean_e_val,
        solv12_ref=torch.from_numpy(pack["s12_ref"]),
        sd200_ref=torch.from_numpy(pack["sd_ref"]),
        dropout=spec["dropout"],
        use_bf16=args.bf16,
        electronic_mode=args.electronic_mode,
    ).to(device)

    opt = torch.optim.AdamW(model.parameter_groups(base_lr=args.lr, head_lr_mult=spec["head_lr_mult"], weight_decay=args.wd))
    ema = ModelEMA(model, max_decay=ema_decay, start_step=warmup_def)
    torch.manual_seed(args.seed + 20261014)

    t0 = time.time()
    for step in range(1, steps + 1):
        frac = cosine_lr_factor(step, steps, warmup=warmup_def)
        for pg in opt.param_groups:
            pg["lr"] = (1e-9 + (args.lr - 1e-9) * frac) * pg["lr_scale"]

        model.train()
        opt.zero_grad(set_to_none=True)

        m_rows = main_sched[step - 1]
        a_rows = aux_sched[step - 1]
        n_main = len(m_rows)
        full_rows = np.concatenate([m_rows, a_rows]) if len(a_rows) > 0 else m_rows
        g, fp, md, sd, ox, s12, hk2, ev2 = batch_tensors(graphs, pack, full_rows, device=device)

        if is_wl:
            eo = torch.from_numpy(pack["e_orb0"][full_rows]).to(device)
            hg = torch.from_numpy(pack["has_gap"][full_rows]).to(device)
            y_nm = torch.from_numpy(y[full_rows].astype(np.float32)).to(device)
            pred_e = model.forward_wavelength(g, fp, md, sd, ox, s12, eo, hg, t_mean, t_scale, hk_gap_2d=hk2, pred_ev_2d=ev2)
            loss_main, _ = composite_wavelength_loss(pred_e[:n_main], y_nm[:n_main])
            if spec["pair_weight"] > 0:
                _, pred_nm_all = composite_wavelength_loss(pred_e, y_nm)
                m_t = torch.from_numpy(mol_ids[full_rows]).to(device)
                s_t = torch.from_numpy(solv_ids[full_rows]).to(device)
                loss_p = composite_shift_loss(pred_nm_all, y_nm, m_t, s_t)
                loss = loss_main + spec["pair_weight"] * loss_p
            else:
                loss = loss_main
        else:
            y_q = torch.from_numpy(y[full_rows].astype(np.float32)).to(device)
            pred_q = model.forward_plqy(g, fp, md, sd, ox, s12, t_mean, t_scale)
            loss_main = composite_plqy_loss(pred_q[:n_main], y_q[:n_main], t_scale)
            if spec["pair_weight"] > 0:
                m_t = torch.from_numpy(mol_ids[full_rows]).to(device)
                s_t = torch.from_numpy(solv_ids[full_rows]).to(device)
                loss_p = composite_shift_loss(pred_q / t_scale, y_q / t_scale, m_t, s_t, huber_beta=0.18, huber_weight=0.65, mse_scale=0.80)
                loss = loss_main + spec["pair_weight"] * loss_p
            else:
                loss = loss_main

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        ema.update(model, step)

    eval_m = ema.module
    elapsed = round(time.time() - t0, 2)
    want_decomp = is_wl and (args.bench == "B3") and (args.arch == "OrbitalSolv_v2_clean")

    if is_wl:
        q_pred, _, _ = eval_pack_wl(eval_m, graphs, pack, Q, t_mean, t_scale, device=device, want_decomp=False)
        r_pred, n_clip_r, r_decomp = eval_pack_wl(eval_m, graphs, pack, R, t_mean, t_scale, device=device, want_decomp=want_decomp)
    else:
        q_pred, _, _ = eval_pack_plqy(eval_m, graphs, pack, Q, t_mean, t_scale, device=device)
        r_pred, n_clip_r, _ = eval_pack_plqy(eval_m, graphs, pack, R, t_mean, t_scale, device=device)
        r_decomp = None

    save_payload = dict(
        rows_R=row_R, y_R=y[R], mol_R=mol_ids[R], solv_R=solv_ids[R], pred_R=r_pred,
        rows_Q=Q, y_Q=y[Q], pred_Q=q_pred,
    )
    if r_decomp is not None:
        for dk, dv in r_decomp.items():
            save_payload[f"R_{dk}"] = dv

    ext_maes = {}
    for ek, ep in ext_evals.items():
        all_e_rows = np.arange(len(ep["y"]), dtype=np.int64)
        if is_wl:
            ep_pred, _, _ = eval_pack_wl(eval_m, ep["graphs"], ep, all_e_rows, t_mean, t_scale, device=device, want_decomp=False)
        else:
            ep_pred, _, _ = eval_pack_plqy(eval_m, ep["graphs"], ep, all_e_rows, t_mean, t_scale, device=device)
        save_payload[f"{ek}_pred"] = ep_pred
        save_payload[f"{ek}_y"] = ep["y"]
        save_payload[f"{ek}_mol"] = ep["mol"]
        save_payload[f"{ek}_solv"] = ep["solv"]
        save_payload[f"{ek}_rows"] = ep["rows"]
        save_payload[f"{ek}_unseen_in_fluodb"] = ep["unseen_in_fluodb"]
        ext_maes[ek] = round(float(np.abs(ep_pred - ep["y"]).mean()), 5)

    torch.save({
        "model_state_dict": eval_m.state_dict(), "args": vars(args),
        "target_mean": t_mean, "target_scale": t_scale, "mean_e": mean_e_val,
        "anchor": anc_meta if anc_meta is not None else raw_meta,
        "orb_scaler": pack["orb_scaler"], "solv_scaler": pack["solv_scaler"],
        "solv12_ref": pack["s12_ref"], "sd200_ref": pack["sd_ref"],
    }, out_dir / "model.pt")
    np.savez_compressed(out_dir / "predictions.npz", **save_payload)
    res = {
        "bench": args.bench,
        "task": args.task,
        "fold": args.fold,
        "seed": args.seed,
        "arch": args.arch,
        "train_frac": args.train_frac,
        "steps": steps,
        "Q_MAE": round(float(np.abs(q_pred - y[Q]).mean()), 5),
        "R_MAE": round(float(np.abs(r_pred - y[R]).mean()), 5),
        "R_RMSE": round(float(np.sqrt(np.mean((r_pred - y[R]) ** 2))), 5),
        "clipped_R": int(n_clip_r),
        "ext_MAE": ext_maes,
        "seconds": elapsed,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("BENCH_DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
