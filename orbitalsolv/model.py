"""Complete benchmark model, ablation ladder, and four module controls."""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .electronic_priors import (
    E_MODES,
    EXPECTED_INPUT_DIMS,
    assemble_concat_input,
    build_concat_mlp,
)
from .model_v2 import CleanOrbitalAnchor, PretrainedTrunkReactionField
from .priors_and_losses import EV_CONST

ARCH_CHOICES = [
    "LiGhT_Scratch",
    "KPGT_Fair",
    "A1_linear_huckel",
    "A2_gated_1d_huckel",
    "A3_full_28d_orbital",
    "A4_shift_loss",
    "OrbitalSolv_v2_clean",
    "Scratch_v2_clean",
    "KPGT_Fair_Concat",
    "KPGT_Fair_Concat_PairLoss",
    "KPGT_Fair_Concat_PairLoss_HeadLR18",
    "Concat_ChannelRF_PairLoss",
]

CONCAT_ARMS = {
    "KPGT_Fair_Concat",
    "KPGT_Fair_Concat_PairLoss",
    "KPGT_Fair_Concat_PairLoss_HeadLR18",
    "Concat_ChannelRF_PairLoss",
}


def fit_raw_unprotected_1d_huckel(orb28: np.ndarray, y_nm: np.ndarray, train_idx: np.ndarray) -> dict:
    tr = np.asarray(train_idx, dtype=np.int64)
    y_tr = np.asarray(y_nm[tr], dtype=np.float64)
    tr_v = tr[np.isfinite(y_tr) & (y_tr > 50.0)]
    e_tr = EV_CONST / np.asarray(y_nm[tr_v], dtype=np.float64)
    mean_e = float(e_tr.mean())
    gaps = np.asarray(orb28[:, 0], dtype=np.float64)
    fit_rows = tr_v[np.isfinite(gaps[tr_v])]
    a, b = np.polyfit(gaps[fit_rows], EV_CONST / np.asarray(y_nm[fit_rows], dtype=np.float64), 1)
    return {"a": float(a), "b": float(b), "mean_e": mean_e}


def apply_raw_unprotected_1d_huckel(orb28: np.ndarray, meta: dict):
    gaps = np.asarray(orb28[:, 0], dtype=np.float64)
    has_gap = np.isfinite(gaps)
    e_lin_raw = np.where(has_gap, meta["a"] * np.nan_to_num(gaps, nan=0.0) + meta["b"], meta["mean_e"])
    return e_lin_raw.astype(np.float32), has_gap.astype(np.float32)


def compute_step0_1d_anchor_numpy(orb_x: np.ndarray, e_lin: np.ndarray, has_gap: np.ndarray, mean_e: float, use_quartic: bool) -> np.ndarray:
    z_gap = orb_x[:, 0].astype(np.float64)
    w_prior = has_gap.astype(np.float64) / (1.0 + (z_gap / 3.0) ** 4) if use_quartic else has_gap.astype(np.float64)
    gamma0 = (1.0 / (1.0 + math.exp(-2.0))) * w_prior
    return (mean_e + gamma0 * (e_lin.astype(np.float64) - mean_e)).astype(np.float32)


class OneDimHuckelAnchor(nn.Module):
    """Controlled 1D Hückel anchor for `A1` (unprotected) and `A2` (quartic `w_prior` gated)."""

    def __init__(self, mean_e: float = 2.40, use_quartic_gate: bool = False):
        super().__init__()
        self.register_buffer("mean_e", torch.tensor(float(mean_e), dtype=torch.float32))
        self.use_quartic_gate = bool(use_quartic_gate)
        init_raw_s = math.log(math.expm1(2.0))
        self.raw_scale = nn.Parameter(torch.tensor(init_raw_s, dtype=torch.float32)) if use_quartic_gate else None
        self.gate_1d = nn.Linear(1, 1)
        nn.init.zeros_(self.gate_1d.weight)
        nn.init.constant_(self.gate_1d.bias, 2.0)

    def forward(self, orb_x: torch.Tensor, e_lin: torch.Tensor, has_gap: torch.Tensor, return_alpha: bool = False):
        z_gap = orb_x[:, 0:1]
        if self.use_quartic_gate:
            s_gate = 1.0 + F.softplus(self.raw_scale)
            w_prior = has_gap / (1.0 + (z_gap.squeeze(-1) / s_gate) ** 4)
        else:
            w_prior = has_gap
        gamma = torch.sigmoid(self.gate_1d(z_gap).squeeze(-1)) * w_prior
        e_anc = self.mean_e + gamma * (e_lin - self.mean_e)
        if return_alpha:
            return e_anc, gamma
        return e_anc


class UnifiedBenchTransformer(nn.Module):
    """Unified wrapper implementing OrbitalSolv-Net, ablations (`A0..A5`), and factorial controls (`Concat*`)."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        arch: str,
        task_type: str,
        seed: int,
        mean_e: float,
        solv12_ref: torch.Tensor,
        sd200_ref: torch.Tensor,
        dropout: float = 0.08,
        use_bf16: bool = False,
        electronic_mode: str | None = None,
    ):
        super().__init__()
        self.arch = arch
        self.task_type = task_type
        self.use_bf16 = use_bf16
        if electronic_mode is not None:
            if electronic_mode not in E_MODES or arch != "KPGT_Fair_Concat" or task_type != "wavelength":
                raise ValueError("electronic_mode requires arch='KPGT_Fair_Concat' and wavelength task.")
        self.electronic_mode = electronic_mode

        self.encoder = encoder
        self.encoder.predictor = nn.Identity()
        for unused in ("sd_predictor", "mask_emb"):
            if hasattr(self.encoder, unused):
                delattr(self.encoder, unused)

        self.base_shared = nn.Sequential(*list(predictor.children())[:3])
        self.head_main = copy.deepcopy(predictor[3])

        torch.manual_seed(seed + 20261129)
        self.anchor = None
        self.concat_mlp = None
        self.trunk_rf = None
        self.qy_intrinsic_mlp = None
        self.qy_gate = None

        if arch in CONCAT_ARMS:
            in_dim = EXPECTED_INPUT_DIMS[electronic_mode] if electronic_mode is not None else (256 + 31 + 12)
            self.concat_mlp = build_concat_mlp(in_dim, dropout=dropout)
            if arch == "Concat_ChannelRF_PairLoss":
                self.trunk_rf = PretrainedTrunkReactionField(
                    solv12_ref=solv12_ref, sd200_ref=sd200_ref, orb_dim=31, dropout=dropout
                )
                if task_type != "wavelength":
                    self.qy_gate = nn.Parameter(torch.tensor(0.35))
        else:
            if task_type == "wavelength":
                if arch == "A1_linear_huckel":
                    self.anchor = OneDimHuckelAnchor(mean_e=mean_e, use_quartic_gate=False)
                elif arch == "A2_gated_1d_huckel":
                    self.anchor = OneDimHuckelAnchor(mean_e=mean_e, use_quartic_gate=True)
                elif arch in ("A3_full_28d_orbital", "A4_shift_loss", "OrbitalSolv_v2_clean", "Scratch_v2_clean"):
                    self.anchor = CleanOrbitalAnchor(orb_dim=31, mean_e=mean_e)

            if task_type == "plqy" and arch in ("OrbitalSolv_v2_clean", "Scratch_v2_clean"):
                self.qy_intrinsic_mlp = nn.Sequential(
                    nn.Linear(31 + 12, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(64, 1),
                )
                nn.init.zeros_(self.qy_intrinsic_mlp[-1].weight)
                nn.init.zeros_(self.qy_intrinsic_mlp[-1].bias)
                self.qy_gate = nn.Parameter(torch.tensor(0.35))

            if arch in ("OrbitalSolv_v2_clean", "Scratch_v2_clean"):
                self.trunk_rf = PretrainedTrunkReactionField(
                    solv12_ref=solv12_ref, sd200_ref=sd200_ref, orb_dim=31, dropout=dropout
                )

    def _encode(self, graph, fp, md, sd):
        if not self.use_bf16:
            z = self.encoder.forward_tune(graph, fp, md, sd)
        else:
            indicators = graph.ndata["vavn"]
            node_h = self.encoder.node_emb(graph.ndata["begin_end"], indicators)
            edge_h = self.encoder.edge_emb(graph.ndata["edge"], indicators)
            triplet_h = self.encoder.triplet_emb(node_h, edge_h, fp, md, sd, indicators)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                triplet_h = self.encoder.model(graph, triplet_h)
            triplet_h = triplet_h.float()
            graph.ndata["ht"] = triplet_h
            fp_vn = triplet_h[indicators == 1]
            md_vn = triplet_h[indicators == 2]
            sd_vn = triplet_h[indicators == 3]
            graph.remove_nodes(np.where(indicators.detach().cpu().numpy() >= 1)[0])
            import dgl
            readout = dgl.readout_nodes(graph, "ht", op=self.encoder.readout_mode)
            z = torch.cat([fp_vn, md_vn, sd_vn, readout], dim=-1)
        h_base = self.base_shared(z)
        return z, h_base

    def forward_wavelength(
        self,
        graph,
        fp,
        md,
        sd,
        orb_x,
        solv12,
        e_orb0,
        has_gap,
        t_mean: float,
        t_scale: float,
        return_decomposition: bool = False,
        hk_gap_2d: torch.Tensor | None = None,
        pred_ev_2d: torch.Tensor | None = None,
        clamp_dipolar: bool = False,
        clamp_hbond: bool = False,
        fixed_query: bool = False,
    ):
        z, h_base = self._encode(graph, fp, md, sd)
        if self.arch in CONCAT_ARMS:
            h_in = h_base
            n_dip = torch.zeros(h_base.size(0), device=h_base.device)
            n_hb = torch.zeros(h_base.size(0), device=h_base.device)
            if self.trunk_rf is not None:
                h_in, n_dip, n_hb = self.trunk_rf(
                    z, h_base, orb_x, sd, solv12,
                    clamp_dipolar=clamp_dipolar, clamp_hbond=clamp_hbond, fixed_query=fixed_query,
                )
            if self.electronic_mode is not None:
                mlp_in = assemble_concat_input(
                    self.electronic_mode, h_base, solv12, orb_x=orb_x, hk_gap_2d=hk_gap_2d, pred_ev_2d=pred_ev_2d
                )
            else:
                mlp_in = torch.cat([h_base, orb_x, solv12], dim=-1)
            raw_norm = self.head_main(h_in).squeeze(-1) + self.concat_mlp(mlp_in).squeeze(-1)
            e_tot = raw_norm * t_scale + t_mean
            if return_decomposition:
                zeros = torch.zeros_like(e_tot)
                return e_tot, {"e_intrinsic": e_tot, "e_anchor": zeros, "alpha": zeros, "d_dipolar": n_dip, "d_hbond": n_hb}
            return e_tot

        if self.trunk_rf is not None:
            h_eff, n_dip, n_hb = self.trunk_rf(
                z, h_base, orb_x, sd, solv12,
                clamp_dipolar=clamp_dipolar, clamp_hbond=clamp_hbond, fixed_query=fixed_query,
            )
            e_solute_trunk = self.head_main(h_base).squeeze(-1) * t_scale + t_mean
            e_tot_trunk = self.head_main(h_eff).squeeze(-1) * t_scale + t_mean
            de_solv = e_tot_trunk - e_solute_trunk
            e_anc, alpha = self.anchor(orb_x, e_orb0, has_gap, return_alpha=True)
            e_tot = e_anc + e_tot_trunk
            if return_decomposition:
                return e_tot, {
                    "e_intrinsic": e_anc + e_solute_trunk,
                    "e_anchor": e_anc,
                    "alpha": alpha,
                    "d_dipolar": de_solv * (n_dip / (n_dip + n_hb + 1e-8)),
                    "d_hbond": de_solv * (n_hb / (n_dip + n_hb + 1e-8)),
                }
            return e_tot

        e_graph = self.head_main(h_base).squeeze(-1) * t_scale + t_mean
        if self.anchor is not None:
            e_anc, alpha = self.anchor(orb_x, e_orb0, has_gap, return_alpha=True)
            e_tot = e_anc + e_graph
        else:
            e_anc = torch.zeros_like(e_graph)
            alpha = torch.zeros_like(e_graph)
            e_tot = e_graph
        if return_decomposition:
            zeros = torch.zeros_like(e_graph)
            return e_tot, {"e_intrinsic": e_tot, "e_anchor": e_anc, "alpha": alpha, "d_dipolar": zeros, "d_hbond": zeros}
        return e_tot

    def forward_plqy(self, graph, fp, md, sd, orb_x, solv12, t_mean: float, t_scale: float):
        z, h_base = self._encode(graph, fp, md, sd)
        if self.arch in CONCAT_ARMS:
            h_in = h_base
            if self.trunk_rf is not None:
                gate = torch.tanh(self.qy_gate)
                h_rf, _, _ = self.trunk_rf(z, h_base, orb_x, sd, solv12)
                h_in = h_base + gate * (h_rf - h_base)
            raw_norm = self.head_main(h_in).squeeze(-1) + self.concat_mlp(torch.cat([h_base, orb_x, solv12], dim=-1)).squeeze(-1)
            return raw_norm * t_scale + t_mean

        if self.trunk_rf is not None:
            gate = torch.tanh(self.qy_gate)
            h_rf, _, _ = self.trunk_rf(z, h_base, orb_x, sd, solv12)
            h_opt = h_base + gate * (h_rf - h_base)
            phys_res = gate * self.qy_intrinsic_mlp(torch.cat([orb_x, solv12], dim=-1)).squeeze(-1)
            raw_norm = self.head_main(h_opt).squeeze(-1) + phys_res
            return raw_norm * t_scale + t_mean
        return self.head_main(h_base).squeeze(-1) * t_scale + t_mean

    def parameter_groups(self, base_lr: float, head_lr_mult: float, weight_decay: float):
        enc_params = list(self.encoder.parameters()) + list(self.base_shared.parameters())
        if self.task_type == "plqy" or (self.trunk_rf is None and self.arch != "KPGT_Fair_Concat_PairLoss_HeadLR18"):
            enc_params = enc_params + list(self.head_main.parameters())
        enc_ids = {id(p) for p in enc_params}
        new_params = [p for p in self.parameters() if id(p) not in enc_ids and p.requires_grad]
        groups = [{"params": [p for p in enc_params if p.requires_grad], "lr": base_lr, "weight_decay": weight_decay, "lr_scale": 1.0}]
        if new_params:
            groups.append({"params": new_params, "lr": base_lr * head_lr_mult, "weight_decay": weight_decay * 0.5, "lr_scale": head_lr_mult})
        return groups


def get_arch_spec(arch: str, is_wl: bool) -> dict:
    load_pre = arch not in ("LiGhT_Scratch", "Scratch_v2_clean")
    pw = 0.20 if is_wl else 0.08
    if arch in ("LiGhT_Scratch", "KPGT_Fair"):
        return dict(load_pretrained=load_pre, head_lr_mult=1.0, pair_weight=0.0, n_aux_pairs=0, dropout=0.08)
    if arch == "KPGT_Fair_Concat":
        return dict(load_pretrained=True, head_lr_mult=1.8 if is_wl else 1.2, pair_weight=0.0, n_aux_pairs=0, dropout=0.08)
    if arch == "KPGT_Fair_Concat_PairLoss":
        return dict(load_pretrained=True, head_lr_mult=1.8 if is_wl else 1.2, pair_weight=pw, n_aux_pairs=3, dropout=0.08)
    if arch in ("KPGT_Fair_Concat_PairLoss_HeadLR18", "Concat_ChannelRF_PairLoss"):
        return dict(load_pretrained=True, head_lr_mult=1.8 if is_wl else 1.2, pair_weight=pw, n_aux_pairs=3, dropout=0.08)
    if arch in ("A1_linear_huckel", "A2_gated_1d_huckel", "A3_full_28d_orbital"):
        return dict(load_pretrained=True, head_lr_mult=1.8, pair_weight=0.0, n_aux_pairs=0, dropout=0.08)
    if arch == "A4_shift_loss":
        return dict(load_pretrained=True, head_lr_mult=1.8, pair_weight=0.20, n_aux_pairs=3, dropout=0.08)
    return dict(load_pretrained=load_pre, head_lr_mult=1.8 if is_wl else 1.2, pair_weight=pw, n_aux_pairs=3, dropout=0.08)
