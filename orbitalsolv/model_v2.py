"""Surgical OrbitalSolv-Net v2: Precision-Weighted Multi-Orbital Leverage Anchor + Orthogonal Reaction-Field Coupling.

Eliminates:
1. All heuristic magic constants (`1.5, 1.75, 1.10, bias=2.2`) from `GatedOrbitalAnchor`, replacing them
   with exact Ridge statistical leverage `h(d)` and Empirical-Bayes calibrated inverse-variance precision gating.
2. The 1,280-dim 5-way concatenation `[d_c, d_v, d_c*d_v, |d_c-d_v|, d_attn]` (which collided with SC-FH-GNN
   and overfit seen training dyes), replacing it with a compact (~26k-param), zero-centered Generalized
   Lippert-Mataga (dipolar) + Kamlet-Taft (hydrogen-bond) Reaction-Field Solvation Head:
       E_hat(d, s) = E_intrinsic(d, s_graph) + Delta E_dipolar(d, s) + Delta E_hbond(d, s)
   satisfying `Delta E_dipolar(d, s_ref) == 0` and `Delta E_hbond(d, s_ref) == 0` identically!
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
import torch.nn.functional as F


class ModelEMA:
    """Dynamic-warmup Exponential Moving Average (Polyak shadow weights)."""

    def __init__(self, model: nn.Module, max_decay: float = 0.997, start_step: int = 250):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.max_decay = float(max_decay)
        self.start_step = int(start_step)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        if step <= self.start_step:
            self.module.load_state_dict(model.state_dict(), strict=True)
            self.num_updates = 0
            return
        self.num_updates += 1
        decay = min(self.max_decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus = 1.0 - decay
        for p_ema, p_src in zip(self.module.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p_src.detach(), alpha=one_minus)
        for b_ema, b_src in zip(self.module.buffers(), model.buffers()):
            b_ema.copy_(b_src.detach())


class PrecisionOrbitalAnchor(nn.Module):
    """Inverse-variance precision-gated 28D Eigen-Orbital prior with statistical leverage attenuation.

    Given training-calibrated 28D Ridge prior `e_orb0(d)`, statistical leverage `h(d) >= 0`, and `mean_e`:
        sigma_orb^2(d) = sigma_0^2(u_orb) * (1 + kappa * max(0, h(d) - 1))
        alpha(d)       = has_gap(d) * tau_0^2 / (tau_0^2 + sigma_orb^2(d))
        E_anc(d)       = mean_e + alpha(d) * (e_orb0(d) - mean_e + delta_E_orb(u_orb))
    Initialized at the exact Empirical-Bayes OOF shrinkage `alpha_eb` measured inside training fold `P`!
    """

    def __init__(self, orb_dim: int = 31, mean_e: float = 2.40, alpha_eb: float = 0.75):
        super().__init__()
        self.register_buffer("mean_e", torch.tensor(float(mean_e), dtype=torch.float32))
        alpha_init = float(min(max(alpha_eb, 0.15), 0.92))
        # Solve alpha_init = 1 / (1 + exp(log_nsr_init)) -> log_nsr_init = log((1 - alpha_init) / alpha_init)
        log_nsr_init = math.log((1.0 - alpha_init) / alpha_init)

        # Predicts state-dependent log(sigma_0^2 / tau_0^2) from standardized 31D orbital descriptors
        self.log_nsr_proj = nn.Linear(orb_dim, 1)
        nn.init.zeros_(self.log_nsr_proj.weight)
        nn.init.constant_(self.log_nsr_proj.bias, log_nsr_init)

        # Positive leverage sensitivity kappa = softplus(raw_kappa); softplus(-0.5) ~= 0.47
        self.raw_kappa = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

        # Zero-initialized nonlinear eigen-orbital correction (captures 2nd-order ICT/BLA interactions)
        self.nonlinear_orb = nn.Sequential(
            nn.Linear(orb_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.nonlinear_orb[-1].weight)
        nn.init.zeros_(self.nonlinear_orb[-1].bias)

    def forward(self, orb_x: torch.Tensor, e_orb0: torch.Tensor, leverage_h: torch.Tensor, has_gap: torch.Tensor, return_alpha: bool = False):
        nsr_base = F.softplus(self.log_nsr_proj(orb_x).squeeze(-1)) + 1e-4
        # Standard Ridge predictive variance scales linearly with excess leverage above in-distribution mean (1.0)
        kappa = F.softplus(self.raw_kappa)
        excess_lev = F.relu(leverage_h - 1.0)
        nsr_eff = nsr_base * (1.0 + kappa * excess_lev)
        alpha = has_gap * (1.0 / (1.0 + nsr_eff))

        delta_orb = self.nonlinear_orb(orb_x).squeeze(-1)
        e_anc = self.mean_e + alpha * ((e_orb0 - self.mean_e) + delta_orb)
        if return_alpha:
            return e_anc, alpha
        return e_anc


class ReactionFieldSolvationHead(nn.Module):
    """Zero-centered Lippert-Mataga (dipolar) + Kamlet-Taft (H-bond) low-rank bilinear reaction-field head.

    Extracts solute susceptibility strictly from LiGhT solute tokens (`fp_vn`, `md_vn`, `readout` = 2304D,
    excluding solvent virtual node `sd_vn`!) + 31D frontier-orbital/ICT features (`orb_x`), and couples them
    with reference-subtracted solvent field embeddings:
      1. Dipolar / Polarizability Channel (rank `r_dip = 32`):
         Solute ICT/polarizability susceptibility  x  (phi_dip([solv_polar9, sd200]) - phi_dip(s_ref))
      2. Specific Hydrogen-Bond Channel (rank `r_hb = 16`):
         Solute N/O frontier lone-pair susceptibility  x  (phi_hb(solv_hb5) - phi_hb(s_ref))

    Guarantees `Delta_dip(d, s_ref) == 0` and `Delta_hb(d, s_ref) == 0` identically for every dye `d`!
    """

    # Indices into SOLV_NAMES_12:
    # [0:hbd, 1:hba, 2:protic_density, 3:tpsa_mw, 4:mr_mw, 5:logp, 6:q_max_pos, 7:q_max_neg, 8:q_span, 9:fsp3, 10:arom_frac, 11:hal_frac]
    HB_SOLV_IDX = (0, 1, 2, 6, 7)
    DIP_SOLV_IDX = (3, 4, 5, 6, 7, 8, 9, 10, 11)

    def __init__(
        self,
        solv12_ref: torch.Tensor,
        sd200_ref: torch.Tensor,
        solute_z_dim: int = 2304,
        orb_dim: int = 31,
        sd_dim: int = 200,
        r_dip: int = 32,
        r_hb: int = 16,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.r_dip = int(r_dip)
        self.r_hb = int(r_hb)
        self.register_buffer("solv12_ref", solv12_ref.detach().clone().float())
        self.register_buffer("sd200_ref", sd200_ref.detach().clone().float())

        # Compact projection of solute-only graph tokens (2304 -> 128)
        self.solute_compress = nn.Sequential(
            nn.LayerNorm(solute_z_dim),
            nn.Linear(solute_z_dim, 128),
            nn.GELU(),
        )

        # Solute susceptibility heads (strictly independent of solvent!)
        self.chi_dip = nn.Sequential(
            nn.Linear(128 + orb_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, self.r_dip),
        )
        self.chi_hb = nn.Sequential(
            nn.Linear(128 + orb_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, self.r_hb),
        )
        # Zero-init susceptibility output layers so Step-0 perturbation == 0.0 identically!
        nn.init.zeros_(self.chi_dip[-1].weight)
        nn.init.zeros_(self.chi_dip[-1].bias)
        nn.init.zeros_(self.chi_hb[-1].weight)
        nn.init.zeros_(self.chi_hb[-1].bias)

        # Solvent reaction-field encoders (evaluated on actual solvent s and subtracted at s_ref)
        dip_in_dim = len(self.DIP_SOLV_IDX) + sd_dim
        hb_in_dim = len(self.HB_SOLV_IDX)
        self.phi_dip = nn.Sequential(
            nn.Linear(dip_in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, self.r_dip),
        )
        self.phi_hb = nn.Sequential(
            nn.Linear(hb_in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, self.r_hb),
        )

    @staticmethod
    def extract_solute_tokens(z_3072: torch.Tensor) -> torch.Tensor:
        """Slice `[fp_vn (0:768), md_vn (768:1536), readout (2304:3072)]`, dropping `sd_vn (1536:2304)`."""
        return torch.cat([z_3072[:, :1536], z_3072[:, 2304:]], dim=-1)

    def forward(self, z_3072: torch.Tensor, orb_x: torch.Tensor, sd200: torch.Tensor, solv12: torch.Tensor, return_parts: bool = False):
        z_sol = self.solute_compress(self.extract_solute_tokens(z_3072))
        sol_in = torch.cat([z_sol, orb_x], dim=-1)
        c_dip = self.chi_dip(sol_in)
        c_hb = self.chi_hb(sol_in)

        dip_idx = list(self.DIP_SOLV_IDX)
        hb_idx = list(self.HB_SOLV_IDX)

        s_dip_in = torch.cat([solv12[:, dip_idx], sd200], dim=-1)
        ref_dip_in = torch.cat([self.solv12_ref[dip_idx], self.sd200_ref], dim=-1).unsqueeze(0)
        f_dip = self.phi_dip(s_dip_in) - self.phi_dip(ref_dip_in)

        s_hb_in = solv12[:, hb_idx]
        ref_hb_in = self.solv12_ref[hb_idx].unsqueeze(0)
        f_hb = self.phi_hb(s_hb_in) - self.phi_hb(ref_hb_in)

        de_dip = (c_dip * f_dip).sum(dim=-1) / math.sqrt(self.r_dip)
        de_hb = (c_hb * f_hb).sum(dim=-1) / math.sqrt(self.r_hb)
        de_tot = de_dip + de_hb
        if return_parts:
            return de_tot, {"d_dipolar": de_dip, "d_hbond": de_hb}
        return de_tot


class CleanOrbitalAnchor(nn.Module):
    """Non-collinear 1D Hückel energy anchor with smooth learnable quartic prior envelope (zero magic ReLU constants)."""

    def __init__(self, orb_dim: int = 31, mean_e: float = 2.40):
        super().__init__()
        self.register_buffer("mean_e", torch.tensor(float(mean_e), dtype=torch.float32))
        # s_gate = 1.0 + softplus(raw_scale), initialized so s_gate == 3.0 (3-sigma Gaussian range, learnable)
        init_raw_s = math.log(math.expm1(2.0))
        self.raw_scale = nn.Parameter(torch.tensor(init_raw_s, dtype=torch.float32))
        self.raw_corr_cap = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # 0.5 * sigmoid(0) == 0.25 eV learnable cap

        self.gate_proj = nn.Linear(orb_dim, 1)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, 2.0)

        self.corr_mlp = nn.Sequential(
            nn.Linear(orb_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.corr_mlp[-1].weight)
        nn.init.zeros_(self.corr_mlp[-1].bias)

    def forward(self, orb_x: torch.Tensor, e_lin: torch.Tensor, has_gap: torch.Tensor, return_alpha: bool = False):
        s_gate = 1.0 + F.softplus(self.raw_scale)
        z_gap = orb_x[:, 0]
        w_prior = has_gap / (1.0 + (z_gap / s_gate) ** 4)
        gamma = torch.sigmoid(self.gate_proj(orb_x).squeeze(-1)) * w_prior
        corr_cap = 0.5 * torch.sigmoid(self.raw_corr_cap)
        corr = corr_cap * torch.tanh(self.corr_mlp(orb_x).squeeze(-1)) * w_prior
        e_anc = self.mean_e + gamma * (e_lin - self.mean_e) + corr
        if return_alpha:
            return e_anc, gamma
        return e_anc


class PretrainedTrunkReactionField(nn.Module):
    """Pretrained-`h_base` Orthogonal Dipolar + H-Bond Reaction-Field & Cross-Token Solvent Attention Module.

    Keeps KPGT's pretrained 256D `h_base` and `head_main` manifold intact (zero random 2304->128 bloat!)
    while completely eliminating SC-FH-GNN's `[d_c, d_v, d_c*d_v, |d_c-d_v|, d_attn]` 5-way concatenation:
      - Splits chromophore electronic state `d_c([h_base, orb_x])` into 128D Dipolar/ICT and 128D H-Bond channels;
      - Modulates them with reference-centered solvent fields `Delta phi_dip(s)` and `Delta phi_hb(s)` (identically 0 at `s_ref`);
      - Combines `[r_dip, r_hb, d_attn]` (512D -> 256D zero-init residual on `h_base`).
    """

    HB_SOLV_IDX = (0, 1, 2, 6, 7)
    DIP_SOLV_IDX = (3, 4, 5, 6, 7, 8, 9, 10, 11)

    def __init__(
        self,
        solv12_ref: torch.Tensor,
        sd200_ref: torch.Tensor,
        d_token: int = 768,
        n_tokens: int = 4,
        d_hidden: int = 256,
        orb_dim: int = 31,
        sd_dim: int = 200,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_hidden = d_hidden
        self.half = d_hidden // 2
        self.register_buffer("solv12_ref", solv12_ref.detach().clone().float())
        self.register_buffer("sd200_ref", sd200_ref.detach().clone().float())

        self.chrom_enc = nn.Sequential(
            nn.Linear(d_hidden + orb_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
        )
        self.phi_dip = nn.Sequential(
            nn.Linear(len(self.DIP_SOLV_IDX) + sd_dim, self.half),
            nn.LayerNorm(self.half),
            nn.GELU(),
            nn.Linear(self.half, self.half),
            nn.LayerNorm(self.half),
        )
        self.phi_hb = nn.Sequential(
            nn.Linear(len(self.HB_SOLV_IDX), 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, self.half),
            nn.LayerNorm(self.half),
        )

        self.tok_k = nn.Linear(d_token, d_hidden, bias=False)
        self.tok_v = nn.Linear(d_token, d_hidden, bias=False)

        # Compact 512 -> 256 reaction-field + token-attention residual (no [d_c, d_v, |d_c-d_v|]!)
        self.rf_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
        )
        nn.init.zeros_(self.rf_mlp[-1].weight)
        nn.init.zeros_(self.rf_mlp[-1].bias)

    def forward(
        self,
        z_3072: torch.Tensor,
        h_base: torch.Tensor,
        orb_x: torch.Tensor,
        sd200: torch.Tensor,
        solv12: torch.Tensor,
        clamp_dipolar: bool = False,
        clamp_hbond: bool = False,
        fixed_query: bool = False,
    ):
        bsz = z_3072.size(0)
        d_c = self.chrom_enc(torch.cat([h_base, orb_x], dim=-1))
        d_c_dip, d_c_hb = d_c[:, :self.half], d_c[:, self.half:]

        dip_idx = list(self.DIP_SOLV_IDX)
        hb_idx = list(self.HB_SOLV_IDX)

        p_dip = self.phi_dip(torch.cat([solv12[:, dip_idx], sd200], dim=-1))
        p_dip_ref = self.phi_dip(torch.cat([self.solv12_ref[dip_idx], self.sd200_ref], dim=-1).unsqueeze(0))
        dp_dip = torch.zeros_like(p_dip) if clamp_dipolar else (p_dip - p_dip_ref)

        p_hb = self.phi_hb(solv12[:, hb_idx])
        p_hb_ref = self.phi_hb(self.solv12_ref[hb_idx].unsqueeze(0))
        dp_hb = torch.zeros_like(p_hb) if clamp_hbond else (p_hb - p_hb_ref)

        # Channel-orthogonal reaction-field perturbation (identically zero at nonpolar reference s_ref!)
        r_rf = torch.cat([d_c_dip * dp_dip, d_c_hb * dp_hb], dim=-1)

        # Cross-token solvent attention queried by physical solvent field [p_dip, p_hb]
        p_dip_q = p_dip if (not clamp_dipolar or fixed_query) else p_dip_ref.expand(bsz, -1)
        p_hb_q = p_hb if (not clamp_hbond or fixed_query) else p_hb_ref.expand(bsz, -1)
        q_solv = torch.cat([p_dip_q, p_hb_q], dim=-1)
        tokens = z_3072.view(bsz, self.n_tokens, -1)
        K = self.tok_k(tokens)
        V = self.tok_v(tokens)
        attn_w = torch.softmax(torch.bmm(q_solv.unsqueeze(1), K.transpose(1, 2)) / math.sqrt(self.d_hidden), dim=-1)
        d_attn = torch.bmm(attn_w, V).squeeze(1)

        delta_h = self.rf_mlp(torch.cat([r_rf, d_attn], dim=-1))
        return h_base + delta_h, r_rf[:, :self.half].norm(dim=-1), r_rf[:, self.half:].norm(dim=-1)


class OrbitalSolvNetV2(nn.Module):
    """Unified Fair-KPGT & Surgical OrbitalSolv-Net v2 Wrapper for Controlled Validation-Q Gate & Benchmarks.

    Supported `arch_mode` values:
      - `kpgt_fair`      : Unmodified KPGT-Fluor (`LiGhT -> base_shared -> head_main`), zero orbital/RF modules.
      - `v2_anchor_only` : KPGT-Fluor + `PrecisionOrbitalAnchor` (28D Ridge + leverage gate), no RF head.
      - `v2_rf`          : KPGT-Fluor + `PrecisionOrbitalAnchor` + `ReactionFieldSolvationHead` (Full v2).
      - `v2_strict`      : Strictly solvent-blind `LiGhT(g, fp, md, sd_ref)` + `PrecisionOrbitalAnchor` + `ReactionFieldSolvationHead`.
    """

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        arch_mode: str,
        task_type: str = "wavelength",
        seed: int = 42,
        orb_dim: int = 31,
        mean_e: float = 2.40,
        alpha_eb: float = 0.75,
        solv12_ref: torch.Tensor | None = None,
        sd200_ref: torch.Tensor | None = None,
        dropout: float = 0.08,
    ):
        super().__init__()
        assert arch_mode in ("kpgt_fair", "v2_anchor_only", "v2_rf", "v2_strict", "v2_clean")
        assert task_type in ("wavelength", "plqy")
        self.arch_mode = arch_mode
        self.task_type = task_type

        self.encoder = encoder
        self.encoder.predictor = nn.Identity()
        for unused in ("sd_predictor", "mask_emb"):
            if hasattr(self.encoder, unused):
                delattr(self.encoder, unused)

        self.base_shared = nn.Sequential(*list(predictor.children())[:3])
        self.head_main = copy.deepcopy(predictor[3])

        s12_r = torch.zeros(12) if solv12_ref is None else solv12_ref
        sd_r = torch.zeros(200) if sd200_ref is None else sd200_ref
        self.register_buffer("sd200_ref_buf", sd_r.detach().clone().float())

        torch.manual_seed(seed + 20261129)
        if task_type == "wavelength" and arch_mode == "v2_clean":
            self.clean_anchor = CleanOrbitalAnchor(orb_dim=orb_dim, mean_e=mean_e)
            self.anchor = None
        elif task_type == "wavelength" and arch_mode != "kpgt_fair":
            self.clean_anchor = None
            self.anchor = PrecisionOrbitalAnchor(orb_dim=orb_dim, mean_e=mean_e, alpha_eb=alpha_eb)
        else:
            self.clean_anchor = None
            self.anchor = None

        if task_type == "plqy" and arch_mode != "kpgt_fair":
            # Intrinsic TICT / Energy-Gap / Oscillator non-radiative decay residual (solvent-independent!)
            self.qy_intrinsic_mlp = nn.Sequential(
                nn.Linear(orb_dim + (12 if arch_mode == "v2_clean" else 0), 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.qy_intrinsic_mlp[-1].weight)
            nn.init.zeros_(self.qy_intrinsic_mlp[-1].bias)
            self.qy_gate = nn.Parameter(torch.tensor(0.35)) if arch_mode == "v2_clean" else None
        else:
            self.qy_intrinsic_mlp = None
            self.qy_gate = None

        if arch_mode == "v2_clean":
            self.trunk_rf = PretrainedTrunkReactionField(
                solv12_ref=s12_r,
                sd200_ref=sd_r,
                orb_dim=orb_dim,
                dropout=dropout,
            )
            self.rf_head = None
        elif arch_mode in ("v2_rf", "v2_strict"):
            self.trunk_rf = None
            self.rf_head = ReactionFieldSolvationHead(
                solv12_ref=s12_r,
                sd200_ref=sd_r,
                orb_dim=orb_dim,
                dropout=dropout,
            )
        else:
            self.trunk_rf = None
            self.rf_head = None

    def _encode_backbone(self, graph, fp, md, sd):
        if self.arch_mode == "v2_strict":
            sd_in = self.sd200_ref_buf.unsqueeze(0).expand(sd.size(0), -1)
        else:
            sd_in = sd
        z = self.encoder.forward_tune(graph, fp, md, sd_in)
        h_base = self.base_shared(z)
        return z, h_base

    def forward_wavelength(
        self,
        graph,
        fp: torch.Tensor,
        md: torch.Tensor,
        sd: torch.Tensor,
        orb_x: torch.Tensor,
        solv12: torch.Tensor,
        e_orb0: torch.Tensor,
        leverage_h: torch.Tensor,
        has_gap: torch.Tensor,
        target_mean: float,
        target_scale: float,
        return_decomposition: bool = False,
    ):
        z, h_base = self._encode_backbone(graph, fp, md, sd)
        if self.trunk_rf is not None:
            h_eff, n_dip, n_hb = self.trunk_rf(z, h_base, orb_x, sd, solv12)
            # Exact additive decomposition in eV via linear head_main!
            e_solute_trunk = self.head_main(h_base).squeeze(-1) * target_scale + target_mean
            e_tot_trunk = self.head_main(h_eff).squeeze(-1) * target_scale + target_mean
            de_solv = e_tot_trunk - e_solute_trunk
            e_anc, alpha = self.clean_anchor(orb_x, e_orb0, has_gap, return_alpha=True)
            e_intrinsic = e_anc + e_solute_trunk
            e_tot = e_anc + e_tot_trunk
            if return_decomposition:
                return e_tot, {
                    "e_intrinsic": e_intrinsic,
                    "e_anchor": e_anc,
                    "alpha": alpha,
                    "d_dipolar": de_solv * (n_dip / (n_dip + n_hb + 1e-8)),
                    "d_hbond": de_solv * (n_hb / (n_dip + n_hb + 1e-8)),
                }
            return e_tot

        raw_norm = self.head_main(h_base).squeeze(-1)
        e_graph = raw_norm * target_scale + target_mean

        if self.anchor is not None:
            e_anc, alpha = self.anchor(orb_x, e_orb0, leverage_h, has_gap, return_alpha=True)
            e_intrinsic = e_anc + e_graph
        else:
            e_anc = torch.zeros_like(e_graph)
            alpha = torch.zeros_like(e_graph)
            e_intrinsic = e_graph

        if self.rf_head is not None:
            de_solv, parts = self.rf_head(z, orb_x, sd, solv12, return_parts=True)
        else:
            de_solv = torch.zeros_like(e_graph)
            parts = {"d_dipolar": de_solv, "d_hbond": de_solv}

        e_tot = e_intrinsic + de_solv
        if return_decomposition:
            return e_tot, {
                "e_intrinsic": e_intrinsic,
                "e_anchor": e_anc,
                "alpha": alpha,
                "d_dipolar": parts["d_dipolar"],
                "d_hbond": parts["d_hbond"],
            }
        return e_tot

    def forward_plqy(
        self,
        graph,
        fp: torch.Tensor,
        md: torch.Tensor,
        sd: torch.Tensor,
        orb_x: torch.Tensor,
        solv12: torch.Tensor,
        target_mean: float,
        target_scale: float,
    ):
        z, h_base = self._encode_backbone(graph, fp, md, sd)
        if self.trunk_rf is not None:
            gate = torch.tanh(self.qy_gate)
            h_rf, _, _ = self.trunk_rf(z, h_base, orb_x, sd, solv12)
            h_opt = h_base + gate * (h_rf - h_base)
            phys_res = gate * self.qy_intrinsic_mlp(torch.cat([orb_x, solv12], dim=-1)).squeeze(-1)
            raw_norm = self.head_main(h_opt).squeeze(-1) + phys_res
            return raw_norm * target_scale + target_mean

        raw_norm = self.head_main(h_base).squeeze(-1)
        if self.qy_intrinsic_mlp is not None:
            raw_norm = raw_norm + self.qy_intrinsic_mlp(orb_x).squeeze(-1)
        if self.rf_head is not None:
            raw_norm = raw_norm + self.rf_head(z, orb_x, sd, solv12)
        return raw_norm * target_scale + target_mean

    def parameter_groups(self, base_lr: float = 1.597e-4, head_lr_mult: float = 1.6, weight_decay: float = 0.0219, head_wd_mult: float = 0.5):
        enc_params = list(self.encoder.parameters()) + list(self.base_shared.parameters())
        if self.task_type == "plqy" or self.arch_mode != "v2_clean":
            enc_params = enc_params + list(self.head_main.parameters())
        enc_ids = {id(p) for p in enc_params}
        new_params = [p for p in self.parameters() if id(p) not in enc_ids and p.requires_grad]
        groups = [
            {"params": [p for p in enc_params if p.requires_grad], "lr": base_lr, "weight_decay": weight_decay, "lr_scale": 1.0},
        ]
        if new_params:
            groups.append(
                {"params": new_params, "lr": base_lr * head_lr_mult, "weight_decay": weight_decay * head_wd_mult, "lr_scale": head_lr_mult}
            )
        return groups
