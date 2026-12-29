"""OrbitalSolv-Net: 2D Frontier-Orbital Priors and Cross-Solvent Paired Supervision for Solution Photophysics."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .conformers import (
    ENSEMBLE_3D_EXTRA_NAMES,
    PREREG_XTB_SPEC,
    STATIC_3D_NAMES,
    identify_donors_acceptors_and_axes,
    minimum_gap_fragment_smiles,
    optimize_dye_conformers_xtb,
    parse_xtb_stdout,
    primary_pi_component_atoms,
    union_cluster_did_bootstrap,
)
from .descriptors import (
    DYE_NAMES_28,
    SOLV_NAMES_12,
    dye_orbital_features,
    sequential_featurize,
    solvent_physics_features,
)
from .huckel import (
    CHARGE_SHIFT,
    NAMES_15,
    PARAM,
    TOPO_NAMES_18,
    conjugation_topology_counts,
    core_smiles,
    huckel_features_15,
    pi_atoms,
    pi_components,
    structural_flags,
)
from .priors_and_losses import (
    E_FLOOR_DEFAULT,
    EV_CONST,
    apply_leverage_orbital_prior,
    apply_safe_orbital_anchor,
    build_unbiased_pair_schedule,
    composite_plqy_loss,
    composite_shift_loss,
    composite_wavelength_loss,
    compute_step0_clean_anchor_numpy,
    energy_to_nm_numpy,
    energy_to_nm_torch,
    fit_feature_scaler,
    fit_leverage_orbital_prior,
    fit_nonpolar_reference_solvent,
    fit_safe_orbital_anchor,
    soft_saturate_gap,
    transform_orbital_features,
    transform_solvent_features,
)

if TYPE_CHECKING:
    from .model_v2 import (
        CleanOrbitalAnchor,
        ModelEMA,
        OrbitalSolvNetV2,
        PrecisionOrbitalAnchor,
        PretrainedTrunkReactionField,
        ReactionFieldSolvationHead,
    )

__version__ = "1.0.0"

_TORCH_EXPORTS = {
    "OrbitalSolvNet": (".model", "UnifiedBenchTransformer"),
    "CleanOrbitalAnchor": (".model_v2", "CleanOrbitalAnchor"),
    "ModelEMA": (".model_v2", "ModelEMA"),
    "OrbitalSolvNetV2": (".model_v2", "OrbitalSolvNetV2"),
    "PrecisionOrbitalAnchor": (".model_v2", "PrecisionOrbitalAnchor"),
    "PretrainedTrunkReactionField": (".model_v2", "PretrainedTrunkReactionField"),
    "ReactionFieldSolvationHead": (".model_v2", "ReactionFieldSolvationHead"),
    "E_MODES": (".electronic_priors", "E_MODES"),
    "EXPECTED_INPUT_DIMS": (".electronic_priors", "EXPECTED_INPUT_DIMS"),
}


def __getattr__(name: str):
    if name in _TORCH_EXPORTS:
        from importlib import import_module
        mod_name, attr_name = _TORCH_EXPORTS[name]
        mod = import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "OrbitalSolvNet",
    "__version__",
    "DYE_NAMES_28",
    "SOLV_NAMES_12",
    "NAMES_15",
    "TOPO_NAMES_18",
    "PARAM",
    "CHARGE_SHIFT",
    "EV_CONST",
    "E_FLOOR_DEFAULT",
    "dye_orbital_features",
    "solvent_physics_features",
    "sequential_featurize",
    "huckel_features_15",
    "core_smiles",
    "pi_atoms",
    "pi_components",
    "conjugation_topology_counts",
    "structural_flags",
    "CleanOrbitalAnchor",
    "PretrainedTrunkReactionField",
    "PrecisionOrbitalAnchor",
    "ReactionFieldSolvationHead",
    "OrbitalSolvNetV2",
    "ModelEMA",
    "fit_feature_scaler",
    "transform_orbital_features",
    "transform_solvent_features",
    "fit_safe_orbital_anchor",
    "apply_safe_orbital_anchor",
    "compute_step0_clean_anchor_numpy",
    "fit_leverage_orbital_prior",
    "apply_leverage_orbital_prior",
    "fit_nonpolar_reference_solvent",
    "build_unbiased_pair_schedule",
    "energy_to_nm_numpy",
    "energy_to_nm_torch",
    "soft_saturate_gap",
    "composite_wavelength_loss",
    "composite_shift_loss",
    "composite_plqy_loss",
    "E_MODES",
    "EXPECTED_INPUT_DIMS",
    "PREREG_XTB_SPEC",
    "STATIC_3D_NAMES",
    "ENSEMBLE_3D_EXTRA_NAMES",
    "primary_pi_component_atoms",
    "minimum_gap_fragment_smiles",
    "identify_donors_acceptors_and_axes",
    "parse_xtb_stdout",
    "optimize_dye_conformers_xtb",
    "union_cluster_did_bootstrap",
]
