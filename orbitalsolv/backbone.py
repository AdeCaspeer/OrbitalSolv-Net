"""Self-contained KPGT `LiGhT` Graph Transformer builder, DGL batch collator, and path resolver.

Replaces server-specific runner wrappers with clean, configurable utilities using the integrated LiGhT encoder and graph utilities.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_data_root(cli_data_root: str | Path | None = None) -> Path:
    """Resolve dataset cache root from CLI `--data-root`, `ORBITALSOLV_DATA_ROOT`, or `./data`."""
    if cli_data_root is not None and str(cli_data_root).strip():
        return Path(cli_data_root).expanduser().resolve()
    env_val = os.environ.get("ORBITALSOLV_DATA_ROOT", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (REPO_ROOT / "data").resolve()


def resolve_pretrained_checkpoint(cli_ckpt: str | Path | None = None) -> Path:
    """Resolve KPGT ChEMBL29 pretrained `base.pth` checkpoint path."""
    if cli_ckpt is not None and str(cli_ckpt).strip():
        return Path(cli_ckpt).expanduser().resolve()
    env_val = os.environ.get("KPGT_PRETRAINED_PATH", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (resolve_data_root() / "pretrained" / "base.pth").resolve()


def _init_predictor_params(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)


def build_default_predictor(
    d_input_feats: int = 3072,
    n_tasks: int = 1,
    n_layers: int = 2,
    predictor_drop: float = 0.0,
    d_hidden_feats: int = 256,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Construct the standard 2-layer 256D KPGT readout predictor."""
    if n_layers == 1:
        predictor: nn.Module = nn.Linear(d_input_feats, n_tasks)
    else:
        layers = nn.ModuleList([
            nn.Linear(d_input_feats, d_hidden_feats),
            nn.Dropout(predictor_drop),
            nn.GELU(),
        ])
        for _ in range(n_layers - 2):
            layers.extend([
                nn.Linear(d_hidden_feats, d_hidden_feats),
                nn.Dropout(predictor_drop),
                nn.GELU(),
            ])
        layers.append(nn.Linear(d_hidden_feats, n_tasks))
        predictor = nn.Sequential(*layers)
    predictor.apply(_init_predictor_params)
    return predictor.to(device)


def build_light_backbone(
    device: str | torch.device = "cpu",
    load_pretrained: bool = True,
    pretrained_path: str | Path | None = None,
    config_name: str = "base",
    dropout: float = 0.0,
    d_fp_feats: int = 512,
    d_md_feats: int = 200,
    d_sd_feats: int = 200,
):
    """Instantiate the 12-layer 768D `LiGhTPredictor` encoder and attach a 2-layer 256D predictor."""
    from .graph import N_ATOM_TYPES, N_BOND_TYPES, Vocab
    from .encoder import LiGhTPredictor
    from .encoder_config import config_dict

    cfg = config_dict[config_name]
    vocab = Vocab(N_ATOM_TYPES, N_BOND_TYPES)
    encoder = LiGhTPredictor(
        d_node_feats=cfg["d_node_feats"],
        d_edge_feats=cfg["d_edge_feats"],
        d_g_feats=cfg["d_g_feats"],
        d_fp_feats=d_fp_feats,
        d_md_feats=d_md_feats,
        d_sd_feats=d_sd_feats,
        d_hpath_ratio=cfg["d_hpath_ratio"],
        n_mol_layers=cfg["n_mol_layers"],
        path_length=cfg["path_length"],
        n_heads=cfg["n_heads"],
        n_ffn_dense_layers=cfg["n_ffn_dense_layers"],
        input_drop=0.0,
        attn_drop=dropout,
        feat_drop=dropout,
        n_node_types=vocab.vocab_size,
    ).to(device)

    if load_pretrained:
        ckpt = resolve_pretrained_checkpoint(pretrained_path)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Pretrained KPGT checkpoint not found at {ckpt}. "
                "Download KPGT `base.pth` (see README.md) or pass `--pretrained-path` / set `KPGT_PRETRAINED_PATH`."
            )
        state = torch.load(str(ckpt), map_location="cpu")
        clean_state = {k.replace("module.", ""): v for k, v in state.items()}
        encoder.load_state_dict(clean_state, strict=False)

    encoder.predictor = build_default_predictor(
        d_input_feats=cfg["d_g_feats"] * 4,
        n_tasks=1,
        n_layers=2,
        predictor_drop=dropout,
        d_hidden_feats=256,
        device=device,
    )
    for unused in ("md_predictor", "fp_predictor", "node_predictor"):
        if hasattr(encoder, unused):
            delattr(encoder, unused)
    return encoder


def collate_light_graphs(graphs: list, graph_indices: np.ndarray | list[int], device: str | torch.device = "cpu"):
    """Batch precomputed DGL line-graphs and offset `edata['path']` node indices for `LiGhT`."""
    import dgl

    selected = [graphs[int(i)].clone() for i in graph_indices]
    batched = dgl.batch(selected)
    batched.edata["path"][:, :] = preprocess_batch_light(
        batched.batch_num_nodes(),
        batched.batch_num_edges(),
        batched.edata["path"][:, :],
    )
    return batched.to(device)


def preprocess_batch_light(batch_num, batch_num_target, tensor_data):
    batch_num = np.concatenate([[0], batch_num], axis=-1)
    cs_num = np.cumsum(batch_num)
    add_factors = np.concatenate(
        [[cs_num[i]] * batch_num_target[i] for i in range(len(cs_num) - 1)], axis=-1
    )
    return tensor_data + torch.from_numpy(add_factors).reshape(-1, 1)
