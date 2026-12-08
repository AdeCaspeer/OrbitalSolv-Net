"""Predict from a saved training checkpoint and a dye/solvent CSV."""
from pathlib import Path
import argparse
import copy
import sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbitalsolv.backbone import build_light_backbone, collate_light_graphs
from orbitalsolv.model import UnifiedBenchTransformer, apply_raw_unprotected_1d_huckel
from orbitalsolv.descriptors import dye_orbital_features, solvent_physics_features
from orbitalsolv.priors_and_losses import (transform_orbital_features, transform_solvent_features,
    apply_safe_orbital_anchor, energy_to_nm_torch)
from prepare_datasets import _featurize_standard_912_part, _build_light_graph

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="CSV with smiles and solvent columns")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    task = ckpt["args"]["task"]
    is_wl = task in ("abs", "emi")
    df = pd.read_csv(args.input)
    if not len(df): raise ValueError("Input CSV is empty.")
    dyes = df["smiles"].astype(str).tolist()
    solvents = df["solvent"].astype(str).tolist()
    standard = {s: _featurize_standard_912_part(s) for s in set(dyes + solvents)}
    fp = np.stack([standard[s][0] for s in dyes]).astype(np.float32)
    md = np.nan_to_num(np.stack([standard[s][1] for s in dyes])).astype(np.float32)
    sd = np.nan_to_num(np.stack([standard[s][1] for s in solvents])).astype(np.float32)
    orb = np.stack([dye_orbital_features(s) for s in dyes])
    s12 = np.stack([solvent_physics_features(s) for s in solvents])
    ox = transform_orbital_features(orb, ckpt["orb_scaler"])
    sx = transform_solvent_features(s12, ckpt["solv_scaler"])
    if ckpt["anchor"] is None:
        eo = hg = np.zeros(len(df), dtype=np.float32)
    elif ckpt["args"]["arch"] == "A1_linear_huckel":
        eo, hg = apply_raw_unprotected_1d_huckel(orb, ckpt["anchor"])
    else:
        eo, hg = apply_safe_orbital_anchor(orb, ckpt["anchor"])
    encoder = build_light_backbone(load_pretrained=False)
    model = UnifiedBenchTransformer(
        encoder, copy.deepcopy(encoder.predictor), ckpt["args"]["arch"],
        "wavelength" if is_wl else "plqy", ckpt["args"]["seed"], ckpt["mean_e"],
        torch.as_tensor(ckpt["solv12_ref"]), torch.as_tensor(ckpt["sd200_ref"]),
    ).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    graphs = [_build_light_graph(s) for s in dyes]
    values = []
    with torch.no_grad():
        for start in range(0, len(df), 32):
            ix = np.arange(start, min(start + 32, len(df)))
            g = collate_light_graphs(graphs, ix, args.device)
            tensors = [torch.as_tensor(a[ix], device=args.device) for a in (fp, md, sd, ox, sx)]
            if is_wl:
                output = model.forward_wavelength(g, *tensors,
                    torch.as_tensor(eo[ix], device=args.device),
                    torch.as_tensor(hg[ix], device=args.device),
                    ckpt["target_mean"], ckpt["target_scale"])
                output = energy_to_nm_torch(output)
            else:
                output = model.forward_plqy(g, *tensors, ckpt["target_mean"], ckpt["target_scale"])
            values.extend(output.cpu().tolist())
    df["prediction_" + task] = values
    df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
