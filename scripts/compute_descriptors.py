"""Compute 28D heteroatom Hückel + ICT/BLA dye descriptors and 12D solvent descriptors.

Examples:
  # Single dye-solvent pair (prints JSON to stdout)
  python scripts/compute_descriptors.py \
      --dye "CN(C)c1ccc(cc1)C=CC=O" \
      --solvent "CCO"

  # Batch CSV processing (expects `smiles` and `solvent` columns by default)
  python scripts/compute_descriptors.py \
      --input-csv examples.csv \
      --output-csv examples_with_descriptors.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbitalsolv.descriptors import (  # noqa: E402
    DYE_NAMES_28,
    SOLV_NAMES_12,
    dye_orbital_features,
    sequential_featurize,
    solvent_physics_features,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute 2D Hückel/ICT dye and solvent descriptors.")
    ap.add_argument("--dye", type=str, default=None, help="Single dye SMILES string.")
    ap.add_argument("--solvent", type=str, default=None, help="Single solvent SMILES string.")
    ap.add_argument("--atom-maps", action="store_true", help="Include per-atom HOMO/LUMO/Delta_q maps in single-pair JSON.")
    ap.add_argument("--input-csv", type=str, default=None, help="Path to input CSV file.")
    ap.add_argument("--output-csv", type=str, default=None, help="Path to output CSV file.")
    ap.add_argument("--dye-col", type=str, default="smiles", help="Column name for dye SMILES in CSV.")
    ap.add_argument("--solvent-col", type=str, default="solvent", help="Column name for solvent SMILES in CSV.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.dye is not None:
        if args.atom_maps:
            orb, maps = dye_orbital_features(args.dye, return_atom_maps=True)
        else:
            orb, maps = dye_orbital_features(args.dye, return_atom_maps=False), None
        payload: dict[str, object] = {
            "dye_smiles": args.dye,
            "dye_orbital_28": {
                k: (None if not np.isfinite(v) else round(float(v), 6))
                for k, v in zip(DYE_NAMES_28, orb)
            },
        }
        if args.solvent is not None:
            solv = solvent_physics_features(args.solvent)
            payload["solvent_smiles"] = args.solvent
            payload["solvent_physics_12"] = {
                k: round(float(v), 6) for k, v in zip(SOLV_NAMES_12, solv)
            }
        if maps is not None:
            payload["atom_orbital_maps"] = {
                "canonical_smiles": maps["canonical_smiles"],
                "atom_homo": [round(float(x), 6) for x in maps["atom_homo"]],
                "atom_lumo": [round(float(x), 6) for x in maps["atom_lumo"]],
                "atom_dq": [round(float(x), 6) for x in maps["atom_dq"]],
            }
        print(json.dumps(payload, indent=2))
        return

    if not args.input_csv or not args.output_csv:
        raise SystemExit("Provide either `--dye` (optional `--solvent`) or both `--input-csv` and `--output-csv`.")

    df = pd.read_csv(args.input_csv)
    if args.dye_col not in df.columns:
        raise KeyError(f"Missing dye column {args.dye_col!r} in {args.input_csv}")

    uniq_dyes = list(dict.fromkeys(df[args.dye_col].astype(str).tolist()))
    dye_vecs = sequential_featurize(
        dye_orbital_features,
        uniq_dyes,
        default_factory=lambda: np.full(len(DYE_NAMES_28), np.nan, dtype=np.float64),
        label="dyes",
        log_every=500,
    )
    dye_map = dict(zip(uniq_dyes, dye_vecs))
    orb_mat = np.stack([dye_map[s] for s in df[args.dye_col].astype(str)], axis=0)
    orb_df = pd.DataFrame(orb_mat, columns=DYE_NAMES_28, index=df.index)

    parts = [df, orb_df]
    if args.solvent_col in df.columns:
        uniq_solvs = list(dict.fromkeys(df[args.solvent_col].astype(str).tolist()))
        solv_vecs = sequential_featurize(
            solvent_physics_features,
            uniq_solvs,
            default_factory=lambda: np.zeros(len(SOLV_NAMES_12), dtype=np.float64),
            label="solvents",
            log_every=200,
        )
        solv_map = dict(zip(uniq_solvs, solv_vecs))
        solv_mat = np.stack([solv_map[s] for s in df[args.solvent_col].astype(str)], axis=0)
        parts.append(pd.DataFrame(solv_mat, columns=SOLV_NAMES_12, index=df.index))

    out_df = pd.concat(parts, axis=1)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} rows x {len(out_df.columns)} columns to {out_path}")


if __name__ == "__main__":
    main()
