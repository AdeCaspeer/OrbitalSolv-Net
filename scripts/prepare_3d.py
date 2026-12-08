"""Build RDKit conformers for the two Uni-Mol baseline runners."""
from pathlib import Path
import argparse
import pickle
import sys
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbitalsolv.integrity import canonical_smiles

def conformer(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    result = AllChem.EmbedMolecule(mol, params)
    if result != 0:
        params.useRandomCoords = True
        result = AllChem.EmbedMolecule(mol, params)
    if result != 0:
        return {"atoms": [], "coords": None, "ok_embed": False, "ok_mmff": False}
    mmff = False
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
            mmff = True
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    except ValueError:
        pass
    mol = Chem.RemoveHs(mol, sanitize=False)
    return {"atoms": [a.GetSymbol() for a in mol.GetAtoms()],
            "coords": np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32),
            "ok_embed": True, "ok_mmff": mmff}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    root = Path(args.data_root)
    dyes, solvents = set(), set()
    for task in ("abs", "emi", "plqy"):
        z = np.load(root / "processed" / f"protected_fluo_{task}.npz")
        rows = np.concatenate([z[k] for k in ("P", "Q", "R")])
        dyes.update(map(canonical_smiles, z["smiles"][rows]))
        solvents.update(map(canonical_smiles, z["solvent"][rows]))
    b4 = np.load(root / "processed" / "b4_features.npz")
    dyes.update(map(str, b4["dye_vocab"]))
    solvents.update(map(str, b4["solv_vocab"]))
    output = {}
    for label, values in (("dyes", dyes), ("solvents", solvents)):
        output[label] = {}
        for i, smiles in enumerate(sorted(values)):
            output[label][smiles] = conformer(smiles)
            if i % 500 == 0: print(label, i, "/", len(values), flush=True)
    with (root / "processed" / "rdkit_3d_conformers.pkl").open("wb") as handle:
        pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == "__main__":
    main()
