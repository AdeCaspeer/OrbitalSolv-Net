"""Validate packaged indices and sealed-dye identity hashes."""
from pathlib import Path
import hashlib
import json
import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"

def canonical_smiles(value):
    value = str(value)
    mol = Chem.MolFromSmiles(value)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else value

def identity_hash(value):
    return hashlib.sha256(canonical_smiles(value).encode("utf-8")).hexdigest()

def verify_release():
    for manifest_name in ("SPLIT_MANIFEST.json", "LC_SPLIT_MANIFEST.json", "INTEGRITY.json"):
        manifest = json.loads((SPLITS / manifest_name).read_text())
        for name, expected in manifest["files"].items():
            path = SPLITS / name
            if not path.is_file():
                raise FileNotFoundError(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
    identity = np.load(SPLITS / "identity_hashes.npz", allow_pickle=False)
    sealed = set(identity["sealed_sha256"].tolist())
    audit = json.loads((SPLITS / "identity_audit.json").read_text())
    assert audit["sealed_source_dyes"] == 2602
    assert len(sealed) == audit["sealed_canonical_dyes"]
    for task in ("abs", "emi", "plqy"):
        hashes = identity[f"{task}_row_sha256"]
        ex = np.load(SPLITS / "exclusions" / f"{task}_exclusions.npz")["excluded"]
        assert np.array_equal(np.isin(hashes, list(sealed)), ex)
        for bench in ("B1_scaffold_5fold", "B2_pi_core_5fold"):
            z = np.load(SPLITS / f"{bench}_{task}.npz", allow_pickle=False)
            for fold in range(5):
                parts = [z[f"{key}_{fold}"] for key in ("P", "Q", "R")]
                groups = [set(hashes[rows].tolist()) for rows in parts]
                assert all(not ex[rows].any() for rows in parts)
                assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        z = np.load(SPLITS / f"B3_fluodb_masks_{task}.npz")
        assert all(not ex[z[key]].any() for key in ("P", "Q", "R"))
    for task in ("abs", "emi", "plqy"):
        base = np.load(SPLITS / f"B1_scaffold_5fold_{task}.npz")
        lc = np.load(SPLITS / f"B1_lc_subsplits_{task}.npz")
        for fold in range(5):
            previous = set()
            for pct in (5, 10, 25, 50, 100):
                current = set(lc[f"P_{fold}_f{pct:02d}"].tolist())
                assert previous <= current <= set(base[f"P_{fold}"].tolist())
                previous = current
            assert previous == set(base[f"P_{fold}"].tolist())
            for key in ("Q", "R"):
                assert np.array_equal(lc[f"{key}_{fold}"], base[f"{key}_{fold}"])
    rep_z = np.load(SPLITS / "B1_fixed05_repeats.npz", allow_pickle=False)
    for task in ("abs", "emi", "plqy"):
        base = np.load(SPLITS / f"B1_scaffold_5fold_{task}.npz")
        ex = np.load(SPLITS / "exclusions" / f"{task}_exclusions.npz")["excluded"]
        for fold in range(5):
            base_p = set(base[f"P_{fold}"].tolist())
            assert np.array_equal(rep_z[f"Q_{task}_f{fold}"], base[f"Q_{fold}"])
            assert np.array_equal(rep_z[f"R_{task}_f{fold}"], base[f"R_{fold}"])
            for rep in range(3):
                sub_p = rep_z[f"P_{task}_r{rep}_f{fold}"]
                assert not ex[sub_p].any()
                assert set(sub_p.tolist()) <= base_p
    b4 = np.load(SPLITS / "B4_external_families.npz", allow_pickle=False)
    for family in ("xanthene", "cyanine"):
        assert not ({identity_hash(s) for s in b4[f"{family}_smiles"]} & sealed)
    return {"sealed_source_dyes": 2602, "sealed_overlap": 0,
            "benchmark_archives": 10, "learning_curve_archives": 3,
            "fixed05_repeat_splits": 45, "sha256": "verified"}

def verify_input_rows(task, smiles):
    with np.load(SPLITS / "identity_hashes.npz", allow_pickle=False) as z:
        expected = z[f"{task}_row_sha256"]
    cache = {}
    for s in set(map(str, smiles)):
        cache[s] = identity_hash(s)
    actual = np.array([cache[str(s)] for s in smiles])
    if not np.array_equal(actual, expected):
        raise ValueError(f"{task}: input dye identities/order differ from the published benchmark.")
