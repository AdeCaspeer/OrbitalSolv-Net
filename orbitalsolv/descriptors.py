"""28D SMILES-invariant heteroatom Hückel + ICT/BLA dye descriptors and 12D solvent descriptors.

Design properties:
1. Input SMILES strings are canonicalized prior to Kekulization and 2D layout, ensuring exact
   invariance under arbitrary SMILES atom renumberings.
2. First 15 dye columns match `huckel_features_15` bit-for-bit.
3. Next 13 dye columns extract frontier-orbital localization, intramolecular charge-transfer (ICT),
   heteroatom HOMO/LUMO densities, bond-length alternation (BLA) proxy, and rotor flexibility directly
   from the HOMO/LUMO eigenvectors of the active conjugated pi-subgraph (~3.5 ms/molecule on CPU).
4. 12 solvent descriptors separate hydrogen-bond donor/acceptor & protic density features from
   dipolarity/polarizability proxies (TPSA/MW, MolMR/MW, LogP, Gasteiger charge span, Fsp3, aromatic/halogen fractions).
"""
from __future__ import annotations

import time
import numpy as np

from .huckel import CHARGE_SHIFT, PARAM, pi_atoms

DYE_NAMES_28 = [
    # 15 base heteroatom Hückel descriptors
    "hk_gap", "hk_homo", "hk_lumo", "hk_gap2", "hk_gap_h1l", "hk_gap_hl1", "hk_overlap", "hk_tdm2",
    "hk_n_atoms", "hk_n_elec", "hk_n_hetero", "hk_gap_global", "hk_frac_pi", "hk_n_comp4", "hk_abs_charge",
    # 13 frontier-orbital localization, ICT, heteroatom density & BLA descriptors
    "ict_dipole", "ict_charge_sep", "ict_spatial_dist",
    "orb_ipr_homo", "orb_ipr_lumo",
    "orb_homo_N", "orb_lumo_N", "orb_homo_O", "orb_lumo_O", "orb_hetero_dq",
    "bond_order_mean", "bond_order_bla", "flex_rot_frac",
]

SOLV_NAMES_12 = [
    "solv_hbd", "solv_hba", "solv_protic_density",
    "solv_tpsa_mw", "solv_mr_mw", "solv_logp",
    "solv_q_max_pos", "solv_q_max_neg", "solv_q_span",
    "solv_fsp3", "solv_arom_frac", "solv_hal_frac",
]


def _count_rotatable_bonds_fast(mol) -> int:
    """O(|Bonds|) non-ring single-bond rotor count (avoids recursive SMARTS backtracking hangs on cages)."""
    from rdkit import Chem
    n_rot = 0
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetDegree() > 1 and a2.GetDegree() > 1:
                is_alkyne = any(nb.GetBondType() == Chem.BondType.TRIPLE for nb in a1.GetBonds()) or any(
                    nb.GetBondType() == Chem.BondType.TRIPLE for nb in a2.GetBonds()
                )
                if not is_alkyne:
                    n_rot += 1
    return n_rot


def dye_orbital_features(smiles: str, return_atom_maps: bool = False):
    """Compute 28 SMILES-invariant Hückel + ICT descriptors (and optional per-atom HOMO/LUMO maps)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    out = np.full(len(DYE_NAMES_28), np.nan, dtype=np.float64)
    mol0 = Chem.MolFromSmiles(str(smiles))
    if mol0 is None:
        return (out, None) if return_atom_maps else out
    canon_smi = Chem.MolToSmiles(mol0, canonical=True)
    mol = Chem.MolFromSmiles(canon_smi)
    if mol is None:
        return (out, None) if return_atom_maps else out

    n_heavy = max(1, mol.GetNumAtoms())
    n_rot = _count_rotatable_bonds_fast(mol)
    flex_rot_frac = float(n_rot) / float(n_heavy)
    abs_charge = sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms())

    Chem.Kekulize(mol, clearAromaticFlags=True)
    pi = pi_atoms(mol)
    if len(pi) < 2:
        out[27] = flex_rot_frac
        return (out, None) if return_atom_maps else out

    idx = sorted(pi)
    pos = {a: k for k, a in enumerate(idx)}
    h = np.zeros(len(idx), dtype=np.float64)
    kc = np.ones(len(idx), dtype=np.float64)
    syms = []
    for a in idx:
        at = mol.GetAtomWithIdx(a)
        sym = at.GetSymbol()
        syms.append(sym)
        hh, kk = PARAM.get((sym, pi[a]), (0.0, 1.0))
        h[pos[a]] = hh + CHARGE_SHIFT * at.GetFormalCharge() * (sym != "C")
        kc[pos[a]] = kk

    H_mat = np.diag(-h)
    adj = [[] for _ in idx]
    pi_bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            u, v = pos[i], pos[j]
            H_mat[u, v] = H_mat[v, u] = -np.sqrt(kc[u] * kc[v])
            adj[u].append(v)
            adj[v].append(u)
            pi_bonds.append((u, v))

    comp = -np.ones(len(idx), dtype=int)
    ncomp = 0
    for s in range(len(idx)):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = ncomp
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = ncomp
                    stack.append(v)
        ncomp += 1

    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    xy = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y] for a in idx], dtype=np.float64)

    best = None
    best_extra = None
    best_maps = None
    gaps = []
    levels_occ = []
    levels_vir = []

    for c in range(ncomp):
        m = np.flatnonzero(comp == c)
        ne = int(sum(pi[idx[k]] for k in m))
        evals, evecs = np.linalg.eigh(H_mat[np.ix_(m, m)])
        nocc = ne // 2
        levels_occ += list(evals[:nocc])
        levels_vir += list(evals[nocc:])
        if len(m) < 2 or nocc < 1 or nocc >= len(m):
            continue
        gap = float(evals[nocc] - evals[nocc - 1])
        gaps.append(gap)
        if best is None or gap < best[0]:
            ch = evecs[:, nocc - 1]
            cl = evecs[:, nocc]
            xy_m = xy[m]
            tdm = (ch * cl) @ xy_m
            best = (
                gap,
                float(evals[nocc - 1]),
                float(evals[nocc]),
                float(evals[nocc] - evals[nocc - 2]) if nocc >= 2 else np.nan,
                float(evals[nocc + 1] - evals[nocc - 1]) if nocc + 1 < len(m) else np.nan,
                float(np.abs(ch) @ np.abs(cl)),
                float(tdm @ tdm),
                float(len(m)),
                float(ne),
                float(sum(syms[k] != "C" for k in m)),
            )

            rho_h = ch * ch
            rho_l = cl * cl
            dq = rho_l - rho_h
            ict_vec = dq @ xy_m
            ict_dipole = float(np.linalg.norm(ict_vec))
            ict_charge_sep = float(0.5 * np.abs(dq).sum())
            r_homo = rho_h @ xy_m
            r_lumo = rho_l @ xy_m
            ict_spatial_dist = float(np.linalg.norm(r_lumo - r_homo))
            ipr_h = float(np.sum(rho_h * rho_h))
            ipr_l = float(np.sum(rho_l * rho_l))

            comp_syms = [syms[k] for k in m]
            is_N = np.array([s == "N" for s in comp_syms], dtype=bool)
            is_O = np.array([s == "O" for s in comp_syms], dtype=bool)
            is_het = np.array([s != "C" for s in comp_syms], dtype=bool)

            homo_N = float(rho_h[is_N].sum()) if is_N.any() else 0.0
            lumo_N = float(rho_l[is_N].sum()) if is_N.any() else 0.0
            homo_O = float(rho_h[is_O].sum()) if is_O.any() else 0.0
            lumo_O = float(rho_l[is_O].sum()) if is_O.any() else 0.0
            hetero_dq = float(dq[is_het].sum()) if is_het.any() else 0.0

            local_pos = {int(g_u): loc_u for loc_u, g_u in enumerate(m)}
            occ_vecs = evecs[:, :nocc]
            bos = []
            for u, v in pi_bonds:
                if u in local_pos and v in local_pos:
                    lu, lv = local_pos[u], local_pos[v]
                    bos.append(float(2.0 * np.dot(occ_vecs[lu], occ_vecs[lv])))
            if bos:
                bo_mean = float(np.mean(bos))
                bo_bla = float(np.std(bos))
            else:
                bo_mean, bo_bla = 0.0, 0.0

            best_extra = [
                ict_dipole, ict_charge_sep, ict_spatial_dist,
                ipr_h, ipr_l,
                homo_N, lumo_N, homo_O, lumo_O, hetero_dq,
                bo_mean, bo_bla, flex_rot_frac,
            ]
            if return_atom_maps:
                atom_homo = np.zeros(n_heavy, dtype=np.float64)
                atom_lumo = np.zeros(n_heavy, dtype=np.float64)
                for loc_u, g_u in enumerate(m):
                    orig_atom = idx[g_u]
                    atom_homo[orig_atom] = rho_h[loc_u]
                    atom_lumo[orig_atom] = rho_l[loc_u]
                best_maps = {
                    "canonical_smiles": canon_smi,
                    "atom_homo": atom_homo,
                    "atom_lumo": atom_lumo,
                    "atom_dq": atom_lumo - atom_homo,
                }

    if best is None:
        out[27] = flex_rot_frac
        return (out, None) if return_atom_maps else out

    gaps = sorted(gaps)
    gap_global = float(min(levels_vir) - max(levels_occ)) if levels_occ and levels_vir else np.nan
    out[:15] = [
        best[0], best[1], best[2],
        gaps[1] if len(gaps) > 1 else np.nan,
        best[3], best[4], best[5], best[6],
        best[7], best[8], best[9],
        gap_global, len(idx) / float(n_heavy),
        float(sum((comp == c).sum() >= 4 for c in range(ncomp))),
        float(abs_charge),
    ]
    out[15:] = best_extra
    return (out, best_maps) if return_atom_maps else out


def solvent_physics_features(smiles: str) -> np.ndarray:
    """Compute 12 explicit hydrogen-bonding and polarity/polarizability solvent descriptors."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors

    out = np.zeros(len(SOLV_NAMES_12), dtype=np.float64)
    mol0 = Chem.MolFromSmiles(str(smiles))
    if mol0 is None:
        return out
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol0, canonical=True))
    if mol is None:
        return out

    n_heavy = max(1, mol.GetNumAtoms())
    mw = max(1.0, Descriptors.MolWt(mol))
    hbd = float(rdMolDescriptors.CalcNumHBD(mol))
    hba = float(rdMolDescriptors.CalcNumHBA(mol))

    protic_groups = 0
    arom_atoms = 0
    hal_atoms = 0
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym in ("O", "N") and a.GetTotalNumHs() > 0:
            protic_groups += a.GetTotalNumHs()
        if a.GetIsAromatic():
            arom_atoms += 1
        if sym in ("F", "Cl", "Br", "I"):
            hal_atoms += 1

    tpsa_mw = float(rdMolDescriptors.CalcTPSA(mol)) / mw
    mr_mw = float(Crippen.MolMR(mol)) / mw
    logp = float(Crippen.MolLogP(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))

    mol_h = Chem.AddHs(mol)
    AllChem.ComputeGasteigerCharges(mol_h)
    qs = []
    for a in mol_h.GetAtoms():
        q = a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else 0.0
        if np.isfinite(q):
            qs.append(float(q))
    q_max_pos = max(qs) if qs else 0.0
    q_max_neg = min(qs) if qs else 0.0
    q_span = q_max_pos - q_max_neg

    return np.array([
        hbd, hba, float(protic_groups) / float(n_heavy),
        tpsa_mw, mr_mw, logp,
        q_max_pos, q_max_neg, q_span,
        fsp3, float(arom_atoms) / float(n_heavy), float(hal_atoms) / float(n_heavy),
    ], dtype=np.float64)


def sequential_featurize(fn, items, default_factory, label: str = "items", log_every: int = 500):
    """Deterministic single-process featurizer."""
    n = len(items)
    results = [None] * n
    errors = 0
    t0 = time.time()
    for idx, item in enumerate(items):
        try:
            val = fn(item)
            results[idx] = default_factory() if val is None else val
        except Exception as exc:
            errors += 1
            if errors <= 5:
                print(f"[descriptors] WARN on {label} idx={idx}: {type(exc).__name__}: {exc}", flush=True)
            results[idx] = default_factory()
        done = idx + 1
        if log_every > 0 and (done % log_every == 0 or done == n):
            print(f"[descriptors] {label}: {done}/{n} ({time.time() - t0:.1f}s, errors={errors})", flush=True)
    return results
