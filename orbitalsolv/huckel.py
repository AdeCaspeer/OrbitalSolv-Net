"""2D Hückel pi-electron solver, active conjugated pi-core extraction, and SMARTS subgroup rules.

No 3D geometry optimization or external quantum-chemistry software is required.
Input SMILES strings are canonicalized prior to Kekulization and 2D coordinate generation,
making all descriptors invariant under atom renumbering.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# Heteroatom Hückel parameters (h_X, k_CX) following Van-Catledge (J. Org. Chem. 1980):
#   alpha_X = alpha_C + h_X * beta,   beta_CX = k_CX * beta   (energies in units of |beta|).
PARAM = {
    ("C", 0): (0.00, 1.00), ("C", 1): (0.00, 1.00), ("C", 2): (0.00, 1.00),
    ("B", 0): (-0.45, 0.73),
    ("N", 1): (0.51, 1.02), ("N", 2): (1.37, 0.89),
    ("O", 1): (0.97, 1.06), ("O", 2): (2.09, 0.66),
    ("F", 2): (2.71, 0.52), ("Cl", 2): (1.48, 0.62), ("Br", 2): (1.30, 0.50), ("I", 2): (1.10, 0.40),
    ("Si", 1): (0.00, 0.75), ("P", 1): (0.19, 0.77), ("P", 2): (0.75, 0.76),
    ("S", 1): (0.46, 0.81), ("S", 2): (1.11, 0.69), ("Se", 1): (0.40, 0.75), ("Se", 2): (1.00, 0.62),
}
LONE_PAIR = {"N", "O", "S", "Se", "F", "Cl", "Br", "I", "P"}
CHARGE_SHIFT = 1.0

NAMES_15 = [
    "hk_gap", "hk_homo", "hk_lumo", "hk_gap2", "hk_gap_h1l", "hk_gap_hl1", "hk_overlap", "hk_tdm2",
    "hk_n_atoms", "hk_n_elec", "hk_n_hetero", "hk_gap_global", "hk_frac_pi", "hk_n_comp4", "hk_abs_charge",
]

TOPO_NAMES_18 = [
    "tp_n_pi", "tp_largest_comp", "tp_diameter", "tp_n_comp", "tp_N", "tp_O", "tp_S", "tp_halogen",
    "tp_abs_charge", "tp_net_charge", "tp_rings", "tp_aromatic_rings", "tp_fused_bonds",
    "tp_largest_ring_system", "tp_donors", "tp_acceptors", "tp_rot_bonds_in_pi", "tp_heavy",
]

_DONOR = [Chem.MolFromSmarts(s) for s in ("[NX3;!$(N-C=[O,S,N]);!$(N-S(=O)=O)]", "[OX2;H0,H1;!$(O-C=O)]", "[SX2;H0,H1]")]
_ACCEPT = [Chem.MolFromSmarts(s) for s in ("[N+](=O)[O-]", "[CX2]#[NX1]", "[CX3]=[OX1]", "[SX4](=O)(=O)", "[n+,N+;!$([N+](=O)[O-])]")]
_ESIPT = [Chem.MolFromSmarts(s) for s in ("[OX2H]c:c[CX3]=[O,N]", "[OX2H]c:c-c:[nX2]", "[NX3H]c:c[CX3]=[O,N]", "[OX2H]c:c-[CX3]=[NX2]")]


def pi_atoms(mol: Chem.Mol) -> dict[int, int]:
    """Identify pi-conjugated atom indices and contributed pi-electron counts (0, 1, or 2)."""
    multiple: dict[int, int] = {}
    for b in mol.GetBonds():
        if b.GetBondTypeAsDouble() >= 2:
            a, c = b.GetBeginAtom(), b.GetEndAtom()
            if any(x.GetSymbol() in ("S", "P") and x.GetTotalValence() > (2 if x.GetSymbol() == "S" else 3) for x in (a, c)):
                continue
            multiple[a.GetIdx()] = 1
            multiple[c.GetIdx()] = 1
    pi = dict(multiple)
    for a in mol.GetAtoms():
        i, s, q = a.GetIdx(), a.GetSymbol(), a.GetFormalCharge()
        if i in pi or not any(n.GetIdx() in multiple for n in a.GetNeighbors()):
            continue
        if s in LONE_PAIR and not (s in ("N", "P") and q > 0) and a.GetTotalValence() <= {"N": 3, "P": 3}.get(s, 2):
            pi[i] = 2
        elif s == "C" and q == -1:
            pi[i] = 2
        elif (s == "C" and q == 1) or (s == "B" and a.GetTotalDegree() == 3):
            pi[i] = 0
    return pi


def huckel_features_15(smiles: str, param: dict | None = None, charge: float = CHARGE_SHIFT, canonical: bool = True) -> np.ndarray:
    """Compute the 15 base Hückel descriptors of the lowest-gap conjugated pi-component."""
    param = PARAM if param is None else param
    mol = Chem.MolFromSmiles(str(smiles))
    out = np.full(len(NAMES_15), np.nan, dtype=float)
    if mol is None:
        return out
    if canonical:
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True))
        if mol is None:
            return out
    n_heavy = max(1, mol.GetNumAtoms())
    abs_charge = sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms())
    Chem.Kekulize(mol, clearAromaticFlags=True)
    pi = pi_atoms(mol)
    if len(pi) < 2:
        return out

    idx = sorted(pi)
    pos = {a: k for k, a in enumerate(idx)}
    h = np.zeros(len(idx), dtype=float)
    kc = np.ones(len(idx), dtype=float)
    for a in idx:
        at = mol.GetAtomWithIdx(a)
        hh, kk = param.get((at.GetSymbol(), pi[a]), (0.0, 1.0))
        h[pos[a]] = hh + charge * at.GetFormalCharge() * (at.GetSymbol() != "C")
        kc[pos[a]] = kk
    H_mat = np.diag(-h)
    adj = [[] for _ in idx]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            H_mat[pos[i], pos[j]] = H_mat[pos[j], pos[i]] = -np.sqrt(kc[pos[i]] * kc[pos[j]])
            adj[pos[i]].append(pos[j])
            adj[pos[j]].append(pos[i])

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
    xy = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y] for a in idx], dtype=float)
    best = None
    gaps = []
    levels_occ: list[float] = []
    levels_vir: list[float] = []
    for c in range(ncomp):
        m = np.flatnonzero(comp == c)
        ne = int(sum(pi[idx[k]] for k in m))
        e, v = np.linalg.eigh(H_mat[np.ix_(m, m)])
        nocc = ne // 2
        levels_occ += list(e[:nocc])
        levels_vir += list(e[nocc:])
        if len(m) < 2 or nocc < 1 or nocc >= len(m):
            continue
        gap = float(e[nocc] - e[nocc - 1])
        gaps.append(gap)
        if best is None or gap < best[0]:
            ch, cl = v[:, nocc - 1], v[:, nocc]
            tdm = (ch * cl) @ xy[m]
            best = (
                gap,
                float(e[nocc - 1]),
                float(e[nocc]),
                float(e[nocc] - e[nocc - 2]) if nocc >= 2 else np.nan,
                float(e[nocc + 1] - e[nocc - 1]) if nocc + 1 < len(m) else np.nan,
                float(np.abs(ch) @ np.abs(cl)),
                float(tdm @ tdm),
                len(m),
                ne,
                sum(mol.GetAtomWithIdx(idx[k]).GetSymbol() != "C" for k in m),
            )
    if best is None:
        return out
    gaps = sorted(gaps)
    gap_global = float(min(levels_vir) - max(levels_occ)) if levels_occ and levels_vir else np.nan
    return np.array([
        best[0], best[1], best[2],
        gaps[1] if len(gaps) > 1 else np.nan,
        best[3], best[4], best[5], best[6],
        best[7], best[8], best[9],
        gap_global, len(idx) / float(n_heavy),
        sum((comp == c).sum() >= 4 for c in range(ncomp)),
        abs_charge,
    ], dtype=float)


def _canon_mol(smiles: str) -> Chem.Mol:
    m0 = Chem.MolFromSmiles(str(smiles))
    if m0 is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolFromSmiles(Chem.MolToSmiles(m0, canonical=True))


def pi_components(mol: Chem.Mol) -> tuple[list[list[int]], dict[int, int]]:
    """Connected components of the pi-conjugated subgraph, largest first."""
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    pi = pi_atoms(kek)
    seen: set[int] = set()
    out: list[list[int]] = []
    for s in sorted(pi):
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in pi and v not in seen:
                    seen.add(v)
                    stack.append(v)
        out.append(sorted(comp))
    return sorted(out, key=lambda c: (-len(c), c[0])), pi


def core_smiles(smiles: str) -> str:
    """Canonical SMILES of the largest conjugated pi-component (grouping key for B2 pi-core split)."""
    mol = _canon_mol(smiles)
    comps, _ = pi_components(mol)
    return Chem.MolFragmentToSmiles(mol, atomsToUse=comps[0]) if comps else ""


def _diameter(mol: Chem.Mol, atoms: list[int]) -> int:
    inside, best = set(atoms), 0
    for s in atoms:
        dist, frontier = {s: 0}, [s]
        while frontier:
            nxt = []
            for u in frontier:
                for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                    v = nb.GetIdx()
                    if v in inside and v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        best = max(best, max(dist.values()))
    return best


def _matches(mol: Chem.Mol, patterns: list) -> set[int]:
    return {a for p in patterns for m in mol.GetSubstructMatches(p) for a in m}


def conjugation_topology_counts(smiles: str) -> np.ndarray:
    """18D conjugation-topology and atom/ring counting control descriptors (no orbital eigendecomposition)."""
    mol = _canon_mol(smiles)
    comps, pi = pi_components(mol)
    big = comps[0] if comps else []
    sym = [mol.GetAtomWithIdx(i).GetSymbol() for i in pi]
    ring = mol.GetRingInfo()
    bond_rings = [ring.NumBondRings(b.GetIdx()) for b in mol.GetBonds()]
    systems = []
    for r in map(set, ring.BondRings()):
        hit = [s for s in systems if s[0] & r]
        for s in hit:
            systems.remove(s)
        systems.append((r.union(*[s[0] for s in hit]), 1 + sum(s[1] for s in hit)))
    inside = set(big)
    rot = sum(
        1 for b in mol.GetBonds()
        if b.GetBeginAtomIdx() in inside and b.GetEndAtomIdx() in inside
        and b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()
    )
    return np.array([
        len(pi), len(big), _diameter(mol, big) if big else 0, len(comps),
        sym.count("N"), sym.count("O"), sym.count("S"),
        sum(s in ("F", "Cl", "Br", "I") for s in sym),
        sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms()),
        Chem.GetFormalCharge(mol),
        ring.NumRings(),
        sum(all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r) for r in ring.AtomRings()),
        sum(n >= 2 for n in bond_rings),
        max((s[1] for s in systems), default=0),
        len(_matches(mol, _DONOR) & set(pi)),
        len(_matches(mol, _ACCEPT) & set(pi)),
        rot,
        mol.GetNumAtoms(),
    ], dtype=float)


def structural_flags(smiles: str) -> dict:
    """Deterministic structure-only subgroup indicators."""
    mol = _canon_mol(smiles)
    comps, pi = pi_components(mol)
    don, acc = _matches(mol, _DONOR), _matches(mol, _ACCEPT)
    sym = {i: mol.GetAtomWithIdx(i).GetSymbol() for i in pi}
    return {
        "core": Chem.MolFragmentToSmiles(mol, atomsToUse=comps[0]) if comps else "",
        "strong_donor_acceptor": any(set(c) & don and set(c) & acc for c in comps),
        "intramolecular_hbond_pair": any(mol.HasSubstructMatch(p) for p in _ESIPT),
        "starred_or_unlisted_element": any(s in ("Br", "I", "Se") for s in sym.values()) or any((sym[i], n) not in PARAM for i, n in pi.items()),
        "charged_hetero_pi_atom": any(mol.GetAtomWithIdx(i).GetFormalCharge() and sym[i] != "C" for i in pi),
        "several_chromophores": sum(len(c) >= 6 for c in comps) >= 2,
    }
