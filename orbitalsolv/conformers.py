"""Primary-pi torsion screening, GFN2-xTB conformer parsing, and Boltzmann ensemble descriptors."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from .huckel import CHARGE_SHIFT, PARAM, pi_atoms

PREREG_XTB_SPEC = {
    "max_initial_confs": 8,
    "etkdg_prune_rms_A": 0.35,
    "etkdg_seed": 42,
    "semiempirical_engine": "xtb --gfn 2 --opt normal",
    "conformer_timeout_sec": 75,
    "max_bond_stretch_ratio": 1.35,
    "max_bond_abs_A": 2.45,
    "min_nonbond_heavy_A": 0.95,
    "dedup_heavy_rmsd_A": 0.25,
    "dedup_energy_kcal": 0.15,
    "energy_window_kcal": 6.0,
    "temperature_K": 298.15,
    "kT_kcal_mol": 0.59219,
    "active_axis_elements": ["C-C", "C-N"],
    "dipole_parser_norm_tol_D": 0.005,
}

STATIC_3D_NAMES = [
    "has_active_da_axis",
    "active_twist_minE_deg",
    "cos2_active_twist_minE",
    "prim_plane_rmsd_minE_A",
    "npr1_minE",
    "npr2_minE",
    "asphericity_minE",
    "xtb_gap_minE_eV",
    "xtb_dipole_minE_D",
]  # 9D

ENSEMBLE_3D_EXTRA_NAMES = [
    "active_twist_boltz_mean_deg",
    "active_twist_boltz_std_deg",
    "active_twist_span_deg",
    "cos2_active_twist_boltz_mean",
    "prim_plane_rmsd_boltz_mean_A",
    "n_unique_confs_6kcal",
    "conf_entropy_cal_molK",
    "energy_spread_6kcal",
    "xtb_gap_boltz_std_eV",
    "xtb_dipole_boltz_std_D",
]  # 10D -> Total 19D


def primary_pi_component_atoms(mol_canon: Chem.Mol) -> set[int]:
    """Return atom indices of the primary (minimum-gap) Hückel pi-component on a canonical RDKit Mol."""
    mol = Chem.Mol(mol_canon)
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return set()
    pi = pi_atoms(mol)
    if len(pi) < 2:
        return set()
    idx = sorted(pi)
    pos = {a: k for k, a in enumerate(idx)}
    h = np.zeros(len(idx), dtype=np.float64)
    kc = np.ones(len(idx), dtype=np.float64)
    for a in idx:
        at = mol.GetAtomWithIdx(a)
        sym = at.GetSymbol()
        hh, kk = PARAM.get((sym, pi[a]), (0.0, 1.0))
        h[pos[a]] = hh + CHARGE_SHIFT * at.GetFormalCharge() * (sym != "C")
        kc[pos[a]] = kk
    H_mat = np.diag(-h)
    adj = [[] for _ in idx]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            u, v = pos[i], pos[j]
            H_mat[u, v] = H_mat[v, u] = -np.sqrt(kc[u] * kc[v])
            adj[u].append(v)
            adj[v].append(u)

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

    best_gap = None
    best_atoms: set[int] = set()
    for c in range(ncomp):
        m = np.flatnonzero(comp == c)
        ne = int(sum(pi[idx[k]] for k in m))
        evals = np.linalg.eigvalsh(H_mat[np.ix_(m, m)])
        nocc = ne // 2
        if len(m) < 2 or nocc < 1 or nocc >= len(m):
            continue
        gap = float(evals[nocc] - evals[nocc - 1])
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_atoms = {int(idx[k]) for k in m}
    return best_atoms


def minimum_gap_fragment_smiles(smiles: str) -> str:
    """Canonical fragment SMILES of the eligible conjugated component with smallest Hückel frontier gap."""
    m0 = Chem.MolFromSmiles(str(smiles))
    if m0 is None:
        return ""
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(m0, canonical=True))
    if mol is None:
        return ""
    atoms = sorted(primary_pi_component_atoms(mol))
    return Chem.MolFragmentToSmiles(mol, atomsToUse=atoms) if atoms else ""


def _is_acyl_or_sulfonyl_like_neighbor(nb: Chem.Atom, exclude_idx: int) -> bool:
    sym = nb.GetSymbol()
    if sym in ("C", "S", "P", "N"):
        for b in nb.GetBonds():
            other = b.GetOtherAtom(nb)
            if other.GetIdx() == exclude_idx:
                continue
            if b.GetBondTypeAsDouble() >= 2.0 and other.GetSymbol() in ("O", "S", "N"):
                return True
    return False


def identify_donors_acceptors_and_axes(mol: Chem.Mol, prim_atoms: set[int]) -> dict:
    """Identify amine donors, acceptors in the primary pi-component, active C-C/C-N D-A torsion quads,
    and all rotatable single bonds inside the primary pi-component."""
    if not prim_atoms:
        return {
            "donors": [],
            "excluded_amide_sulfonyl_N": [],
            "acceptors": [],
            "active_da_quads": [],
            "primary_pi_quads": [],
        }

    donors = []
    excluded_n = []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 7:
            continue
        uid = a.GetIdx()
        in_or_attached = (uid in prim_atoms) or any(nb.GetIdx() in prim_atoms for nb in a.GetNeighbors())
        if not in_or_attached or a.GetFormalCharge() != 0:
            continue
        if any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) for b in a.GetBonds()):
            continue
        if a.GetTotalDegree() != 3:
            continue
        if any(_is_acyl_or_sulfonyl_like_neighbor(nb, uid) for nb in a.GetNeighbors()):
            excluded_n.append(uid)
            continue
        if any(nb.GetAtomicNum() in (8, 7) for nb in a.GetNeighbors()):
            continue
        donors.append(uid)

    acc_patterns = [
        Chem.MolFromSmarts("[CX2]#[NX1]"),
        Chem.MolFromSmarts("[CX3]=[OX1,SX1]"),
        Chem.MolFromSmarts("[SX4](=[OX1])=[OX1]"),
        Chem.MolFromSmarts("[NX3+](=[OX1])[O-]"),
        Chem.MolFromSmarts("[n+,o+,s+,c+]"),
        Chem.MolFromSmarts("[BX4-](F)F"),
        Chem.MolFromSmarts("[nX2;H0]"),
        Chem.MolFromSmarts("[NX2;R;H0]=[CX3;R]"),
    ]
    acceptors_set: set[int] = set()
    donor_set = set(donors)
    for pat in acc_patterns:
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            if any((idx in prim_atoms or any(nb.GetIdx() in prim_atoms for nb in mol.GetAtomWithIdx(idx).GetNeighbors())) for idx in match):
                for idx in match:
                    if idx in prim_atoms and idx not in donor_set:
                        acceptors_set.add(int(idx))
                for idx in match:
                    for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                        if nb.GetIdx() in prim_atoms and nb.GetIdx() not in donor_set:
                            acceptors_set.add(int(nb.GetIdx()))
    acceptors = sorted(acceptors_set)

    def bond_to_quad(j: int, k: int) -> tuple[int, int, int, int] | None:
        b = mol.GetBondBetweenAtoms(j, k)
        if b is None or b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            return None
        aj, ak = mol.GetAtomWithIdx(j), mol.GetAtomWithIdx(k)
        if any(nb_b.GetBondType() == Chem.BondType.TRIPLE for nb_b in aj.GetBonds()):
            return None
        if any(nb_b.GetBondType() == Chem.BondType.TRIPLE for nb_b in ak.GetBonds()):
            return None
        nb_j = [x.GetIdx() for x in aj.GetNeighbors() if x.GetIdx() != k and x.GetAtomicNum() > 1]
        nb_k = [x.GetIdx() for x in ak.GetNeighbors() if x.GetIdx() != j and x.GetAtomicNum() > 1]
        if not nb_j or not nb_k:
            return None
        nb_j.sort(key=lambda idx: (idx not in prim_atoms, not mol.GetAtomWithIdx(idx).GetIsAromatic(), idx))
        nb_k.sort(key=lambda idx: (idx not in prim_atoms, not mol.GetAtomWithIdx(idx).GetIsAromatic(), idx))
        if j > k:
            return (nb_k[0], k, j, nb_j[0])
        return (nb_j[0], j, k, nb_k[0])

    allowed_nodes = prim_atoms | donor_set | acceptors_set
    prim_quad_map: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (u in prim_atoms and v in prim_atoms) or (u in donor_set and v in prim_atoms) or (v in donor_set and u in prim_atoms):
            q = bond_to_quad(u, v)
            if q is not None:
                prim_quad_map[(min(u, v), max(u, v))] = q

    adj_sub: dict[int, list[int]] = defaultdict(list)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in allowed_nodes and v in allowed_nodes:
            adj_sub[u].append(v)
            adj_sub[v].append(u)

    active_quad_map: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    if donors and acceptors:
        for d_idx in donors:
            dist = {d_idx: 0}
            parents: dict[int, list[int]] = defaultdict(list)
            dq = deque([d_idx])
            while dq:
                cur = dq.popleft()
                for nxt in adj_sub[cur]:
                    if nxt not in dist:
                        dist[nxt] = dist[cur] + 1
                        parents[nxt].append(cur)
                        dq.append(nxt)
                    elif dist[nxt] == dist[cur] + 1:
                        parents[nxt].append(cur)
            for a_idx in acceptors:
                if a_idx not in dist or a_idx == d_idx:
                    continue
                stack = [a_idx]
                visited = {a_idx}
                while stack:
                    node = stack.pop()
                    for par in parents[node]:
                        bkey = (min(node, par), max(node, par))
                        sym_pair = {mol.GetAtomWithIdx(node).GetSymbol(), mol.GetAtomWithIdx(par).GetSymbol()}
                        q = bond_to_quad(node, par)
                        if q is not None:
                            prim_quad_map[bkey] = q
                            if sym_pair in ({"C"}, {"C", "N"}):
                                active_quad_map[bkey] = q
                        if par not in visited:
                            visited.add(par)
                            stack.append(par)

    return {
        "donors": donors,
        "excluded_amide_sulfonyl_N": excluded_n,
        "acceptors": acceptors,
        "active_da_quads": [active_quad_map[k] for k in sorted(active_quad_map)],
        "primary_pi_quads": [prim_quad_map[k] for k in sorted(prim_quad_map)],
    }


def dihedral_deviation_deg(coords: np.ndarray, quad: tuple[int, int, int, int]) -> float:
    """Planarity deviation angle in [0, 90] degrees."""
    i, j, k, l = quad
    p0, p1, p2, p3 = coords[i], coords[j], coords[k], coords[l]
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-8:
        return float("nan")
    b1u = b1 / n1
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv < 1e-8 or nw < 1e-8:
        return float("nan")
    ang = abs(math.degrees(math.atan2(float(np.dot(np.cross(b1u, v), w)), float(np.dot(v, w)))))
    return float(min(ang, abs(180.0 - ang)))


def best_fit_plane_rmsd(coords: np.ndarray, atom_indices: list[int]) -> float:
    """RMSD (Angstrom) of primary pi-component heavy atoms from their best-fit SVD plane."""
    if len(atom_indices) < 4:
        return 0.0
    pts = coords[np.asarray(atom_indices, dtype=np.int64)]
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
    return float(s_vals[2] / math.sqrt(len(atom_indices)))


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Optimal rigid-body heavy-atom RMSD between two (N, 3) coordinate arrays."""
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    V, _, Wt = np.linalg.svd(Pc.T @ Qc)
    d = 1.0 if (np.linalg.det(V) * np.linalg.det(Wt)) >= 0.0 else -1.0
    diff = Pc @ (V @ np.diag([1.0, 1.0, d]) @ Wt) - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def parse_xtb_stdout(stdout_text: str) -> tuple[float | None, float | None, float | None]:
    """Parse TOTAL ENERGY (Eh), HOMO-LUMO GAP (eV), and total molecular dipole (Debye) from xtb stdout.

    Strictly parses the last `molecular dipole:` block (`x y z tot (Debye)` -> 5-token `full:` line),
    stopping before `molecular quadrupole (traceless):` and checking vector-norm consistency
    (`hypot(dx, dy, dz) * 2.541746 == tot` within 0.005 D).
    """
    e_eh = None
    gap_ev = None
    for line in stdout_text.splitlines():
        if "TOTAL ENERGY" in line:
            m = re.search(r"TOTAL ENERGY\s+([-\d\.]+)\s+Eh", line)
            if m:
                e_eh = float(m.group(1))
        elif "HOMO-LUMO GAP" in line:
            m = re.search(r"HOMO-LUMO GAP\s+([-\d\.]+)\s+eV", line)
            if m:
                gap_ev = float(m.group(1))

    dip_d = None
    matches = list(re.finditer(r"(?im)^[ \t]*molecular dipole:[ \t]*\r?$", stdout_text))
    if matches:
        d_lines = stdout_text[matches[-1].end() :].strip().splitlines()
        if d_lines and re.fullmatch(r"x\s+y\s+z\s+tot\s+\(Debye\)", d_lines[0].strip(), re.I):
            for line in d_lines[1:]:
                fields = line.split()
                if not fields or line.lstrip().lower().startswith("molecular "):
                    break
                if fields[0] != "full:":
                    continue
                if len(fields) != 5:
                    dip_d = None
                    break
                try:
                    xyz_tot = [float(s.replace("D", "E")) for s in fields[1:]]
                except ValueError:
                    dip_d = None
                    break
                if (
                    all(map(math.isfinite, xyz_tot))
                    and xyz_tot[3] >= 0.0
                    and abs(math.hypot(xyz_tot[0], xyz_tot[1], xyz_tot[2]) * 2.541746 - xyz_tot[3]) <= 0.005
                ):
                    dip_d = xyz_tot[3]
                else:
                    dip_d = None
                break
    return e_eh, gap_ev, dip_d


def parse_xtb_dipole_components_au(stdout_text: str) -> list[float] | None:
    """Extract `[dx, dy, dz]` in atomic units from the last `molecular dipole:` `full:` row."""
    matches = list(re.finditer(r"(?im)^[ \t]*molecular dipole:[ \t]*\r?$", stdout_text))
    if not matches:
        return None
    d_lines = stdout_text[matches[-1].end() :].strip().splitlines()
    if not d_lines or not re.fullmatch(r"x\s+y\s+z\s+tot\s+\(Debye\)", d_lines[0].strip(), re.I):
        return None
    for line in d_lines[1:]:
        fields = line.split()
        if not fields or line.lstrip().lower().startswith("molecular "):
            break
        if fields[0] == "full:" and len(fields) == 5:
            try:
                return [float(s.replace("D", "E")) for s in fields[1:4]]
            except ValueError:
                return None
    return None


def read_xyz(xyz_path: Path) -> tuple[list[str], np.ndarray] | None:
    if not xyz_path.exists():
        return None
    lines = xyz_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    if len(lines) < 3:
        return None
    try:
        n = int(lines[0].strip())
    except ValueError:
        return None
    if len(lines) < 2 + n:
        return None
    syms = []
    coords = np.empty((n, 3), dtype=np.float64)
    for idx in range(n):
        parts = lines[2 + idx].split()
        if len(parts) < 4:
            return None
        syms.append(parts[0])
        coords[idx] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return syms, coords


def check_connectivity_preserved(
    mol_h: Chem.Mol,
    init_coords: np.ndarray,
    opt_coords: np.ndarray,
    heavy_indices: list[int],
) -> tuple[bool, str]:
    if not np.isfinite(opt_coords).all():
        return False, "nonfinite_coords"
    bonded_heavy = set()
    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d0 = float(np.linalg.norm(init_coords[u] - init_coords[v]))
        d1 = float(np.linalg.norm(opt_coords[u] - opt_coords[v]))
        is_h = (mol_h.GetAtomWithIdx(u).GetAtomicNum() == 1) or (mol_h.GetAtomWithIdx(v).GetAtomicNum() == 1)
        lim = max(1.55 if is_h else PREREG_XTB_SPEC["max_bond_abs_A"], PREREG_XTB_SPEC["max_bond_stretch_ratio"] * d0)
        if d1 > lim or d1 < 0.65:
            return False, f"bond_broken_{u}_{v}"
        if not is_h:
            bonded_heavy.add((min(u, v), max(u, v)))

    h_pts = opt_coords[np.asarray(heavy_indices, dtype=np.int64)]
    if len(h_pts) > 1:
        diff = h_pts[:, None, :] - h_pts[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        for a_i in range(len(heavy_indices)):
            for b_i in range(a_i + 1, len(heavy_indices)):
                u, v = heavy_indices[a_i], heavy_indices[b_i]
                if (min(u, v), max(u, v)) not in bonded_heavy and dmat[a_i, b_i] < PREREG_XTB_SPEC["min_nonbond_heavy_A"]:
                    return False, f"steric_collapse_{u}_{v}"
    return True, "ok"


def embed_initial_conformers(mol_h: Chem.Mol) -> list[np.ndarray]:
    """Generate up to 8 pruned ETKDGv3 conformers with MMFF94/UFF pre-relaxation."""
    params = AllChem.ETKDGv3()
    params.randomSeed = PREREG_XTB_SPEC["etkdg_seed"]
    params.numThreads = 1
    params.maxIterations = 200
    params.pruneRmsThresh = PREREG_XTB_SPEC["etkdg_prune_rms_A"]
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=PREREG_XTB_SPEC["max_initial_confs"], params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=PREREG_XTB_SPEC["max_initial_confs"], params=params))
    if not cids:
        return []
    has_mmff = AllChem.MMFFHasAllMoleculeParams(mol_h)
    for cid in cids:
        try:
            if has_mmff:
                props = AllChem.MMFFGetMoleculeProperties(mol_h)
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
                if ff is not None:
                    ff.Minimize(maxIts=80)
            elif AllChem.UFFHasAllMoleculeParams(mol_h):
                ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
                if ff is not None:
                    ff.Minimize(maxIts=80)
        except Exception:
            pass
    out = []
    for cid in cids:
        conf = mol_h.GetConformer(cid)
        out.append(
            np.asarray(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_h.GetNumAtoms())],
                dtype=np.float64,
            )
        )
    return out


def optimize_dye_conformers_xtb(
    canonical_smiles: str,
    xtb_bin: str = "xtb",
    raw_save_dir: Path | None = None,
) -> dict:
    """Optimize up to 8 ETKDGv3 conformers with GFN2-xTB and return 9D static + 10D Boltzmann descriptors."""
    mol_no_h = Chem.MolFromSmiles(str(canonical_smiles))
    if mol_no_h is None:
        return {"canonical_smiles": canonical_smiles, "ok": False, "status": "rdkit_parse_failed"}
    mol_no_h = Chem.MolFromSmiles(Chem.MolToSmiles(mol_no_h, canonical=True))
    if mol_no_h is None:
        return {"canonical_smiles": canonical_smiles, "ok": False, "status": "rdkit_recanon_failed"}

    f_chrg = int(Chem.GetFormalCharge(mol_no_h))
    uhf = int(Descriptors.NumRadicalElectrons(mol_no_h))
    if uhf != 0:
        return {"canonical_smiles": canonical_smiles, "ok": False, "status": f"open_shell_uhf_{uhf}"}

    prim_set = primary_pi_component_atoms(mol_no_h)
    axis_info = identify_donors_acceptors_and_axes(mol_no_h, prim_set)
    active_quads = [tuple(q) for q in axis_info["active_da_quads"]]
    prim_atoms = sorted(prim_set)

    n_heavy = mol_no_h.GetNumAtoms()
    mol_h = Chem.AddHs(mol_no_h)
    heavy_indices = list(range(n_heavy))
    syms_all = [a.GetSymbol() for a in mol_h.GetAtoms()]

    init_confs = embed_initial_conformers(mol_h)
    if not init_confs:
        return {"canonical_smiles": canonical_smiles, "ok": False, "status": "etkdg_embed_failed"}

    if raw_save_dir is not None:
        raw_save_dir.mkdir(parents=True, exist_ok=True)

    converged = []
    fail_reasons = Counter()
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"

    for cid, init_coords in enumerate(init_confs):
        with tempfile.TemporaryDirectory(prefix="osn_xtb_") as tmpd:
            tmp_p = Path(tmpd)
            in_xyz = tmp_p / "in.xyz"
            lines = [str(len(syms_all)), f"charge={f_chrg} uhf={uhf}"]
            for s_el, (x, y, z) in zip(syms_all, init_coords):
                lines.append(f"{s_el:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
            in_xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")

            cmd = [str(xtb_bin), "in.xyz", "--gfn", "2", "--opt", "normal", "--chrg", str(f_chrg), "--uhf", str(uhf)]
            try:
                proc = subprocess.run(cmd, cwd=str(tmp_p), env=env, capture_output=True, text=True,
                                      timeout=PREREG_XTB_SPEC["conformer_timeout_sec"])
            except subprocess.TimeoutExpired:
                fail_reasons["xtb_timeout"] += 1
                continue

            opt_xyz_src = tmp_p / "xtbopt.xyz"
            if proc.returncode != 0 or not opt_xyz_src.exists():
                fail_reasons[f"xtb_rc_{proc.returncode}"] += 1
                continue
            parsed_xyz = read_xyz(opt_xyz_src)
            if parsed_xyz is None or parsed_xyz[0] != syms_all:
                fail_reasons["bad_xtbopt_xyz"] += 1
                continue
            opt_coords = parsed_xyz[1]
            e_eh, gap_ev, dip_d = parse_xtb_stdout(proc.stdout)
            dip_xyz_au = parse_xtb_dipole_components_au(proc.stdout)
            if (
                e_eh is None or gap_ev is None or dip_d is None or dip_xyz_au is None
                or dip_d < 0.0 or not (math.isfinite(e_eh) and math.isfinite(gap_ev) and math.isfinite(dip_d))
            ):
                fail_reasons["missing_or_invalid_energy_gap_dipole"] += 1
                continue
            conn_ok, conn_msg = check_connectivity_preserved(mol_h, init_coords, opt_coords, heavy_indices)
            if not conn_ok:
                fail_reasons[conn_msg] += 1
                continue

            if raw_save_dir is not None:
                (raw_save_dir / f"conf_{cid:02d}_opt.xyz").write_text(
                    opt_xyz_src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8"
                )
                (raw_save_dir / f"conf_{cid:02d}_xtb.out").write_text(proc.stdout, encoding="utf-8")

            converged.append({
                "conf_id": int(cid),
                "e_eh": float(e_eh),
                "e_kcal": float(e_eh * 627.5094740631),
                "gap_ev": float(gap_ev),
                "dip_xyz_au": [round(float(x), 4) for x in dip_xyz_au],
                "dip_d": float(dip_d),
                "coords_all": opt_coords,
                "coords_heavy": opt_coords[:n_heavy],
            })

    if not converged:
        top_reason = fail_reasons.most_common(1)[0][0] if fail_reasons else "no_converged_conf"
        return {"canonical_smiles": canonical_smiles, "ok": False, "status": f"all_confs_failed:{top_reason}"}

    converged.sort(key=lambda c: c["e_kcal"])
    e_min = converged[0]["e_kcal"]
    unique_confs = []
    for c in converged:
        rel_e = c["e_kcal"] - e_min
        if rel_e > PREREG_XTB_SPEC["energy_window_kcal"]:
            continue
        is_dup = any(
            abs(c["e_kcal"] - u["e_kcal"]) <= PREREG_XTB_SPEC["dedup_energy_kcal"]
            and kabsch_rmsd(c["coords_heavy"], u["coords_heavy"]) < PREREG_XTB_SPEC["dedup_heavy_rmsd_A"]
            for u in unique_confs
        )
        if not is_dup:
            c["rel_e_kcal"] = float(rel_e)
            unique_confs.append(c)

    rel_es = np.asarray([c["rel_e_kcal"] for c in unique_confs], dtype=np.float64)
    w = np.exp(-rel_es / PREREG_XTB_SPEC["kT_kcal_mol"])
    w = w / np.sum(w)

    has_ax = 1.0 if len(active_quads) > 0 else 0.0
    twists_list, cos2_list, rmsd_list = [], [], []
    gaps = np.asarray([c["gap_ev"] for c in unique_confs], dtype=np.float64)
    dips = np.asarray([c["dip_d"] for c in unique_confs], dtype=np.float64)

    mol_shape = Chem.Mol(mol_h)
    mol_shape.RemoveAllConformers()
    rd_conf = Chem.Conformer(mol_shape.GetNumAtoms())
    for i in range(mol_shape.GetNumAtoms()):
        x, y, z = unique_confs[0]["coords_all"][i]
        rd_conf.SetAtomPosition(i, rdkit.Geometry.Point3D(float(x), float(y), float(z)))
    mol_shape.AddConformer(rd_conf, assignId=True)
    npr1_0 = float(rdMolDescriptors.CalcNPR1(mol_shape, confId=0))
    npr2_0 = float(rdMolDescriptors.CalcNPR2(mol_shape, confId=0))
    asph_0 = float(rdMolDescriptors.CalcAsphericity(mol_shape, confId=0))

    for c in unique_confs:
        ch = c["coords_heavy"]
        if active_quads:
            ts = [t for t in (dihedral_deviation_deg(ch, q) for q in active_quads) if np.isfinite(t)]
            tw = float(np.mean(ts)) if ts else 0.0
        else:
            tw = 0.0
        twists_list.append(tw)
        cos2_list.append(float(math.cos(math.radians(tw)) ** 2))
        rmsd_list.append(best_fit_plane_rmsd(ch, prim_atoms))

    tw_arr = np.asarray(twists_list, dtype=np.float64)
    c2_arr = np.asarray(cos2_list, dtype=np.float64)
    rm_arr = np.asarray(rmsd_list, dtype=np.float64)

    tw_bmean = float(np.sum(w * tw_arr))
    tw_bstd = float(np.sqrt(max(0.0, float(np.sum(w * (tw_arr - tw_bmean) ** 2)))))
    tw_span = float(np.max(tw_arr) - np.min(tw_arr))
    c2_bmean = float(np.sum(w * c2_arr))
    rm_bmean = float(np.sum(w * rm_arr))
    w_pos = w[w > 1e-15]
    s_conf = float(-1.9872042586 * np.sum(w_pos * np.log(w_pos)))
    e_spread = float(np.max(rel_es) - np.min(rel_es))
    gap_bmean = float(np.sum(w * gaps))
    gap_bstd = float(np.sqrt(max(0.0, float(np.sum(w * (gaps - gap_bmean) ** 2)))))
    dip_bmean = float(np.sum(w * dips))
    dip_bstd = float(np.sqrt(max(0.0, float(np.sum(w * (dips - dip_bmean) ** 2)))))

    static_9d = [has_ax, float(tw_arr[0]), float(c2_arr[0]), float(rm_arr[0]),
                 npr1_0, npr2_0, asph_0, float(gaps[0]), float(dips[0])]
    ens_extra_10d = [tw_bmean, tw_bstd, tw_span, c2_bmean, rm_bmean,
                     float(len(unique_confs)), s_conf, e_spread, gap_bstd, dip_bstd]
    return {
        "canonical_smiles": canonical_smiles,
        "ok": True,
        "status": "ok",
        "n_embedded": len(init_confs),
        "n_converged": len(converged),
        "n_unique_6kcal": len(unique_confs),
        "static_9d": static_9d,
        "ens_extra_10d": ens_extra_10d,
    }


def union_cluster_did_bootstrap(
    keys_a: list[str],
    delta_a: np.ndarray,
    keys_b: list[str],
    delta_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20261229,
) -> dict:
    """Shared-weight union-cluster bootstrap 95% CI for Difference-in-Differences `mean(delta_a) - mean(delta_b)`."""
    all_keys = list(keys_a) + list(keys_b)
    u, inv = np.unique(all_keys, return_inverse=True)
    n_u = len(u)
    inv_a, inv_b = inv[: len(keys_a)], inv[len(keys_a) :]
    na = np.bincount(inv_a, minlength=n_u)
    nb = np.bincount(inv_b, minlength=n_u)
    sa = np.bincount(inv_a, weights=delta_a, minlength=n_u)
    sb = np.bincount(inv_b, weights=delta_b, minlength=n_u)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    filled = 0
    while filled < n_boot:
        b = min(250, n_boot - filled)
        ind = rng.integers(0, n_u, size=(b, n_u))
        den_a, den_b = na[ind].sum(axis=1), nb[ind].sum(axis=1)
        valid = (den_a > 0) & (den_b > 0)
        if not np.all(valid):
            ind, den_a, den_b = ind[valid], den_a[valid], den_b[valid]
        take = min(len(ind), n_boot - filled)
        if take > 0:
            diffs[filled : filled + take] = (sa[ind[:take]].sum(axis=1) / den_a[:take]) - (sb[ind[:take]].sum(axis=1) / den_b[:take])
            filled += take

    return {
        "did_estimate": round(float(np.mean(delta_a) - np.mean(delta_b)), 5),
        "ci95": [round(float(x), 5) for x in np.percentile(diffs, [2.5, 97.5])],
        "n_clusters_union": int(n_u),
        "n_shared_clusters": int(np.sum((na > 0) & (nb > 0))),
    }
