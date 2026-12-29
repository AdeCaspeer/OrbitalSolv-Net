"""CPU checks for OrbitalSolv-Net descriptors, anchor initialization, and losses."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem

try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import orbitalsolv as osn  # noqa: E402


class TestOrbitalSolvNet(unittest.TestCase):

    def test_huckel_and_orbital_permutation_invariance(self):
        smiles_samples = [
            "c1ccc2cc3ccccc3cc2c1",  # anthracene (centrosymmetric, zero ICT)
            "CN(C)c1ccc(cc1)C=CC=O",  # push-pull donor-acceptor aldehyde
            "CC[N+]1=C(C=CC=C2N(CC)c3ccccc3C2(C)C)C(C)(C)c2ccccc12",  # cyanine
            "CC1=CC(C)=[N+]2C1=Cc1ccc(C)n1[B-]2(F)F",  # BODIPY
        ]
        for smi in smiles_samples:
            f28, maps = osn.dye_orbital_features(smi, return_atom_maps=True)
            f15 = osn.huckel_features_15(smi)
            np.testing.assert_allclose(f28[:15], f15, rtol=1e-12, atol=1e-12, equal_nan=True)
            self.assertIsNotNone(maps)
            self.assertAlmostEqual(float(maps["atom_homo"].sum()), 1.0, places=6)
            self.assertAlmostEqual(float(maps["atom_lumo"].sum()), 1.0, places=6)

            mol = Chem.MolFromSmiles(smi)
            for _ in range(10):
                rand_smi = Chem.MolToSmiles(mol, doRandom=True)
                f28_rand = osn.dye_orbital_features(rand_smi)
                np.testing.assert_allclose(f28_rand, f28, rtol=1e-12, atol=1e-12, equal_nan=True)

        # Physical symmetry & solvent HBD checks
        self.assertLess(osn.dye_orbital_features("c1ccc2cc3ccccc3cc2c1")[16], 1e-10)
        self.assertGreater(osn.dye_orbital_features("CN(C)c1ccc(cc1)C=CC=O")[16], 0.10)
        self.assertGreaterEqual(osn.solvent_physics_features("CO")[0], 1.0)
        self.assertEqual(osn.solvent_physics_features("CS(=O)C")[0], 0.0)
        self.assertEqual(osn.core_smiles("CCOC(=O)c1ccccc1"), osn.core_smiles("OC(=O)c1ccccc1C"))

    def test_step0_anchor_exact_match(self):
        rng = np.random.default_rng(42)
        orb28 = rng.normal(size=(64, 28)).astype(np.float32)
        orb28[:, 0] = np.abs(orb28[:, 0]) + 0.5
        orb28[0, 0] = np.nan  # non-conjugated edge case
        y_nm = rng.uniform(420.0, 680.0, size=64).astype(np.float32)
        tr_idx = np.arange(48, dtype=np.int64)

        osc = osn.fit_feature_scaler(orb28, tr_idx)
        orb_x = osn.transform_orbital_features(orb28, osc)
        anc_meta = osn.fit_safe_orbital_anchor(orb28, y_nm, tr_idx)
        e_lin, has_gap = osn.apply_safe_orbital_anchor(orb28, anc_meta)

        step0_np = osn.compute_step0_clean_anchor_numpy(orb_x, e_lin, has_gap, anc_meta["mean_e"])
        self.assertEqual(step0_np.shape, (64,))
        self.assertTrue(np.isfinite(step0_np).all())
        if HAS_TORCH:
            mod = osn.CleanOrbitalAnchor(orb_dim=31, mean_e=anc_meta["mean_e"]).eval()
            with torch.no_grad():
                step0_th = mod(
                    torch.from_numpy(orb_x),
                    torch.from_numpy(e_lin),
                    torch.from_numpy(has_gap),
                ).numpy()
            np.testing.assert_allclose(step0_th, step0_np, rtol=1e-5, atol=1e-5)


    def test_paired_shift_loss_and_schedule(self):
        P = np.arange(12, dtype=np.int64)
        mol_ids = np.array([0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 5], dtype=np.int64)
        solv_ids = np.array([0, 1, 2, 0, 1, 0, 2, 3, 0, 0, 1, 2], dtype=np.int64)
        valid = np.ones(12, dtype=bool)
        main_b, aux_b = osn.build_unbiased_pair_schedule(P, mol_ids, solv_ids, valid, steps=5, batch_size=8, n_aux_pairs=2, seed=42)
        self.assertEqual(main_b.shape, (5, 8))
        self.assertEqual(aux_b.shape, (5, 4))
        if not HAS_TORCH:
            return

        pred_e = torch.tensor([2.4, 2.3, 2.1, 2.5], requires_grad=True)
        true_nm = torch.tensor([510.0, 540.0, 585.0, 495.0])
        l_wl, pred_nm = osn.composite_wavelength_loss(pred_e, true_nm)
        l_sh = osn.composite_shift_loss(
            pred_nm,
            true_nm,
            torch.tensor([10, 10, 10, 11]),
            torch.tensor([0, 1, 2, 0]),
        )
        total = l_wl + 0.2 * l_sh
        total.backward()
        self.assertTrue(torch.isfinite(total).item())
        self.assertIsNotNone(pred_e.grad)

    def test_xtb_dipole_parser_and_da_rotor_screening(self):
        sample_out = """
         TOTAL ENERGY              -42.12500000 Eh
         HOMO-LUMO GAP               2.85000000 eV
         molecular dipole:
                       x           y           z       tot (Debye)
         q only:    0.500       0.000       0.000       1.271
           full:    1.000       0.000       0.000       2.5417
         molecular quadrupole (traceless):
                      xx          xy          yy          xz          yz          zz
           full:   -9.800       0.120       4.500       0.000       0.000       5.300
        """
        e_eh, gap_ev, dip_d = osn.parse_xtb_stdout(sample_out)
        self.assertAlmostEqual(e_eh, -42.125, places=6)
        self.assertAlmostEqual(gap_ev, 2.85, places=6)
        self.assertAlmostEqual(dip_d, 2.5417, places=4)

        bad_out = sample_out.replace("2.5417", "9.9999")
        self.assertIsNone(osn.parse_xtb_stdout(bad_out)[2])

        da_mol = Chem.MolFromSmiles("CN(C)c1ccc(C#N)cc1")
        da_info = osn.identify_donors_acceptors_and_axes(da_mol, osn.primary_pi_component_atoms(da_mol))
        self.assertGreaterEqual(len(da_info["active_da_quads"]), 1)

        amide_mol = Chem.MolFromSmiles("CC(=O)Nc1ccc(C#N)cc1")
        am_info = osn.identify_donors_acceptors_and_axes(amide_mol, osn.primary_pi_component_atoms(amide_mol))
        self.assertEqual(len(am_info["active_da_quads"]), 0)
        self.assertGreaterEqual(len(am_info["excluded_amide_sulfonyl_N"]), 1)


if __name__ == "__main__":
    unittest.main()
