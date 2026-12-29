"""Release checks: real split indices, identity exclusions, and optimizer controls."""
import copy
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbitalsolv.integrity import verify_release
import torch
from torch import nn
from orbitalsolv.model import UnifiedBenchTransformer, get_arch_spec

class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(512, 3072)
    def forward_tune(self, graph, fp, md, sd):
        return self.projection(fp)

class TestRelease(unittest.TestCase):
    def test_actual_splits_and_sealed_dyes(self):
        rep = verify_release()
        self.assertEqual(rep["sealed_overlap"], 0)
        self.assertEqual(rep["learning_curve_archives"], 3)
        self.assertEqual(rep["fixed05_repeat_splits"], 45)

    def test_e0_e4_modes_and_dual_channel_interventions(self):
        from orbitalsolv.electronic_priors import E_MODES, EXPECTED_INPUT_DIMS
        for mode in E_MODES:
            model = UnifiedBenchTransformer(
                TinyEncoder(),
                nn.Sequential(nn.Linear(3072, 256), nn.Dropout(0), nn.GELU(), nn.Linear(256, 1)),
                "KPGT_Fair_Concat", "wavelength", 42, 2.4, torch.zeros(12), torch.zeros(200),
                electronic_mode=mode,
            )
            self.assertEqual(model.concat_mlp[0].in_features, EXPECTED_INPUT_DIMS[mode])
            pred = model.forward_wavelength(
                None, torch.randn(3, 512), torch.randn(3, 200), torch.randn(3, 200),
                torch.randn(3, 31), torch.randn(3, 12), torch.full((3,), 2.4), torch.ones(3), 0.0, 1.0,
                hk_gap_2d=torch.randn(3, 2), pred_ev_2d=torch.randn(3, 2),
            )
            self.assertEqual(pred.shape, (3,))
            self.assertTrue(torch.isfinite(pred).all())
            pred.square().mean().backward()
            self.assertIsNotNone(model.concat_mlp[0].weight.grad)

        full_model = UnifiedBenchTransformer(
            TinyEncoder(),
            nn.Sequential(nn.Linear(3072, 256), nn.Dropout(0), nn.GELU(), nn.Linear(256, 1)),
            "OrbitalSolv_v2_clean", "wavelength", 42, 2.4, torch.zeros(12), torch.zeros(200),
        )
        nn.init.normal_(full_model.trunk_rf.rf_mlp[-1].weight, std=0.05)
        fp, md, sd = torch.randn(2, 512), torch.randn(2, 200), torch.randn(2, 200)
        ox, s12 = torch.randn(2, 31), torch.randn(2, 12)
        eo, hg = torch.full((2,), 2.4), torch.ones(2)
        p_base = full_model.forward_wavelength(None, fp, md, sd, ox, s12, eo, hg, 0.0, 1.0)
        p_fix = full_model.forward_wavelength(None, fp, md, sd, ox, s12, eo, hg, 0.0, 1.0, clamp_dipolar=True, fixed_query=True)
        p_ref = full_model.forward_wavelength(None, fp, md, sd, ox, s12, eo, hg, 0.0, 1.0, clamp_dipolar=True, fixed_query=False)
        self.assertFalse(torch.allclose(p_base, p_fix))
        self.assertFalse(torch.allclose(p_fix, p_ref))

    def test_control_readout_optimizer_groups_and_gradients(self):
        arms = ("KPGT_Fair_Concat", "KPGT_Fair_Concat_PairLoss",
                "KPGT_Fair_Concat_PairLoss_HeadLR18", "Concat_ChannelRF_PairLoss",
                "OrbitalSolv_v2_clean")
        for arch in arms:
            model = UnifiedBenchTransformer(TinyEncoder(),
                nn.Sequential(nn.Linear(3072,256),nn.Dropout(0),nn.GELU(),nn.Linear(256,1)),
                arch, "wavelength", 42, 2.4, torch.zeros(12), torch.zeros(200))
            spec = get_arch_spec(arch, True)
            groups = model.parameter_groups(1e-4, spec["head_lr_mult"], .02)
            group = next(g for g in groups if any(p is model.head_main.weight for p in g["params"]))
            expected = 1.0 if arch in arms[:2] else 1.8
            self.assertEqual(group["lr_scale"], expected)
            pred = model.forward_wavelength(None, torch.randn(2,512),torch.randn(2,200),
                torch.randn(2,200),torch.randn(2,31),torch.randn(2,12),
                torch.full((2,),2.4),torch.ones(2),0.,1.)
            self.assertTrue(torch.isfinite(pred).all())
            pred.square().mean().backward()
            self.assertIsNotNone(model.head_main.weight.grad)

if __name__ == "__main__":
    unittest.main()
