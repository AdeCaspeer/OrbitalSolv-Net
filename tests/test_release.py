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
        self.assertEqual(verify_release()["sealed_overlap"], 0)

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
