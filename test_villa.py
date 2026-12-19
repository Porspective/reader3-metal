"""Optional integration check. Point VILLA_ROOT to a trusted villa checkout."""
import importlib.util
import os
from pathlib import Path
import unittest
import torch
from torch import nn
from villa_stem import spatial_depth


@unittest.skipUnless(os.environ.get("VILLA_ROOT"), "set VILLA_ROOT to test villa")
class VillaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (Path(os.environ["VILLA_ROOT"]) /
                "vesuvius/src/vesuvius/ink_detection/models/hybrid_3d2d.py")
        spec = importlib.util.spec_from_file_location("villa_hybrid", path)
        cls.hybrid = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hybrid)

    def make(self):
        return self.hybrid.Local3DStem2DUNet(nn.Identity(), input_depth=17).eval()

    def check(self, device):
        torch.manual_seed(151)
        model = self.make().to(device)
        orig = model.depth_fusion
        with torch.inference_mode():
            orig.attention_logits.weight.uniform_(-.2, .2)
            x = torch.randn(2, 1, 17, 37, 41).to(device)
            x[0, 0, 0, 0, 0] = 10
            x[1, 0, -1, -1, -1] = -10
            expected = model(x)
            keys = list(model.state_dict())
            with spatial_depth(model):
                self.assertEqual(keys, list(model.state_dict()))
                torch.testing.assert_close(model(x), expected, atol=1e-4, rtol=0)
            self.assertIs(model.depth_fusion, orig)

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps(self):
        self.check("mps")

    def test_guards_and_restoration(self):
        model = self.make()
        original = model.depth_fusion
        with self.assertRaises(RuntimeError):
            with spatial_depth(model):
                model(torch.ones(1, 1, 17, 4, 4))
        self.assertIs(model.depth_fusion, original)
        for m in (self.make().train(), self.make().half(), nn.Identity()):
            with self.assertRaises(ValueError):
                with spatial_depth(m):
                    self.fail("Unexpected model accepted")
        with self.assertRaises(ValueError), torch.inference_mode(), spatial_depth(model):
            model(torch.ones(1, 1, 17, 4, 4, dtype=torch.float16))
        self.assertIs(model.depth_fusion, original)
