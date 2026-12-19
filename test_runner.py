"""Portable checks, including failures before any villa checkpoint is loaded."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import run_villa
from quickcheck import compare


class RunnerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "stack.zarr"
        self.source.mkdir()
        self.out = self.source.parent / "ink.tif"
        self.weight = self.source.parent / "untrusted"
        self.weight.write_bytes(b"not a checkpoint")

    def test_bad_checkpoint(self):
        with patch.object(torch, "load") as unsafe:
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                run_villa.run(self.source, self.weight, self.out)
            unsafe.assert_not_called()

    def test_batch_preflight(self):
        other = self.source.parent / "second.zarr"
        other.mkdir()
        for dest, err in [(self.out, "different"),
                          (self.out.with_name("INK.TIF"), "different"),
                          (self.out / "other.tif", "different"),
                          (self.out.with_name("ink_reverse.tif"), "different"),
                          (self.source / "bad.tif", "outside")]:
            with self.assertRaisesRegex(ValueError, err):
                run_villa.run(self.source, self.weight, self.out, also=[(other, dest)])
        with self.assertRaisesRegex(ValueError, "outside"):
            run_villa.run(self.source, self.weight, other / "ink.tif", also=[(other, self.out)])
        self.assertFalse(self.out.exists())

    def test_guard_both_outputs(self):
        for target in [self.out, self.out.with_name("ink_reverse.tif")]:
            target.write_bytes(b"precious")
            with self.assertRaises(FileExistsError):
                run_villa.run(self.source, self.weight, self.out)
            self.assertEqual(target.read_bytes(), b"precious")
            target.unlink()

    def test_output_inside_zarr(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            run_villa.run(self.source, self.weight, self.source / "bad.tif")

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            run_villa.run(self.source, self.weight, self.out, direction="typo")
        with self.assertRaises(ValueError):
            run_villa.run(self.source, self.weight, self.weight)

    def test_quickcheck_cpu(self):
        check = compare("cpu", 19)
        self.assertLessEqual(check["max_abs"], 1e-4)
        self.assertEqual(len(check["seconds"]["adapter"]), 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_quickcheck_cuda(self):
        with torch.backends.cudnn.flags(allow_tf32=False, deterministic=True):
            self.assertLessEqual(compare("cuda", 64)["max_abs"], 1e-4)


class ComparisonTests(unittest.TestCase):
    def test_comparison_limits(self):
        import numpy as np
        from compare_pipeline import differences
        a = np.full((10, 100), 127, dtype=np.uint8)
        b = a.copy()
        b[0, 0] = 128
        self.assertTrue(differences(a, b)["within_limits"])
        b[0, 1] = 128
        self.assertFalse(differences(a, b)["within_limits"])
        b[:] = 125
        self.assertFalse(differences(a, b)["within_limits"])
        with self.assertRaises(ValueError):
            differences(a, b.T)
        with self.assertRaises(ValueError):
            differences(a, b.astype(float))
