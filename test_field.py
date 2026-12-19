import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from field import normalize, run


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(151).integers(0, 256, (17, 512, 512), dtype=np.uint8)

    def test_normalization(self):
        x = self.x
        self.assertEqual(normalize(x).dtype, torch.float32)
        low, center, high = np.percentile(x, [1, 50, 99])
        v = x.astype("f").clip(low, high) - center
        ref = v / (1.4826 * np.median(np.abs(v)))
        np.testing.assert_allclose(normalize(x).numpy()[0, 0], ref, atol=1e-6)

    def test_low_contrast(self):
        x = np.zeros_like(self.x)
        x[0] = 10
        out = normalize(x)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(out.max(), 0)

    def test_invalid(self):
        for x in (self.x[1:], np.zeros_like(self.x), self.x.astype('f')):
            with self.assertRaises(ValueError):
                normalize(x)

    def test_save_both_directions(self):
        def fake(x):
            return x[:, 0, 0].sigmoid()
        with TemporaryDirectory() as d:
            for rev in (False, True):
                out = Path(d) / f"{rev}.npy"
                run(fake, self.x, out, rev)
                y = np.load(out, allow_pickle=False)
                self.assertEqual(y.shape, (512, 512))
                self.assertEqual(y.dtype, np.float32)
                expected = normalize(self.x)[0, 0, -1 if rev else 0].sigmoid().numpy()
                np.testing.assert_array_equal(y, expected)
                with self.assertRaises(FileExistsError):
                    run(fake, self.x, out, rev)

    def test_no_bad_maps(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "output.npy"
            with self.assertRaises(ValueError):
                run(lambda x: torch.full((1, 512, 512), float("nan")), self.x, out)
            self.assertFalse(out.exists())
