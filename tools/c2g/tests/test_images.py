"""Tests for the synthetic test images (tools/c2g/make_test_images.py)."""
import os
import sys
import tempfile
import unittest

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import c2g_ref as ref  # noqa: E402
import make_test_images as mti  # noqa: E402


class TestSyntheticImages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="c2g-synth-")
        cls.files = mti.generate(cls.dir)

    def load_lab(self, name):
        lin = tifffile.imread(self.files[name]["lin"]).astype(np.float64)
        self.assertEqual(lin.dtype, np.float64)
        self.assertGreaterEqual(lin.min(), 0.0)
        self.assertLessEqual(lin.max(), 1.0)
        return lin, ref.linear_srgb_to_lab(lin)

    def test_all_formats_written(self):
        for name, f in self.files.items():
            for kind in ("lin", "srgb16", "srgb8"):
                self.assertTrue(os.path.isfile(f[kind]), f"{name} {kind}")
            self.assertEqual(tifffile.imread(f["lin"]).dtype, np.float32)
            self.assertEqual(tifffile.imread(f["srgb16"]).dtype, np.uint16)

    def test_isoluminant_patches_equal_lstar(self):
        _, lab = self.load_lab("isoluminant")
        L = lab[..., 0]
        self.assertLess(L.max() - L.min(), 0.5)
        # but chroma differs a lot between the patches
        self.assertGreater(np.ptp(lab[..., 1]), 50)

    def test_hue_sweep_constant_lstar(self):
        _, lab = self.load_lab("hue_sweep")
        self.assertLess(np.ptp(lab[..., 0]), 0.5)
        hue = np.degrees(np.arctan2(lab[-1, :, 2], lab[-1, :, 1])) % 360
        self.assertGreater(np.ptp(hue), 300)  # covers the hue circle

    def test_gray_ramp_neutral(self):
        lin, lab = self.load_lab("gray_ramp")
        self.assertEqual(np.abs(lin[..., 0] - lin[..., 1]).max(), 0.0)
        self.assertEqual(np.abs(lin[..., 0] - lin[..., 2]).max(), 0.0)
        self.assertLess(np.abs(lab[..., 1:]).max(), 1e-3)
        row = lab[0, :, 0]
        self.assertTrue(np.all(np.diff(row) >= 0))
        self.assertLess(row[0], 1.0)
        self.assertGreater(row[-1], 99.0)

    def test_ishihara_hue_only(self):
        _, lab = self.load_lab("ishihara")
        fig, gnd = mti.ishihara_masks(lab.shape[:2])
        self.assertGreater(fig.sum(), 1000)
        self.assertGreater(gnd.sum(), 1000)
        # same lightness distribution, different hue
        self.assertLess(abs(lab[fig, 0].mean() - lab[gnd, 0].mean()), 0.5)
        self.assertGreater(abs(lab[fig, 1].mean() - lab[gnd, 1].mean()), 20)

    def test_uniform_is_uniform(self):
        lin, _ = self.load_lab("uniform")
        self.assertEqual(np.ptp(lin.reshape(-1, 3), axis=0).max(), 0.0)
        self.assertGreater(np.ptp(lin[0, 0]), 0.1)  # it is coloured

    def test_smooth_gradient_is_smooth(self):
        lin, _ = self.load_lab("smooth")
        # no jumps larger than one step of a 16-bit encoding along rows/cols
        self.assertLess(np.abs(np.diff(lin, axis=1)).max(), 0.02)
        self.assertLess(np.abs(np.diff(lin, axis=0)).max(), 0.02)


if __name__ == "__main__":
    unittest.main()
