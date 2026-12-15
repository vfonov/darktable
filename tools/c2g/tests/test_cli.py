"""Tests for tools/c2g/c2g_cli (TIFF I/O and the luminance baseline)."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, TOOLS)

import c2g_ref as ref  # noqa: E402
import make_test_images as mti  # noqa: E402

CLI = os.path.join(TOOLS, "build", "c2g_cli")


def run_cli(*args, check=True):
    p = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise AssertionError(f"c2g_cli {' '.join(map(str, args))} failed:\n{p.stderr}")
    return p


def read(path):
    return tifffile.imread(path).astype(np.float64)


class CliTestCase(unittest.TestCase):
    """Base class: synthetic images in a temp dir, helper to run a method."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="c2g-cli-")
        cls.files = mti.generate(cls.dir)

    def out(self, name):
        return os.path.join(self.dir, name)

    def run_method(self, image, method, *extra, kind="lin"):
        outp = self.out(f"{image}_{method}_{abs(hash(extra))}.tif")
        p = run_cli("--method", method, *extra, self.files[image][kind], outp)
        return read(outp), p


class TestCliIO(CliTestCase):
    def test_copy_float_roundtrip(self):
        lin = read(self.files["smooth"]["lin"])
        out, _ = self.run_method("smooth", "none")
        self.assertEqual(out.shape, lin.shape)
        self.assertEqual(np.abs(out - lin).max(), 0.0)

    def test_copy_16bit_decodes_srgb(self):
        lin = read(self.files["smooth"]["lin"])
        out, _ = self.run_method("smooth", "none", kind="srgb16")
        self.assertLess(np.abs(out - lin).max(), 2e-4)

    def test_out16_writes_srgb_uint16(self):
        outp = self.out("smooth_out16.tif")
        run_cli("--method", "none", "--out16", self.files["smooth"]["lin"], outp)
        raw = tifffile.imread(outp)
        self.assertEqual(raw.dtype, np.uint16)
        lin = read(self.files["smooth"]["lin"])
        self.assertLess(np.abs(ref.srgb_eotf(raw / 65535.0) - lin).max(), 2e-4)

    def test_unknown_method_fails(self):
        p = run_cli("--method", "nope", self.files["smooth"]["lin"], self.out("x.tif"), check=False)
        self.assertNotEqual(p.returncode, 0)


class TestCliLuminance(CliTestCase):
    def test_luminance_is_Y(self):
        lin = read(self.files["hue_sweep"]["lin"])
        out, _ = self.run_method("hue_sweep", "luminance")
        Y = lin @ ref.SRGB_TO_XYZ[1]
        for c in range(3):
            self.assertLess(np.abs(out[..., c] - Y).max(), 1e-6)

    def test_luminance_isoluminant_flat(self):
        out, _ = self.run_method("isoluminant", "luminance")
        L = ref.lstar_from_y(out[..., 0])
        self.assertLess(np.ptp(L), 0.5)

    def test_time_reported(self):
        _, p = self.run_method("uniform", "luminance", "--time")
        self.assertIn("time_ms=", p.stdout)


if __name__ == "__main__":
    unittest.main()


class TestCliRgbSpace(CliTestCase):
    def test_rec2020_luminance_uses_d50_row(self):
        lin = read(self.files["hue_sweep"]["lin"])
        out, _ = self.run_method("hue_sweep", "luminance", "--rgb-space", "rec2020")
        row = np.array([0.2790177, 0.6753402, 0.0456377])
        self.assertLess(np.abs(out[..., 0] - lin @ row).max(), 1e-5)

    def test_unknown_space_fails(self):
        p = run_cli("--method", "luminance", "--rgb-space", "nope", self.files["smooth"]["lin"],
                    self.out("x.tif"), check=False)
        self.assertNotEqual(p.returncode, 0)
