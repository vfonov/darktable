"""darktable integration: the c2g module on synthetic float TIFFs (CPU)."""
import os
import re
import tempfile
import unittest

import numpy as np

import dtcli
import c2g_ref as ref
import make_test_images as mti
import xmp

SRC = os.path.join(dtcli.TOOLS, "..", "..", "src")


class ModuleTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dtcli.reset_configdir()
        cls.dir = tempfile.mkdtemp(prefix="c2g-itest-")
        cls.files = mti.generate(cls.dir)

    def path(self, name):
        return os.path.join(self.dir, name)

    def run_xmp(self, image, tag, enabled=True, **params):
        x = xmp.c2g_xmp(self.path(f"{image}_{tag}.xmp"), enabled=enabled, auto_presets_applied=True, **params)
        out, log = dtcli.export(self.files[image]["lin"], x, self.path(f"{image}_{tag}.tif"))
        return out[..., :3], log

    def lin(self, image):
        import tifffile
        return tifffile.imread(self.files[image]["lin"])[..., :3].astype(np.float64)


class TestModuleBasics(ModuleTestCase):
    def test_disabled_is_identity(self):
        out, _ = self.run_xmp("smooth", "off", enabled=False)
        self.assertLess(np.abs(out - self.lin("smooth")).max(), 1e-5)

    def test_strength_zero_is_luminance(self):
        for method in ("rtcpd", "stress", "gradient", "stread"):
            with self.subTest(method=method):
                out, _ = self.run_xmp("hue_sweep", f"s0_{method}", method=method, strength=0.0)
                # Y of the working profile: XYZ in darktable's D50 PCS
                Y = self.lin("hue_sweep") @ (dtcli.BRADFORD_D65_D50[1] @ ref.SRGB_TO_XYZ)
                self.assertLess(np.abs(out[..., 1] - Y).max(), 5e-5)
                self.assertLess(np.abs(out[..., 0] - out[..., 2]).max(), 1e-5)

    def test_global_apply_in_working_space(self):
        w = (0.2, 0.5, 0.3)
        for enc in (0, 1):
            with self.subTest(encoding=enc):
                out, _ = self.run_xmp("smooth", f"glob{enc}", method="rtcpd", weights=w, encoding=enc)
                rgb = self.lin("smooth") @ dtcli.REC709_TO_REC2020.T
                if enc:
                    expect = ref.srgb_eotf(ref.srgb_oetf(rgb) @ np.array(w))
                else:
                    expect = rgb @ np.array(w)
                self.assertLess(np.abs(out[..., 0] - expect).max(), 5e-5)
                self.assertLess(np.abs(out[..., 0] - out[..., 1]).max(), 1e-5)

    def test_all_methods_gray_and_deterministic(self):
        for method in ("stress", "rtcpd", "gcs", "gradient", "stread"):
            with self.subTest(method=method):
                a, _ = self.run_xmp("ishihara", f"det_a_{method}", method=method)
                b, _ = self.run_xmp("ishihara", f"det_b_{method}", method=method)
                self.assertTrue(np.array_equal(a, b))
                self.assertLess(np.abs(a[..., 0] - a[..., 1]).max(), 1e-5)
                self.assertLess(np.abs(a[..., 0] - a[..., 2]).max(), 1e-5)


class TestLegacyParams(ModuleTestCase):
    def test_version_1_sidecar_loads(self):
        """A modversion 1 sidecar (before STRESS-AD) gives the same result as
        the same settings written as version 2."""
        kw = dict(method="gradient", grad_radius=60.0, grad_strength=0.7, strength=0.8)
        a, _ = self.run_xmp("ishihara", "v1", modversion=1, **kw)
        b, _ = self.run_xmp("ishihara", "v2", **kw)
        # the v1 entry was applied (gray), not dropped
        self.assertLess(np.abs(a[..., 0] - a[..., 1]).max(), 1e-5)
        self.assertGreater(np.abs(a - self.lin("ishihara")).max(), 0.05)
        self.assertTrue(np.array_equal(a, b))
        c, _ = self.run_xmp("ishihara", "v1_stress", modversion=1, method="stress", radius=40.0)
        d, _ = self.run_xmp("ishihara", "v2_stress", method="stress", radius=40.0)
        self.assertTrue(np.array_equal(c, d))


class TestStread(ModuleTestCase):
    def test_matches_cli(self):
        """The module's STRESS-AD equals c2g_cli on the working-space input."""
        import subprocess
        import tifffile
        rgb = self.lin("ishihara") @ dtcli.REC709_TO_REC2020.T
        src = self.path("ishihara_rec2020.tif")
        tifffile.imwrite(src, rgb.astype(np.float32), photometric="rgb")
        for es in (0, 1):
            with self.subTest(enhance_shadows=es):
                out, _ = self.run_xmp("ishihara", f"stread_es{es}", method="stread", radius=40.0,
                                      enhance_shadows=es)
                cli_out = self.path(f"ishihara_stread_cli{es}.tif")
                args = [os.path.join(dtcli.TOOLS, "build", "c2g_cli"), "--method", "stread", "--radius", "40",
                        "--rgb-space", "rec2020", src, cli_out] + (["--enhance-shadows"] if es else [])
                subprocess.run(args, check=True, capture_output=True)
                expect = tifffile.imread(cli_out)[..., 0].astype(np.float64)
                self.assertLess(np.abs(out[..., 0] - expect).max(), 1e-4)


class TestIopOrder(unittest.TestCase):
    def test_c2g_after_filmicrgb_in_all_tables(self):
        with open(os.path.join(SRC, "common", "iop_order.c")) as f:
            text = f.read()
        tables = re.findall(r"const dt_iop_order_entry_t (\w+)\[\] = \{(.*?)\n\};", text, re.S)
        names = [t for t, _ in tables]
        for t in ("legacy_order", "v30_order", "v50_order", "v30_jpg_order", "v50_jpg_order"):
            self.assertIn(t, names)
        for t, body in tables:
            ops = re.findall(r'"(\w+)"', body)
            with self.subTest(table=t):
                self.assertEqual(ops.count("c2g"), 1)
                self.assertGreater(ops.index("c2g"), ops.index("filmicrgb"))
                self.assertEqual(ops.index("c2g") + 1, ops.index("colisa"))


if __name__ == "__main__":
    unittest.main()
