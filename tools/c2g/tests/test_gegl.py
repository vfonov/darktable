"""STRESS port vs GEGL's gegl:c2g (statistical: both are random).

GEGL reseeds its RNG on every run, so two GEGL runs differ too. Their mutual
correlation is the noise ceiling: the port must correlate with GEGL at least
min(0.98, ceiling - 0.02), and the mean gray must agree within 0.02.
GEGL processes linear RGB and produces the ratio as linear Y ("YA float"), so
the port is run with --encoding linear. GEGL's TIFF saver stores that Y
sRGB-encoded (a uniform image with enhance-shadows, ratio exactly 0.5, is
written as 0.7354), so GEGL's file is decoded with the sRGB EOTF before
comparing. Its TIFF loader likewise treats untagged float TIFF as sRGB-encoded
and linearises it before c2g, so GEGL is given the sRGB-encoded float version
of the linear test image: c2g then sees exactly the linear values the port sees.
Results go to out/validation/gegl.txt.
"""
import os
import subprocess
import sys
import unittest

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)

import c2g_ref as ref  # noqa: E402
from test_cli import CliTestCase  # noqa: E402

IMAGES = ["isoluminant", "hue_sweep", "ishihara", "smooth", "gray_ramp"]
SETTINGS = [dict(radius=300, samples=4, iterations=10, enhance=False),
            dict(radius=50, samples=4, iterations=10, enhance=False),
            dict(radius=100, samples=6, iterations=20, enhance=True)]
REPORT = os.path.join(TOOLS, "out", "validation", "gegl.txt")


def gegl_c2g(src, dst, radius, samples, iterations, enhance):
    args = ["gegl", src, "-o", dst, "--", "c2g", f"radius={radius}", f"samples={samples}",
            f"iterations={iterations}"]
    if enhance:
        args.append("enhance-shadows=true")
    subprocess.run(args, check=True, capture_output=True)
    return ref.srgb_eotf(tifffile.imread(dst)[..., 0].astype(np.float64))


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


class TestGegl(CliTestCase):
    rows = []

    @classmethod
    def tearDownClass(cls):
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        with open(REPORT, "w") as f:
            f.write("image radius samples iterations enhance | corr(port,gegl) corr(gegl,gegl) "
                    "MAD(port,gegl) MAD(gegl,gegl) mean(port) mean(gegl)\n")
            for r in cls.rows:
                f.write("%-11s %4d %2d %2d %d | %.4f %.4f %.4f %.4f %.4f %.4f\n" % r)

    def test_port_matches_gegl_statistically(self):
        for st in SETTINGS:
            for name in IMAGES:
                with self.subTest(image=name, **st):
                    src = self.out(f"{name}_enc_float.tif")
                    lin = tifffile.imread(self.files[name]["lin"]).astype(np.float64)
                    tifffile.imwrite(src, ref.srgb_oetf(lin).astype(np.float32), photometric="rgb")
                    g1 = gegl_c2g(src, self.out(f"{name}_g1.tif"), **st)
                    g2 = gegl_c2g(src, self.out(f"{name}_g2.tif"), **st)
                    extra = ["--encoding", "linear", "--radius", st["radius"], "--samples", st["samples"],
                             "--iterations", st["iterations"]]
                    if st["enhance"]:
                        extra.append("--enhance-shadows")
                    ours, _ = self.run_method(name, "stress", *extra)
                    ours = ours[..., 0]
                    c_pg, c_gg = corr(ours, g1), corr(g1, g2)
                    self.rows.append((name, st["radius"], st["samples"], st["iterations"], st["enhance"],
                                      c_pg, c_gg, np.abs(ours - g1).mean(), np.abs(g1 - g2).mean(),
                                      ours.mean(), g1.mean()))
                    self.assertGreaterEqual(c_pg, min(0.98, c_gg - 0.02))
                    self.assertLess(abs(ours.mean() - g1.mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
