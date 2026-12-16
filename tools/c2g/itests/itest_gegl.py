"""darktable's c2g STRESS vs GEGL's gegl:c2g (GIMP's "Color to Gray" filter).

tests/test_gegl.py checks the C port (CLI) against GEGL; this checks the
darktable module itself. The module runs STRESS on the working-space RGB
(linear Rec.2020), so GEGL is given the same numbers: the Rec.2020 values,
sRGB-encoded because GEGL's TIFF loader linearizes untagged float TIFFs.
GEGL writes its gray ratio sRGB-encoded; it is decoded before comparing.

Both are random (GEGL reseeds on every run), so the test is statistical as in
tests/test_gegl.py: corr(module, GEGL) >= min(0.98, corr(GEGL, GEGL) - 0.02)
and mean gray within 0.02. Results go to out/validation/gegl_module.txt.
"""
import os
import subprocess
import unittest

import numpy as np
import tifffile

import dtcli
import c2g_ref as ref
from itest_module import ModuleTestCase

IMAGES = ["isoluminant", "hue_sweep", "ishihara", "smooth", "gray_ramp"]
SETTINGS = [dict(radius=300, samples=4, iterations=10, enhance=False),
            dict(radius=100, samples=6, iterations=20, enhance=True)]
REPORT = os.path.join(dtcli.TOOLS, "out", "validation", "gegl_module.txt")


def gegl_c2g(src, dst, radius, samples, iterations, enhance):
    args = ["gegl", src, "-o", dst, "--", "c2g", f"radius={radius}", f"samples={samples}",
            f"iterations={iterations}"]
    if enhance:
        args.append("enhance-shadows=true")
    subprocess.run(args, check=True, capture_output=True)
    return ref.srgb_eotf(tifffile.imread(dst)[..., 0].astype(np.float64))


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


class TestModuleVsGegl(ModuleTestCase):
    rows = []

    @classmethod
    def tearDownClass(cls):
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        with open(REPORT, "w") as f:
            f.write("darktable c2g STRESS (encoding linear) vs gegl:c2g on the working-space RGB\n"
                    "image       radius samples iterations enhance | corr(dt,gegl) corr(gegl,gegl) "
                    "MAD(dt,gegl) MAD(gegl,gegl) mean(dt) mean(gegl)\n")
            for r in cls.rows:
                f.write("%-11s %4d %2d %2d %d | %.4f %.4f %.4f %.4f %.4f %.4f\n" % r)

    def test_module_matches_gegl_statistically(self):
        for st in SETTINGS:
            for name in IMAGES:
                with self.subTest(image=name, **st):
                    rgb = self.lin(name) @ dtcli.REC709_TO_REC2020.T
                    src = self.path(f"{name}_rec2020_enc.tif")
                    tifffile.imwrite(src, ref.srgb_oetf(np.clip(rgb, 0.0, None)).astype(np.float32),
                                     photometric="rgb")
                    g1 = gegl_c2g(src, self.path(f"{name}_g1.tif"), **st)
                    g2 = gegl_c2g(src, self.path(f"{name}_g2.tif"), **st)
                    out, _ = self.run_xmp(name, f"gegl_r{st['radius']}_e{int(st['enhance'])}", method="stress",
                                          encoding=0, radius=float(st["radius"]), samples=st["samples"],
                                          iterations=st["iterations"], enhance_shadows=int(st["enhance"]))
                    dt = out[..., 0].astype(np.float64)
                    c_dg, c_gg = corr(dt, g1), corr(g1, g2)
                    self.rows.append((name, st["radius"], st["samples"], st["iterations"], st["enhance"],
                                      c_dg, c_gg, np.abs(dt - g1).mean(), np.abs(g1 - g2).mean(),
                                      dt.mean(), g1.mean()))
                    self.assertGreaterEqual(c_dg, min(0.98, c_gg - 0.02))
                    self.assertLess(abs(dt.mean() - g1.mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
