"""Validation against OpenCV's cv2.decolor (Lu/Xu/Jia, ICCP/IJCV polynomial version).

cv2.decolor is the 9-term polynomial model with an iterative solver, not the
66-candidate real-time search. So:
  - c2g_cli --method poly must match cv2.decolor (asserted: correlation > 0.99);
  - c2g_cli --method global (rtcpd) vs cv2.decolor is only reported.
On the neutral gray ramp the 9x9 system is singular: cv2.decolor returns a
constant 255 image, c2g uses a pseudo-inverse and keeps the ramp. That case
is reported, not asserted.
Results are written to out/validation/opencv.txt.
"""
import os
import sys
import unittest

import cv2
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)

import c2g_ref as ref  # noqa: E402
from test_cli import CliTestCase, read  # noqa: E402

IMAGES = ["isoluminant", "hue_sweep", "ishihara", "smooth", "gray_ramp"]  # uniform: cv2 divides by 0
REPORT = os.path.join(TOOLS, "out", "validation", "opencv.txt")


def cv2_gray(png):
    bgr = cv2.imread(png, cv2.IMREAD_COLOR)
    gray, _ = cv2.decolor(bgr)
    return gray.astype(np.float64) / 255.0


class TestOpenCV(CliTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # 8-bit TIFF with exactly the pixels cv2 reads from the PNG
        for name in IMAGES:
            rgb = cv2.cvtColor(cv2.imread(cls.files[name]["srgb8"]), cv2.COLOR_BGR2RGB)
            p = os.path.join(cls.dir, f"{name}_srgb8.tif")
            tifffile.imwrite(p, rgb, photometric="rgb")
            cls.files[name]["srgb8tif"] = p
        cls.rows = []

    @classmethod
    def tearDownClass(cls):
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        with open(REPORT, "w") as f:
            f.write("image method corr MAD(8-bit levels)\n")
            for r in cls.rows:
                f.write("%s %s %.4f %.2f\n" % r)

    def compare(self, name, method):
        out, _ = self.run_method(name, method, kind="srgb8tif")
        ours = ref.srgb_oetf(out[..., 0])
        theirs = cv2_gray(self.files[name]["srgb8"])
        corr = np.corrcoef(ours.ravel(), theirs.ravel())[0, 1]
        mad = np.abs(ours - theirs).mean() * 255.0
        self.rows.append((name, method, corr, mad))
        return corr, mad

    def test_poly_matches_cv2_decolor(self):
        for name in IMAGES:
            with self.subTest(image=name):
                corr, _ = self.compare(name, "poly")
                if name != "gray_ramp":
                    self.assertGreater(corr, 0.99)

    def test_rtcpd_vs_cv2_reported(self):
        for name in IMAGES:
            self.compare(name, "global")


if __name__ == "__main__":
    unittest.main()
