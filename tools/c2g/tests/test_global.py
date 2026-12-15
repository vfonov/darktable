"""Global methods (rtcpd, gcs): C core via c2g_cli vs the numpy reference."""
import os
import re
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import c2g_ref as ref  # noqa: E402
from test_cli import CliTestCase, read  # noqa: E402

SYNTH = ["isoluminant", "hue_sweep", "ishihara", "smooth", "gray_ramp", "uniform"]


def parse_kv(stdout):
    kv = dict(re.findall(r"(\w+)=(\S+)", stdout))
    if "weights" in kv:
        kv["weights"] = np.array([float(v) for v in kv["weights"].split(",")])
    return kv


class TestGlobalVsReference(CliTestCase):
    def check_variant(self, method, variant):
        for enc in ("perceptual", "linear"):
            for name in SYNTH:
                with self.subTest(image=name, encoding=enc):
                    lin = read(self.files[name]["lin"])
                    _, p = self.run_method(name, method, "--encoding", enc)
                    w_c = parse_kv(p.stdout)["weights"]
                    w_r, obj_r, objs = ref.global_estimate(lin, variant, enc)
                    if not np.allclose(w_c, w_r, atol=1e-6):
                        # accept only a numerical near-tie between the two candidates
                        i_c = int(np.argmin(np.abs(ref.candidates() - w_c).sum(axis=1)))
                        self.assertLess(abs(objs[i_c] - obj_r), 1e-6 * max(1.0, abs(obj_r)),
                                        f"C chose {w_c}, reference {w_r}")

    def test_rtcpd_matches_reference(self):
        self.check_variant("global", "rtcpd")

    def test_gcs_matches_reference(self):
        self.check_variant("gcs", "gcs")

    def test_output_is_mix_of_weights(self):
        lin = read(self.files["ishihara"]["lin"])
        out, p = self.run_method("ishihara", "global")
        w = parse_kv(p.stdout)["weights"]
        expect = ref.srgb_eotf(ref.srgb_oetf(lin) @ w)
        self.assertLess(np.abs(out[..., 0] - expect).max(), 1e-5)

    def test_isoluminant_gets_contrast(self):
        for method in ("global", "gcs"):
            out, _ = self.run_method("isoluminant", method)
            L = ref.lstar_from_y(out[..., 0])
            # 4 rows of colour pairs (alternating 32 px blocks). One linear mix cannot keep
            # every pair apart, so require contrast on average (luminance gives 0 everywhere).
            rows = [abs(L[r, 16] - L[r, 48]) for r in (10, 74, 138, 202)]
            self.assertGreater(np.mean(rows), 10.0, f"{method}: {rows}")

    def test_gray_ramp_unchanged(self):
        lin = read(self.files["gray_ramp"]["lin"])
        for method in ("global", "gcs"):
            out, _ = self.run_method("gray_ramp", method)
            self.assertLess(np.abs(out - lin).max(), 1e-5, method)


if __name__ == "__main__":
    unittest.main()
