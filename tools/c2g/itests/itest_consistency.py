"""Preview/export consistency and tiling on the test raws (darktable-cli, CPU;
TestConsistencyGPU repeats the gradient case on the NVIDIA device).

Full-size export, area-downsampled, vs an export at --width 800 --hq false
(the pipe runs at the reduced scale, as the preview does). darktable's own
reduced-size pipe differs from area downsampling (plain luminance already
gives MAD ~0.01 L*/100), so the test compares the c2g effect,
L*(method) - L*(luminance), between the two scales. Results are written to
tools/c2g/out/validation/consistency.txt (consistency_gpu.txt).
"""
import os
import time
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

import dtcli
import xmp

OUT = os.path.join(dtcli.TOOLS, "out", "itest")
REPORT = os.path.join(dtcli.TOOLS, "out", "validation", "consistency.txt")
RAWS = [os.path.join(dtcli.RAWS, f) for f in ("DSC00057.ARW", "DSCF5282.RAF", "DSCF5411.RAF")]
CASES = {
    "luminance": dict(method="rtcpd", strength=0.0),
    "rtcpd": dict(method="rtcpd", weights=(0.2, 0.5, 0.3)),
    "stress": dict(method="stress"),
    "gradient": dict(method="gradient"),
    "stread": dict(method="stread"),
}
# limits on the effect difference (L*/100) between scales; STRESS is per-pixel
# random sampling, so its noise is compared after a 2 px blur. STRESS also has
# a systematic scale dependence: its min/max envelopes see fewer extremes in
# downscaled data (measured: full-size darker by 0.2-0.6 L* on average, 2 px
# blurred MAD 0.006-0.011, 8 px blurred 0.005-0.009). That is the method, not
# the port (GEGL has no notion of scale at all), so its limit is wider.
# STRESS-AD (user decision): unblurred MAD < 0.01. Its effect is large (0.30-0.34
# L*/100) and its gray step (STRESS's) is a strongly non-linear per-pixel
# function, so pixel-level differences remain where the envelopes agree
# (measured MAD 0.0066-0.0094, 2 px blurred 0.0027-0.0043; tensor smoothing
# sigma 1-2 does not change it).
LIMITS = {"rtcpd": (0.003, None), "gradient": (0.006, None), "stress": (None, 0.015), "stread": (0.01, None)}


def L(img):
    return dtcli.lstar(img[..., 1]) / 100


class TestConsistency(unittest.TestCase):
    report = REPORT
    cases = CASES
    methods = ("rtcpd", "stress", "gradient", "stread")
    export_kw = {}

    @classmethod
    def setUpClass(cls):
        dtcli.reset_configdir()
        os.makedirs(OUT, exist_ok=True)
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        cls.lines = []

    @classmethod
    def tearDownClass(cls):
        with open(cls.report, "w") as f:
            f.write("preview/export consistency, effect = L*(method) - L*(luminance), units L*/100\n")
            f.write("".join(cls.lines))

    def export_pair(self, raw, tag, kw):
        name = os.path.splitext(os.path.basename(raw))[0]
        x = xmp.c2g_xmp(os.path.join(OUT, f"{name}_{tag}.xmp"), **kw)
        t0 = time.time()
        full, _ = dtcli.export(raw, x, os.path.join(OUT, f"{name}_{tag}_full.tif"), **self.export_kw)
        t1 = time.time()
        small, _ = dtcli.export(raw, x, os.path.join(OUT, f"{name}_{tag}_small.tif"), width=800, hq=False,
                                **self.export_kw)
        return full, small, t1 - t0

    def test_effect_consistent_across_scales(self):
        for raw in RAWS:
            if not os.path.exists(raw):
                self.skipTest(f"missing {raw}")
            name = os.path.basename(raw)
            res = {tag: self.export_pair(raw, tag, kw) for tag, kw in self.cases.items()}
            lf, ls, _ = res["luminance"]
            lfs = dtcli.resize_area(L(lf), *ls.shape[:2])
            lss = L(ls)
            for tag in self.methods:
                f, s, t = res[tag]
                ef = dtcli.resize_area(L(f), *s.shape[:2]) - lfs
                es = L(s) - lss
                mad = np.abs(ef - es).mean()
                madb = np.abs(gaussian_filter(ef, 2) - gaussian_filter(es, 2)).mean()
                self.lines.append(f"{name:14s} {tag:9s} full {f.shape[1]}x{f.shape[0]} {t:6.1f} s  "
                                  f"|effect| {np.abs(es).mean():.4f}  MAD {mad:.4f}  MAD(2px blur) {madb:.4f}\n")
                lim, limb = LIMITS[tag]
                with self.subTest(raw=name, method=tag):
                    if lim is not None:
                        self.assertLess(mad, lim)
                    if limb is not None:
                        self.assertLess(madb, limb)


class TestConsistencyGPU(TestConsistency):
    """The gradient method and STRESS-AD on the GPU (OpenCL solvers), same limits."""
    report = os.path.join(dtcli.TOOLS, "out", "validation", "consistency_gpu.txt")
    cases = {k: CASES[k] for k in ("luminance", "gradient", "stread")}
    methods = ("gradient", "stread")
    export_kw = dict(opencl=True, extra_conf=("clplatform_portablecomputinglanguage=FALSE",
                                              "clplatform_nvidiacuda=TRUE"))

    def export_pair(self, raw, tag, kw):
        return super().export_pair(raw, f"{tag}_gpu", kw)


class TestTiling(unittest.TestCase):
    """Small host memory (resourcelevel=mini) forces STRESS to tile; the
    gradient refuses tiling. Both must equal the untiled export."""

    def test_tiled_equals_untiled(self):
        raw = RAWS[0]
        if not os.path.exists(raw):
            self.skipTest(f"missing {raw}")
        os.makedirs(OUT, exist_ok=True)
        for tag, kw in (("stress", dict(method="stress", radius=100)), ("gradient", dict(method="gradient"))):
            x = xmp.c2g_xmp(os.path.join(OUT, f"tile_{tag}.xmp"), **kw)
            a, _ = dtcli.export(raw, x, os.path.join(OUT, f"tile_{tag}_unrestricted.tif"),
                                extra_conf=("resourcelevel=unrestricted",), debug=("tiling",))
            b, log = dtcli.export(raw, x, os.path.join(OUT, f"tile_{tag}_mini.tif"),
                                  extra_conf=("resourcelevel=mini",), debug=("tiling",))
            with self.subTest(method=tag):
                tiled = any("c2g" in ln and "tile" in ln.lower() for ln in log.splitlines())
                if tag == "stress":
                    self.assertTrue(tiled, "STRESS was expected to tile with resourcelevel=mini")
                self.assertEqual(np.abs(a - b).max(), 0.0)


if __name__ == "__main__":
    unittest.main()
