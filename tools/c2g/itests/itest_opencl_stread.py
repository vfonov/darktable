"""OpenCL STRESS-AD: CPU core vs pocl vs NVIDIA (c2g_clrun).

Stages: stensor (D from the encoded RGB), senv (the six envelopes after the
projected implicit steps) and stread (RGBA output). Same images as
itest_opencl_gradient; every case sets a buffer scale, so radius 300 is a
realistic fraction of the 1200 px raw exports. Acceptance as for the
gradient method (GRAD_TOL). Writes tools/c2g/out/validation/opencl_stread.txt.
"""
import os
import unittest

import numpy as np

import dtcli
from itest_opencl_gradient import GRAD_TOL, PAIRS, GradientCase

REPORT = os.path.join(dtcli.TOOLS, "out", "validation", "opencl_stread.txt")
LINES = []
CASES = {
    "default": ["scale=0.2"],
    "enhance": ["scale=0.2", "enhance=1"],
    "iso": ["scale=0.2", "siso=1"],
    "sigma": ["scale=0.25", "ssigma=4"],
    "image": ["scale=0.2", "sinit=1"],
    "linear": ["scale=0.2", "enc=0", "attachment=0.5"],
}


def setUpModule():
    LINES.clear()


def tearDownModule():
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write("c2g STRESS-AD, CPU core vs OpenCL (pocl, NVIDIA), |difference| per stage\n")
        f.write("".join(LINES))


class StreadCase(GradientCase):
    def report(self, stage, name, label, outs, rel=False):
        res = {}
        for a, b in PAIRS:
            d = np.abs(outs[a] - outs[b])
            res[(a, b)] = (float(d.mean()), float(np.percentile(d, 99.9)), float(d.max()))
        LINES.append(f"{stage:8s} {name:11s} {label:9s} " + "  ".join(
            f"{a}-{b} mean {m:.1e} p99.9 {p:.1e} max {x:.1e}" for (a, b), (m, p, x) in res.items()) + "\n")
        return res

    def check(self, res, tol=GRAD_TOL):
        for pair, (mean, p999, mx) in res.items():
            self.assertLess(mean, tol[0], pair)
            self.assertLess(p999, tol[1], pair)
            self.assertLess(mx, tol[2], pair)


class TestStreadTensor(StreadCase):
    """d11 d12 d22 from the encoded RGB (forward differences)."""

    def test_tensor(self):
        for name, src in self.inputs.items():
            for case in ("default", "sigma", "linear"):
                outs = self.run_all("stensor", src, f"{name}_{case}", CASES[case])
                n = outs["cpu"].size // 3
                for k, label in enumerate(("d11", "d12", "d22")):
                    res = self.report("stensor", name, f"{label}/{case[:4]}",
                                      {d: o.reshape(3, n)[k] for d, o in outs.items()})
                    with self.subTest(image=name, case=case, plane=label):
                        # D does not depend on the eigenvector's sign: no flips
                        self.check(res, (1e-6, 1e-5, 1e-4))


class TestStread(StreadCase):
    def test_envelopes_and_output(self):
        for name, src in self.inputs.items():
            for case, opts in CASES.items():
                env = self.run_all("senv", src, f"{name}_{case}", opts)
                res = self.report("senv", name, case, env)
                with self.subTest(image=name, case=case, stage="senv"):
                    self.check(res)
                outs = self.run_all("stread", src, f"{name}_{case}", opts)
                res = self.report("stread", name, case, {d: o.reshape(-1, 4)[:, :3] for d, o in outs.items()})
                with self.subTest(image=name, case=case, stage="stread"):
                    self.check(res)


if __name__ == "__main__":
    unittest.main()
