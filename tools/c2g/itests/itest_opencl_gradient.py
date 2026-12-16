"""OpenCL gradient (Farup) method: CPU core vs pocl vs NVIDIA, stage by stage.

Runs tools/c2g/build/c2g_clrun, which drives the GPU solver through the same
host driver as the darktable module (src/iop/c2g_cl_gradient.h), against the
CPU core (src/iop/c2g_core.h). Stages:

  gfields   c0, V, D and the right-hand side b = G^T D V
  gop       (I + tau G^T D G) x on fixed CPU fields, and dot products
  gmg       multigrid stencils of every level and the level-0 diagonal
  gvcycle   one V-cycle on a fixed right-hand side
  gradient  the whole method, RGBA output

For gop, gmg and gvcycle the OpenCL side receives the CPU fields, so each
stage is compared on identical inputs. Writes
tools/c2g/out/validation/opencl_gradient.txt.
"""
import os
import subprocess
import tempfile
import unittest

import numpy as np
import tifffile

import dtcli
import make_test_images as mti
import xmp

REPORT = os.path.join(dtcli.TOOLS, "out", "validation", "opencl_gradient.txt")
CLRUN = os.path.join(dtcli.TOOLS, "build", "c2g_clrun")
PLATFORMS = {"cpu": "cpu", "pocl": "Portable", "nvidia": "NVIDIA"}
PAIRS = [("cpu", "pocl"), ("cpu", "nvidia"), ("pocl", "nvidia")]
SYNTH = ("ishihara", "isoluminant", "hue_sweep", "gray_ramp")
RAWS = ("DSCF5411.RAF", "DSC00057.ARW")
LINES = []


def setUpModule():
    LINES.clear()


def tearDownModule():
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a" if os.environ.get("C2G_REPORT_APPEND") else "w") as f:
        f.write("c2g gradient method, CPU core vs OpenCL (pocl, NVIDIA), |difference| per stage\n")
        f.write("".join(LINES))


def write_raw(path, rgb):
    h, w = rgb.shape[:2]
    rgba = np.concatenate([rgb.astype(np.float32), np.ones((h, w, 1), np.float32)], axis=2)
    with open(path, "wb") as f:
        f.write(np.array([w, h], np.int32).tobytes())
        f.write(rgba.tobytes())


def read_flat(path):
    return np.fromfile(path, np.float32, offset=8).astype(np.float64)


class GradientCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="c2g-oclg-")
        files = mti.generate(cls.dir)
        cls.inputs = {}
        for name in SYNTH:
            rgb = tifffile.imread(files[name]["lin"])[..., :3]
            cls.inputs[name] = os.path.join(cls.dir, f"{name}.raw")
            write_raw(cls.inputs[name], rgb)
        dtcli.reset_configdir()
        for raw in RAWS:
            src = os.path.join(dtcli.RAWS, raw)
            if not os.path.exists(src):
                continue
            stem = os.path.splitext(raw)[0]
            x = xmp.c2g_xmp(os.path.join(cls.dir, f"{stem}_off.xmp"), enabled=False)
            col, _ = dtcli.export(src, x, os.path.join(cls.dir, f"{stem}.tif"), width=1200, hq=False)
            cls.inputs[stem] = os.path.join(cls.dir, f"{stem}.raw")
            write_raw(cls.inputs[stem], col[..., :3])

    def run_all(self, mode, src, tag, opts=()):
        outs = {}
        for dev, plat in PLATFORMS.items():
            out = os.path.join(self.dir, f"{tag}_{mode}_{dev}.raw")
            p = subprocess.run([CLRUN, plat, mode, src, out] + list(opts), capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, f"{dev}: {p.stderr}")
            outs[dev] = read_flat(out)
        return outs

    def report(self, stage, name, label, outs, rel=False):
        res = {}
        for a, b in PAIRS:
            d = np.abs(outs[a] - outs[b])
            if rel:
                d = d / max(np.abs(outs[a]).max(), 1e-30)
            res[(a, b)] = (float(d.mean()), float(np.percentile(d, 99.9)), float(d.max()))
        LINES.append(f"{stage:9s} {name:11s} {label:6s} " + "  ".join(
            f"{a}-{b} mean {m:.1e} p99.9 {p:.1e} max {x:.1e}" for (a, b), (m, p, x) in res.items()) + "\n")
        return res


class TestFields(GradientCase):
    """c0, vx, vy, d11, d12, d22, b (7 planes)."""

    def test_fields(self):
        for name, src in self.inputs.items():
            for metric in ("din99", "lab"):
                outs = self.run_all("gfields", src, f"{name}_{metric}", [f"metric={int(metric == 'din99')}"])
                n = outs["cpu"].size // 7
                planes = {dev: o.reshape(7, n) for dev, o in outs.items()}
                for k, label in enumerate(("c0", "vx", "vy", "d11", "d12", "d22", "b")):
                    res = self.report("gfields", f"{name}", f"{label}/{metric[0]}",
                                      {d: p[k] for d, p in planes.items()})
                    with self.subTest(image=name, metric=metric, plane=label):
                        for pair, (mean, p999, mx) in res.items():
                            if label == "c0":
                                self.assertLess(mx, 1e-5, pair)
                            else:
                                # the eigenvector can flip where l+ ~ l- (degenerate
                                # tensor); such pixels must stay isolated
                                self.assertLess(mean, 1e-5, pair)
                                self.assertLess(p999, 1e-3, pair)


class TestSolverStages(GradientCase):
    """Operator, dot products, multigrid stencils and one V-cycle on the CPU fields."""

    def test_op_and_dot(self):
        for name, src in self.inputs.items():
            outs = self.run_all("gop", src, name)
            ops = {d: o[:-2] for d, o in outs.items()}
            dots = {d: o[-2:] for d, o in outs.items()}
            res = self.report("gop", name, "Ax/rel", ops, rel=True)
            dres = {p: np.abs(dots[p[0]] - dots[p[1]]) / np.abs(dots["cpu"]) for p in PAIRS}
            LINES.append(f"gop       {name:11s} dots   " + "  ".join(
                f"{a}-{b} rel {dres[(a, b)].max():.1e}" for a, b in PAIRS) + "\n")
            with self.subTest(image=name):
                for pair, (mean, p999, mx) in res.items():
                    self.assertLess(mx, 1e-5, pair)
                for pair, d in dres.items():
                    self.assertLess(d.max(), 1e-6, pair)

    def test_multigrid_stencils(self):
        for name, src in self.inputs.items():
            outs = self.run_all("gmg", src, name)
            w, h = (int(v) for v in np.fromfile(src, np.int32, count=2))
            # diagonal and stencils of levels 1.., then the weights of levels 0..nlev-2
            n_st, lw, lh = w * h, w, h
            while lw > 8 and lh > 8:
                lw, lh = (lw + 1) // 2, (lh + 1) // 2
                n_st += 9 * lw * lh
            res = self.report("gmg", name, "st/rel", {d: o[:n_st] for d, o in outs.items()}, rel=True)
            resw = self.report("gmg", name, "pw/abs", {d: o[n_st:] for d, o in outs.items()})
            with self.subTest(image=name):
                for pair, (mean, p999, mx) in res.items():
                    self.assertLess(mx, 1e-5, pair)
                for pair, (mean, p999, mx) in resw.items():
                    self.assertLess(mx, 1e-5, pair)

    def test_vcycle(self):
        for name, src in self.inputs.items():
            outs = self.run_all("gvcycle", src, name)
            res = self.report("gvcycle", name, "x/rel", outs, rel=True)
            with self.subTest(image=name):
                for pair, (mean, p999, mx) in res.items():
                    self.assertLess(mx, 1e-4, pair)


# acceptance (user decision): mean < 1e-4, p99.9 < 1e-3, max < 5e-3 on the
# linear output; looser than the 1e-4 used for global and STRESS because the
# CG iterates depend on float summation order and on -cl-fast-relaxed-math
# trigonometry (eigenvector angle)
GRAD_TOL = (1e-4, 1e-3, 5e-3)
GRAD_CASES = {
    "default": [],
    "lab": ["metric=0"],
    "iso": ["iso=1"],
    "eq3": ["eq3=1"],
    "scaled": ["scale=0.25", "sigma=4"],
}


class TestGradient(GradientCase):
    def test_gradient(self):
        for name, src in self.inputs.items():
            for case, opts in GRAD_CASES.items():
                outs = self.run_all("gradient", src, f"{name}_{case}", opts)
                rgb = {d: o.reshape(-1, 4)[:, :3] for d, o in outs.items()}
                res = self.report("gradient", name, case[:6], rgb)
                with self.subTest(image=name, case=case):
                    for pair, (mean, p999, mx) in res.items():
                        self.assertLess(mean, GRAD_TOL[0], pair)
                        self.assertLess(p999, GRAD_TOL[1], pair)
                        self.assertLess(mx, GRAD_TOL[2], pair)


if __name__ == "__main__":
    unittest.main()
