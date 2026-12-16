"""CPU vs pocl (CPU OpenCL) vs NVIDIA (GPU OpenCL) for c2g.

TestKernels runs data/kernels/c2g.cl through tools/c2g/build/c2g_clrun on
each OpenCL platform with the module's arguments, against the CPU core.
TestDarktable exports through darktable-cli on the CPU and on the NVIDIA
device. darktable cannot use the pocl device on this machine: image buffer
allocation fails with CL_INVALID_OPERATION and the CPU fallback then
produces wrong colours, with stock modules too (sigmoid alone: max
difference 0.84), so pocl is only tested at the kernel level.

Inputs are float TIFFs (a synthetic image and a colour export of a raw), so
the darktable pipe is colorin -> c2g -> colorout and differences come from
c2g. The gradient method runs on the GPU too (src/iop/c2g_cl_gradient.h; its
stages are tested in itest_opencl_gradient.py); when the image does not fit
the device darktable falls back to the CPU path (TestGradientFallback).
Writes tools/c2g/out/validation/opencl.txt.
"""
import os
import re
import subprocess
import tempfile
import time
import unittest

import numpy as np
import tifffile

import dtcli
import make_test_images as mti
import xmp

REPORT = os.path.join(dtcli.TOOLS, "out", "validation", "opencl.txt")
DEVICES = {
    "cpu": dict(opencl=False, conf=()),
    "nvidia": dict(opencl=True, conf=("clplatform_portablecomputinglanguage=FALSE", "clplatform_nvidiacuda=TRUE")),
}
CLRUN = os.path.join(dtcli.TOOLS, "build", "c2g_clrun")
PLATFORMS = {"cpu": "cpu", "pocl": "Portable", "nvidia": "NVIDIA"}
KERNEL_CASES = {
    "global_perc": ("global", dict(enc=1, w0=0.2, w1=0.5, w2=0.3, strength=1.0)),
    "global_lin": ("global", dict(enc=0, w0=0.1, w1=0.3, w2=0.6, strength=0.7)),
    "stress": ("stress", dict(enc=1, radius=150, samples=4, iterations=10)),
    "stress_enh": ("stress", dict(enc=0, radius=60, samples=6, iterations=20, enhance=1)),
    "stress_scaled": ("stress", dict(enc=1, radius=300, scale=0.25)),
}
METHODS = {
    "rtcpd": dict(method="rtcpd", weights=(0.2, 0.5, 0.3)),
    "rtcpd_linear": dict(method="rtcpd", weights=(0.1, 0.3, 0.6), encoding=0, strength=0.7),
    "stress": dict(method="stress", radius=150),
    "stress_enh": dict(method="stress", radius=60, samples=6, iterations=20, enhance_shadows=1),
    "gradient": dict(method="gradient"),
    "stread": dict(method="stread", radius=60),
    "stread_enh": dict(method="stread", radius=60, enhance_shadows=1, stread_sigma=2.0),
}
TOL = 1e-4
# gradient and STRESS-AD (user decision): mean < 1e-4, p99.9 < 1e-3, max < 5e-3
GRAD_TOL = (1e-4, 1e-3, 5e-3)
PROC_RE = re.compile(r"processed `c2g' on (\w+)")
LINES = []


def setUpModule():
    LINES.clear()


def tearDownModule():
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write("c2g CPU vs pocl vs NVIDIA: max |difference| of linear output values\n")
        f.write("".join(LINES))


class OpenCLCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dtcli.reset_configdir()
        cls.dir = tempfile.mkdtemp(prefix="c2g-ocl-")
        files = mti.generate(cls.dir)
        cls.inputs = {"ishihara": files["ishihara"]["lin"]}
        raw = os.path.join(dtcli.RAWS, "DSCF5411.RAF")
        if os.path.exists(raw):
            x = xmp.c2g_xmp(os.path.join(cls.dir, "off.xmp"), enabled=False)
            col, _ = dtcli.export(raw, x, os.path.join(cls.dir, "raw_color.tif"), width=1600, hq=False)
            p = os.path.join(cls.dir, "raw_color_lin.tif")
            tifffile.imwrite(p, col[..., :3].astype(np.float32))
            cls.inputs["DSCF5411"] = p


class TestKernels(OpenCLCase):
    def test_kernels_agree(self):
        for name, src in self.inputs.items():
            rgb = tifffile.imread(src)[..., :3].astype(np.float32)
            h, w = rgb.shape[:2]
            rgba = np.concatenate([rgb, np.ones((h, w, 1), np.float32)], axis=2)
            raw = os.path.join(self.dir, f"{name}.raw")
            with open(raw, "wb") as f:
                f.write(np.array([w, h], np.int32).tobytes())
                f.write(rgba.tobytes())
            for case, (method, kw) in KERNEL_CASES.items():
                outs, times = {}, {}
                for dev, plat in PLATFORMS.items():
                    out = os.path.join(self.dir, f"{name}_{case}_{dev}.raw")
                    t0 = time.time()
                    subprocess.run([CLRUN, plat, method, raw, out] + [f"{k}={v}" for k, v in kw.items()],
                                   check=True, capture_output=True)
                    times[dev] = time.time() - t0
                    a = np.fromfile(out, np.float32, offset=8).reshape(h, w, 4)
                    outs[dev] = a.astype(np.float64)
                pairs = [("cpu", "pocl"), ("cpu", "nvidia"), ("pocl", "nvidia")]
                diffs = {p: float(np.abs(outs[p[0]] - outs[p[1]]).max()) for p in pairs}
                frac = {p: float((np.abs(outs[p[0]] - outs[p[1]]) > TOL).mean()) for p in pairs}
                LINES.append(f"kernel     {name:9s} {case:14s} " + "  ".join(
                    f"{a}-{b} {diffs[(a, b)]:.2e} (>{TOL:g}: {100 * frac[(a, b)]:.3f}%)" for a, b in pairs) + "\n")
                with self.subTest(image=name, case=case):
                    for p in pairs:
                        if method == "global":
                            self.assertLess(diffs[p], TOL, f"{p}")
                        else:
                            # STRESS: a sample position floor(gx + r cos) can flip between
                            # devices when it lands within rounding of a pixel edge, which
                            # changes that sample; require it to be rare
                            self.assertLess(frac[p], 0.005, f"{p}")


class TestDarktable(OpenCLCase):
    def test_devices_agree(self):
        for name, src in self.inputs.items():
            for mtag, kw in METHODS.items():
                x = xmp.c2g_xmp(os.path.join(self.dir, f"{name}_{mtag}.xmp"), auto_presets_applied=True, **kw)
                outs, where, times = {}, {}, {}
                for dev, cfg in DEVICES.items():
                    t0 = time.time()
                    img, log = dtcli.export(src, x, os.path.join(self.dir, f"{name}_{mtag}_{dev}.tif"),
                                            opencl=cfg["opencl"], extra_conf=cfg["conf"], debug=("perf",))
                    times[dev] = time.time() - t0
                    outs[dev] = img[..., :3]
                    where[dev] = ",".join(sorted(set(PROC_RE.findall(log)))) or "?"
                d = np.abs(outs["cpu"] - outs["nvidia"])
                LINES.append(
                    f"darktable  {name:9s} {mtag:14s} c2g ran on cpu:{where['cpu']} nvidia:{where['nvidia']}  "
                    f"cpu-nvidia max {d.max():.2e}, >{TOL:g}: {100 * (d > TOL).mean():.3f}%  "
                    + "export s: " + " ".join(f"{k} {v:.1f}" for k, v in times.items()) + "\n")
                with self.subTest(image=name, method=mtag):
                    self.assertEqual(where["nvidia"], "GPU", "c2g did not run on the GPU")
                    if mtag.startswith(("gradient", "stread")):
                        self.assertLess(d.mean(), GRAD_TOL[0])
                        self.assertLess(np.percentile(d, 99.9), GRAD_TOL[1])
                        self.assertLess(d.max(), GRAD_TOL[2])
                        # the GPU solver is deterministic
                        again, _ = dtcli.export(src, x, os.path.join(self.dir, f"{name}_{mtag}_nvidia2.tif"),
                                                opencl=True, extra_conf=DEVICES["nvidia"]["conf"])
                        self.assertEqual(float(np.abs(again[..., :3] - outs["nvidia"]).max()), 0.0)
                    elif mtag.startswith("rtcpd"):
                        self.assertLess(d.max(), TOL)
                    else:
                        self.assertLess((d > TOL).mean(), 0.005)


class TestGradientFallback(OpenCLCase):
    """With 200 MB of device memory (resourcelevel=mini) the gradient and
    STRESS-AD methods do not fit the GPU and cannot tile: darktable runs the
    CPU path."""

    def test_fallback(self):
        raw = os.path.join(dtcli.RAWS, "DSCF5411.RAF")
        if not os.path.exists(raw):
            self.skipTest("no raw")
        x0 = xmp.c2g_xmp(os.path.join(self.dir, "fb_off.xmp"), enabled=False)
        col, _ = dtcli.export(raw, x0, os.path.join(self.dir, "fb_color.tif"), width=2400, hq=False)
        src = os.path.join(self.dir, "fb_color_lin.tif")
        tifffile.imwrite(src, col[..., :3].astype(np.float32))
        for method in ("gradient", "stread"):
            x = xmp.c2g_xmp(os.path.join(self.dir, f"fb_{method}.xmp"), auto_presets_applied=True, method=method)
            cpu, _ = dtcli.export(src, x, os.path.join(self.dir, f"fb_{method}_cpu.tif"), opencl=False)
            conf = DEVICES["nvidia"]["conf"] + ("resourcelevel=mini",)
            gpu, log = dtcli.export(src, x, os.path.join(self.dir, f"fb_{method}_mini.tif"), opencl=True,
                                    extra_conf=conf, debug=("perf",))
            where = ",".join(sorted(set(PROC_RE.findall(log)))) or "?"
            d = np.abs(cpu[..., :3] - gpu[..., :3])
            LINES.append(f"fallback   DSCF5411  {method} 2400px resourcelevel=mini: c2g ran on {where}, "
                         f"cpu-mini max {d.max():.2e} mean {d.mean():.2e}\n")
            with self.subTest(method=method):
                self.assertEqual(where, "CPU")
                self.assertLess(d.mean(), 1e-4)


if __name__ == "__main__":
    unittest.main()
