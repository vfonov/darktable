"""STRESS-AD vs STRESS on the test raws (spec 2d): speckle, local contrast, time.

The raws are exported at 1200 px with c2g off (darktable-cli, linear
Rec.709); c2g_cli then runs each method at the export's scale (radius in
full-resolution pixels). Speckle is metrics.flat_noise, local contrast
metrics.local_contrast. Like STRESS, STRESS-AD raises local contrast, which
amplifies the input's own noise in flat regions; sampling speckle is what
grows faster than that gain. Checks: STRESS-AD speckle < 0.5 x STRESS's, and
(noise / luminance noise) <= 1.3 x (contrast / luminance contrast). Written to tools/c2g/out/validation/stread_noise.txt.
"""
import os
import subprocess
import tempfile
import unittest

import numpy as np
import tifffile

import dtcli
import xmp
import metrics

REPORT = os.path.join(dtcli.TOOLS, "out", "validation", "stread_noise.txt")
CLI = os.path.join(dtcli.TOOLS, "build", "c2g_cli")
# full-resolution widths of the darktable exports
FULL_WIDTH = {"DSC00057.ARW": 7032, "DSCF5282.RAF": 6240, "DSCF5411.RAF": 6240}
METHODS = ("luminance", "stress", "gradient", "stread")


class TestStreadNoise(unittest.TestCase):
    def test_raws(self):
        d = tempfile.mkdtemp(prefix="c2g-stread-")
        dtcli.reset_configdir()
        lines = ["image     method     flat_noise  local_contrast  time_ms  (flat fraction)"]
        found = 0
        for raw, fw in FULL_WIDTH.items():
            src = os.path.join(dtcli.RAWS, raw)
            if not os.path.exists(src):
                continue
            found += 1
            stem = os.path.splitext(raw)[0]
            x = xmp.c2g_xmp(os.path.join(d, f"{stem}_off.xmp"), enabled=False)
            colp = os.path.join(d, f"{stem}.tif")
            col, _ = dtcli.export(src, x, colp, width=1200, hq=False)
            scale = col.shape[1] / fw
            res, lc = {}, {}
            for m in METHODS:
                out = os.path.join(d, f"{stem}_{m}.tif")
                p = subprocess.run([CLI, "--method", m, "--scale", str(scale), "--time", colp, out],
                                   capture_output=True, text=True, check=True)
                ms = float(p.stdout.split("time_ms=")[1].split()[0])
                g = tifffile.imread(out)[..., 0].astype(np.float64)
                noise, flat = metrics.flat_noise(g, col)
                res[m], lc[m] = noise, metrics.local_contrast(g)
                lines.append(f"{stem:9s} {m:10s} {noise:10.5f}  {lc[m]:14.2f}  "
                             f"{ms:7.0f}  ({flat:.2f})")
            with self.subTest(image=stem):
                self.assertLess(res["stread"], 0.5 * res["stress"])
                gain = {m: (res[m] / res["luminance"]) / (lc[m] / lc["luminance"]) for m in ("stress", "stread")}
                lines.append(f"{stem:9s} noise gain / contrast gain: stress {gain['stress']:.2f} "
                             f"stread {gain['stread']:.2f}")
                self.assertLess(gain["stread"], 1.3)
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        with open(REPORT, "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines))
        if not found:
            self.skipTest("no test raws")


if __name__ == "__main__":
    unittest.main()
