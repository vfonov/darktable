#!/usr/bin/env python3
"""Export a uniform image with a module masked by the depth raster mask, and
compare the mask read back from the export with the one computed from the depth.

    tools/depthfocus/test_mask.py [--cli PATH/darktable-cli] [--opencl]

The depth is a synthetic ramp given through DT_DEPTHFOCUS_DEPTH, so no model
is needed. Everything is written to tools/depthfocus/work/mask/.
"""
import argparse
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work", "mask")

W, H = 900, 600
Z0, Z1 = 1.0, 16.0
COLOR = (0.30, 0.15, 0.08)

ENABLED, RASTER = 1, 8
CS_RGB_SCENE = 4
NORMAL2 = 0x18


def blend(source=None, mask_id=0, instance=0):
    """dt_develop_blend_params_t v14: off, uniform, or a raster mask"""
    mode = 0 if source is None else ENABLED | (RASTER if source else 0)
    return struct.pack("<IiIffIiIfIffffI2I64f16f20siii",
                       mode, CS_RGB_SCENE, NORMAL2, 0.0, 100.0, 0, 0, 0,
                       0.0, 1, 0.0, 0.0, 0.0, 0.0, 0, 0, 0,
                       *([0.0, 0.0, 1.0, 1.0] * 16), *([0.0] * 16),
                       (source or "").encode(), instance, mask_id, 0)


def depthfocus(mode=1, near=0.0, far=3.0, feather=0.5):
    # f/100 and a small maximum blur: only the mask matters here
    return ("depthfocus", 1, struct.pack("<7fi5fifi3f", 1 / 3, 0, 0, 100.0, 0, 0, 1, 0,
                                         0, 0, 0, 1, 0, 12, 0.01,
                                         mode, near, far, feather), blend(), 0)


def monochrome(b):
    return ("monochrome", 2, struct.pack("<4f", 0, 0, 2, 0), b, 0)


def write_xmp(name, items):
    rows = "\n".join(
        f'''     <rdf:li darktable:num="{i}" darktable:operation="{op}" darktable:enabled="1"
      darktable:modversion="{ver}" darktable:params="{par.hex()}" darktable:multi_name=""
      darktable:multi_priority="{prio}" darktable:blendop_version="14"
      darktable:blendop_params="{b.hex()}"/>'''
        for i, (op, ver, par, b, prio) in enumerate(items))
    path = os.path.join(WORK, name + ".xmp")
    with open(path, "w") as f:
        f.write(f'''<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:darktable="http://darktable.sf.net/"
   darktable:xmp_version="5" darktable:raw_params="0" darktable:auto_presets_applied="1"
   darktable:history_end="{len(items)}">
   <darktable:history>
    <rdf:Seq>
{rows}
    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
''')
    return path


def export(cli, name, items, opencl, depth="ramp.pfm"):
    out = os.path.join(WORK, name + ".tif")
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ)
    env.pop("DT_DEPTHFOCUS_DEPTH", None)
    if depth:
        env["DT_DEPTHFOCUS_DEPTH"] = os.path.join(WORK, depth)
    cfg = os.path.join(WORK, "cfg-" + name)
    r = subprocess.run(
        [cli, os.path.join(WORK, "in.tif"), write_xmp(name, items), out,
         "--icc-type", "LIN_REC709", "--apply-custom-presets", "false", "--core",
         "--configdir", cfg, "--cachedir", cfg, "--library", ":memory:",
         "--conf", "plugins/imageio/format/tiff/bpp=32",
         "--conf", "plugins/imageio/format/tiff/compress=0",
         "--conf", "plugins/darkroom/workflow=none", "-d", "pipe"]
        + ([] if opencl else ["--disable-opencl"]),
        env=env, capture_output=True, text=True)
    with open(os.path.join(WORK, name + ".log"), "w") as f:
        f.write(r.stdout + r.stderr)
    if not os.path.exists(out):
        sys.exit(f"{name}: no output, see {WORK}/{name}.log")
    return tifffile.imread(out)[..., :3].astype(np.float64)


def write_inputs():
    os.makedirs(WORK, exist_ok=True)
    tifffile.imwrite(os.path.join(WORK, "in.tif"),
                     np.broadcast_to(np.float32(COLOR), (H, W, 3)).copy(), photometric="rgb")
    # depth grows from left to right, evenly in 1/z, as the module interpolates
    u = (np.arange(W) + 0.5) / W
    z = np.broadcast_to(1.0 / (1 / Z0 + (1 / Z1 - 1 / Z0) * u), (H, W)).astype("<f4")
    with open(os.path.join(WORK, "ramp.pfm"), "wb") as f:
        f.write(b"Pf\n%d %d\n-1.0\n" % (W, H) + z[::-1].tobytes())
    return z.astype(np.float64)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", default=os.path.join(HERE, "work", "install", "bin", "darktable-cli"))
    ap.add_argument("--opencl", action="store_true")
    a = ap.parse_args()
    z = write_inputs()

    # name, history, reference with the consumer unmasked, reference without it, expected mask
    mono_all, off = [monochrome(blend(""))], []
    cases = [
        ("focus_range", [depthfocus(1, 0, 3, 0.5), monochrome(blend("depthfocus", 1))],
         mono_all, 1 - smoothstep(2.75, 3.25, z)),
        ("focus_off", [depthfocus(0), monochrome(blend("depthfocus", 1))], mono_all, 0 * z),
    ]
    jobs = {"ref_off": off, "ref_mono": mono_all}
    jobs.update({n: h for n, h, _, _ in cases})
    with ThreadPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(lambda n: export(a.cli, n, jobs[n], a.opencl), jobs)))

    fail = 0
    for name, _, full, want in cases:
        base, top = res["ref_off"], res["ref_mono"]
        step = (top - base)[H // 2, W // 2]
        c = int(np.argmax(np.abs(step)))
        got = (res[name] - base)[..., c] / step[c]
        err = np.abs(got - want).max()
        ok = err < 0.01
        fail += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: max error {err:.4f}, mask {got.min():.3f}..{got.max():.3f}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
