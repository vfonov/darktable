#!/usr/bin/env python3
"""Export a uniform image with a module masked by a raster mask from depthfocus
or depthmask, and compare the mask read back from the export with the one computed from the depth.

    tools/depthfocus/test_mask.py [--cli PATH/darktable-cli] [--opencl]

The depth is a synthetic ramp given through DT_DEPTHFOCUS_DEPTH, so no model
is needed. Everything is written to tools/depthfocus/work/mask/.
"""
import argparse
import os
import re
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


def depthmask(near=0.0, near_fade=1.0, far=3.0, far_fade=1.0, refine=0.0, instance=0):
    return ("depthmask", 1, struct.pack("<6f", near, near_fade, far, far_fade, refine, 1.0),
            blend(), instance)


def exposure(b):
    return ("exposure", 6, struct.pack("<iffffi", 0, 0, 1.0, 50.0, -4.0, 0), b, 0)


def bloom(b):
    return ("bloom", 1, struct.pack("<3f", 20, 20, 25), b, 0)


def crop(left, top, right, bottom):
    return ("crop", 3, struct.pack("<4f2i", left, top, right, bottom, -1, -1), blend(), 0)


def rotation(degrees):
    # without automatic cropping
    return ("ashift", 5, struct.pack("<8f2i4f200fi8f", degrees, 0, 0, 0, 28, 1, 100, 1, 0, 0,
                                     0, 1, 0, 1, *([0.0] * 200), 0, *([0.0] * 8)), blend(), 0)


def order_list(table, edit):
    """an order list as sidecars store it, from a table in iop_order.c changed by edit()"""
    with open(os.path.join(HERE, "..", "..", "src", "common", "iop_order.c")) as f:
        body = re.search(table + r"\[\] = \{\n(.*?)\n\};", f.read(), re.S).group(1)
    ops = re.findall(r'^ *\{.*?"(\w+)", *0 *\}', body, re.M)
    return ",".join(edit([f"{op},0" for op in ops]))


def write_xmp(name, items, order):
    # order: 1 legacy, 5 the v5.0 order for non-raw images, or an order list
    order = (f'darktable:iop_order_version="0" darktable:iop_order_list="{order}"' if isinstance(order, str)
             else f'darktable:iop_order_version="{order}"')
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
   {order}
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


def export(cli, name, items, opencl, depth="ramp.pfm", order=5):
    out = os.path.join(WORK, name + ".tif")
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ)
    env.pop("DT_DEPTHFOCUS_DEPTH", None)
    if depth:
        env["DT_DEPTHFOCUS_DEPTH"] = os.path.join(WORK, depth)
    cfg = os.path.join(WORK, "cfg-" + name)
    r = subprocess.run(
        [cli, os.path.join(WORK, "in.tif"), write_xmp(name, items, order), out,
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


def distance_range(z, near, near_fade, far, far_fade):
    m = np.ones_like(z)
    if near > 0:
        m *= smoothstep(-0.5, 0.5, np.log2(z / near) / near_fade)
    if far < 1000:
        m *= 1 - smoothstep(-0.5, 0.5, np.log2(z / far) / far_fade)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", default=os.path.join(HERE, "work", "install", "bin", "darktable-cli"))
    ap.add_argument("--opencl", action="store_true")
    a = ap.parse_args()
    z = write_inputs()

    near_far = distance_range(z, 2, 1, 6, 1)
    mask = depthmask(2, 1, 6, 1)
    cut, tilt = crop(0.25, 0.1, 0.75, 0.8), rotation(10.0)
    focus = [depthfocus(0)]

    def second(ops):
        ops.insert(ops.index("depthmask,0") + 1, "depthmask,1")
        return ops

    # lists saved before the module existed
    def without(ops):
        return [op for op in ops if op != "depthmask,0"]

    two = order_list("v50_jpg_order", second)
    old, old_legacy = order_list("v50_jpg_order", without), order_list("legacy_order", without)
    # name, modules in both references, module with the mask, id of the mask,
    # masked module, expected mask over the image before the crop, export options
    cases = [
        ("focus_range", [], depthfocus(1, 0, 3, 0.5), 1, monochrome, 1 - smoothstep(2.75, 3.25, z), {}),
        ("focus_off", [], depthfocus(0), 1, monochrome, 0 * z, {}),
        ("mask_exposure", [], mask, 0, exposure, near_far, {}),
        ("mask_bloom", [], mask, 0, bloom, near_far, {}),
        ("mask_refined", [], depthmask(2, 1, 6, 1, 0.5), 0, exposure, near_far, {}),
        ("mask_infinity", [], depthmask(4, 2, 1000, 1), 0, exposure, distance_range(z, 4, 2, 1000, 1), {}),
        ("mask_no_depth", [], mask, 0, exposure, 0 * z, {"depth": None}),
        ("mask_instance", [depthmask(0, 1, 1.5, 1)], depthmask(2, 1, 6, 1, instance=1), 0, exposure, near_far, {"order": two}),
        ("mask_crop", [cut], mask, 0, exposure, near_far, {}),
        ("mask_crop_focus", focus + [cut], mask, 0, bloom, near_far, {}),
        ("mask_rotation", [tilt], mask, 0, exposure, near_far, {}),
        ("mask_legacy_order", [tilt], mask, 0, monochrome, near_far, {"order": 1}),
        ("mask_old_list", [tilt], mask, 0, exposure, near_far, {"order": old}),
        ("mask_old_legacy_list", [tilt], mask, 0, monochrome, near_far, {"order": old_legacy}),
    ]
    jobs = {}
    for name, common, source, mask_id, consumer, _, opt in cases:
        jobs[name + "_base"] = (common, opt)
        jobs[name + "_full"] = (common + [consumer(blend(""))], opt)
        jobs[name] = (common + [source, consumer(blend(source[0], mask_id, source[4]))], opt)
    with ThreadPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(lambda n: export(a.cli, n, jobs[n][0], a.opencl, **jobs[n][1]), jobs)))

    fail = 0
    for name, common, _, _, _, want, _ in cases:
        base, full, got = res[name + "_base"], res[name + "_full"], res[name]
        h, w = base.shape[:2]
        step = (full - base)[h // 2, w // 2]
        c = int(np.argmax(np.abs(step)))
        # the corners that a rotation leaves empty show no mask
        inside = np.abs((full - base)[..., c] - step[c]) < 1e-3 * abs(step[c])
        got = ((got - base)[..., c] / step[c])[inside]
        # the ramp covers the width before the crop
        left, right = (0.25, 0.75) if cut in common else (0.0, 1.0)
        x = (left + (np.arange(w) + 0.5) / w * (right - left)) * W - 0.5
        want = np.broadcast_to(np.interp(x, np.arange(W), want[0]), (h, w))[inside]
        err = np.abs(got - want).max()
        ok = err < 0.01 and inside.mean() > 0.5
        fail += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: max error {err:.4f}, mask {got.min():.3f}..{got.max():.3f}, "
              f"{w}x{h}, {inside.mean():.0%} compared")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
