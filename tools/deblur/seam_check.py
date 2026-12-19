#!/usr/bin/env python3
"""Check that tiling leaves no seams.

  seam_check.py IN.png [--crop X Y W H] [--tile 1024] [--overlap 128] [--out DIR]

The module tiles the image with the grid of restore_rgb.c
(_linear_tile_starts: tile T, overlap O, the last tile flush with the edge).
This runs test_deblur_task on a crop as one tile (the reference) and
tiled (--tile, default 1024) with the configured overlap (128) and with
overlap 0, where the tiles meet without blending. It reports the difference
to the reference near the tile edges and elsewhere; --out writes the
difference images, x20. A step measure on the residual of a whole result
(step at a grid line / step nearby) was tried and dropped: it scored the
overlap-0 control below 1, the model's edge errors being small next to the
pixel-to-pixel variation.

Environment: TEST_DEBLUR_TASK (default build-container/test_deblur_task),
DT_CONFIGDIR (default work/dt-config).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
HARNESS = Path(os.environ.get("TEST_DEBLUR_TASK", ROOT / "build-container/test_deblur_task"))
CONFIGDIR = Path(os.environ.get("DT_CONFIGDIR", HERE / "work/dt-config"))


def tile_starts(n, T, O):
    if n <= T:
        return [0]
    s = list(range(0, n - T, T - O))
    return s + [n - T]


def grid_lines(n, T, O):
    """positions where a tile's contribution starts or ends (0 < c < n)."""
    lines = set()
    for s in tile_starts(n, T, O):
        for c in (s, s + T):
            if 0 < c < n:
                lines.add(c)
    return sorted(lines)


def _run(src, W, H, T, O, td):
    dst = Path(td) / f"out_{T}_{O}.f32"
    p = subprocess.run([str(HARNESS), str(CONFIGDIR), str(src), str(W), str(H), str(dst), str(T), str(O)],
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stdout + p.stderr)
    return np.fromfile(dst, dtype=np.float32).reshape(H, W, 3)


def control(a):
    """tiled vs one tile over the whole crop: where do they differ?"""
    from PIL import Image
    im = np.asarray(Image.open(a.control).convert("RGB"), dtype=np.float32) / 255.0
    x, y, w, h = a.crop if a.crop else (0, 0, im.shape[1], im.shape[0])
    im = np.ascontiguousarray(im[y:y + h, x:x + w])
    H, W = im.shape[:2]
    T = a.tile
    res = {"input": Path(a.control).name, "crop": [x, y, W, H], "tile": T}
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.f32"
        im.tofile(src)
        ref = _run(src, W, H, max(W, H), 0, td)
        for O in (a.overlap, 0):
            out = _run(src, W, H, T, O, td)
            d = np.abs(out - ref).max(axis=2) * 255
            near = np.zeros((H, W), bool)
            for c in grid_lines(W, T, O):
                near[:, max(c - 4, 0):c + 4] = True
            for r in grid_lines(H, T, O):
                near[max(r - 4, 0):r + 4, :] = True
            res[f"overlap {O}"] = {
                "max_abs_255": round(float(d.max()), 3),
                "mean_abs_255": round(float(d.mean()), 4),
                "mean_abs_255_within_4px_of_tile_edges": round(float(d[near].mean()), 4),
                "mean_abs_255_elsewhere": round(float(d[~near].mean()), 4),
                "pixels_over_1_255": int((d > 1).sum()),
            }
            if a.out:
                Image.fromarray(np.clip(d * 20, 0, 255).astype(np.uint8)).save(
                    Path(a.out) / f"seam_diff_overlap{O}.png")
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("control", metavar="IN.png")
    ap.add_argument("--crop", type=int, nargs=4)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--out", help="directory for the difference images (x20)")
    control(ap.parse_args())


if __name__ == "__main__":
    main()
