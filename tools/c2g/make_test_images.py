#!/usr/bin/env python3
"""Generate synthetic test images for the c2g methods.

Every image is written in three encodings:
  <name>_lin.tif     float32, linear Rec.709/sRGB primaries (input for c2g_cli, gegl, darktable)
  <name>_srgb16.tif  uint16, sRGB transfer
  <name>_srgb8.png   uint8, sRGB transfer (input for cv2.decolor)

Images:
  isoluminant  pairs of colours at equal CIE L* (plain luminance renders them flat)
  hue_sweep    hue circle at constant L*, chroma growing from 0 (top) to max (bottom)
  ishihara     Ishihara-like dot pattern: figure and ground differ in hue only
  smooth       smooth bilinear colour gradient (banding / halo check)
  gray_ramp    neutral ramp linear in L* (every method should leave it unchanged)
  uniform      one flat colour (must stay uniform)

Usage: make_test_images.py [outdir]   (default: tools/c2g/out/synth)
"""
import os
import sys

import numpy as np
import tifffile
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2g_ref as ref  # noqa: E402

L_ISO = 60.0


def _pair_chroma(h1, h2, L=L_ISO):
    return 0.95 * min(ref.max_chroma(L, h1), ref.max_chroma(L, h2))


def isoluminant():
    pairs = [(30.0, 150.0),   # red / green
             (285.0, 65.0),   # blue / orange
             (340.0, 200.0),  # magenta / teal
             (95.0, 300.0)]   # yellow / violet
    rows, blocks, bs = len(pairs), 10, 32
    lab = np.zeros((rows * 64, blocks * bs, 3))
    for r, (h1, h2) in enumerate(pairs):
        C = _pair_chroma(h1, h2)
        for b in range(blocks):
            h = h1 if b % 2 == 0 else h2
            lab[r * 64:(r + 1) * 64, b * bs:(b + 1) * bs] = ref.lch_to_lab(L_ISO, C, h)
    return ref.lab_to_linear_srgb(lab)


def hue_sweep(w=360, h=128):
    hues = np.arange(w) * 360.0 / w
    Cmax = 0.95 * min(ref.max_chroma(L_ISO, hh) for hh in hues[::4])
    C = np.linspace(0.0, Cmax, h)[:, None]
    lab = ref.lch_to_lab(np.full((h, w), L_ISO), np.broadcast_to(C, (h, w)), hues[None, :])
    return ref.lab_to_linear_srgb(lab)


def _ishihara_dots(shape, seed=1234):
    """Deterministic list of (cy, cx, r, is_figure, lstar)."""
    rng = np.random.default_rng(seed)
    hh, ww = shape
    cy0, cx0 = hh / 2, ww / 2
    dots = []
    occ = np.zeros(shape, bool)
    yy, xx = np.mgrid[0:hh, 0:ww]
    for _ in range(20000):
        r = rng.uniform(3.0, 7.0)
        cy, cx = rng.uniform(r, hh - r), rng.uniform(r, ww - r)
        y0, y1 = int(max(cy - r - 1, 0)), int(min(cy + r + 2, hh))
        x0, x1 = int(max(cx - r - 1, 0)), int(min(cx + r + 2, ww))
        d = (yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2 <= (r + 1) ** 2
        if np.any(occ[y0:y1, x0:x1] & d):
            continue
        occ[y0:y1, x0:x1] |= d
        # figure: a thick ring with a vertical bar (a stylised "0|")
        rad = np.hypot(cy - cy0, cx - cx0)
        is_fig = (0.22 * hh < rad < 0.36 * hh) or (abs(cx - cx0) < 0.06 * ww and abs(cy - cy0) < 0.36 * hh)
        lstar = rng.choice([55.0, 60.0, 65.0])
        dots.append((cy, cx, r, is_fig, lstar))
    return dots


def ishihara_masks(shape):
    hh, ww = shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    fig = np.zeros(shape, bool)
    gnd = np.zeros(shape, bool)
    for cy, cx, r, is_fig, _ in _ishihara_dots(shape):
        d = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        (fig if is_fig else gnd)[d] = True
    return fig, gnd


def ishihara(size=256):
    shape = (size, size)
    yy, xx = np.mgrid[0:size, 0:size]
    lab = np.zeros(shape + (3,))
    lab[..., 0] = 85.0  # neutral paper
    h_fig, h_gnd = 40.0, 140.0
    C = 0.9 * min(min(ref.max_chroma(L, h_fig), ref.max_chroma(L, h_gnd)) for L in (55.0, 60.0, 65.0))
    for cy, cx, r, is_fig, lstar in _ishihara_dots(shape):
        d = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        lab[d] = ref.lch_to_lab(lstar, C, h_fig if is_fig else h_gnd)
    return ref.lab_to_linear_srgb(lab)


def smooth(size=256):
    corners = np.array([[0.05, 0.10, 0.60],   # top-left: blue
                        [0.80, 0.70, 0.05],   # top-right: yellow
                        [0.60, 0.05, 0.10],   # bottom-left: red
                        [0.10, 0.50, 0.30]])  # bottom-right: green
    t = np.linspace(0.0, 1.0, size)
    u, v = np.meshgrid(t, t)
    w = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], axis=-1)
    return w @ corners


def gray_ramp(w=512, h=64):
    L = np.linspace(0.0, 100.0, w)
    y = ref.y_from_lstar(L)
    return np.broadcast_to(y[None, :, None], (h, w, 3)).copy()


def uniform(size=64):
    return np.broadcast_to(np.array([0.6, 0.3, 0.1]), (size, size, 3)).copy()


IMAGES = {
    "isoluminant": isoluminant,
    "hue_sweep": hue_sweep,
    "ishihara": ishihara,
    "smooth": smooth,
    "gray_ramp": gray_ramp,
    "uniform": uniform,
}


def write_all_formats(lin, outdir, name):
    lin = np.clip(lin, 0.0, 1.0)
    paths = {
        "lin": os.path.join(outdir, f"{name}_lin.tif"),
        "srgb16": os.path.join(outdir, f"{name}_srgb16.tif"),
        "srgb8": os.path.join(outdir, f"{name}_srgb8.png"),
    }
    enc = ref.srgb_oetf(lin)
    tifffile.imwrite(paths["lin"], lin.astype(np.float32), photometric="rgb")
    tifffile.imwrite(paths["srgb16"], np.round(enc * 65535).astype(np.uint16), photometric="rgb")
    Image.fromarray(np.round(enc * 255).astype(np.uint8)).save(paths["srgb8"])
    return paths


def generate(outdir):
    os.makedirs(outdir, exist_ok=True)
    return {name: write_all_formats(fn(), outdir, name) for name, fn in IMAGES.items()}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "synth")
    for name, p in generate(out).items():
        print(name, p["lin"])
