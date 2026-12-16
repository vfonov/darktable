#!/usr/bin/env python3
"""Decolorization quality metrics of Lu, Xu and Jia, "Contrast Preserving
Decolorization with Perception-Based Quality Metrics", IJCV 110 (2014).

For a colour image I and gray result g (both converted to perceptual units:
CIELAB Delta E for colour, L* of g for gray) and pixel pairs (x, y):

  CCPR = #{(x,y) in Omega : |g_x - g_y| >= tau} / |Omega|,
         Omega = {(x,y) : delta(x,y) >= tau}             (contrast preserved)
  CCFR = 1 - #{(x,y) in Theta : delta(x,y) <= tau} / |Theta|,
         Theta = {(x,y) : |g_x - g_y| > tau}             (contrast not fabricated)
  E    = 2 CCPR CCFR / (CCPR + CCFR)

averaged over tau = 1..15. Empty Omega gives CCPR = 1, empty Theta gives
CCFR = 1 (nothing to preserve / nothing fabricated).

Pairs: the image is area-downsampled to at most `size` pixels on the long
side, then every pixel is paired with its right and lower neighbours and with
`random_per_pixel` random partners (fixed seed). The paper samples random
pairs too; the local pairs make the scores sensitive to edges.

usage: metrics.py color.tif gray.tif [...more gray.tif]
"""
import sys

import numpy as np

import c2g_ref as ref

TAUS = np.arange(1, 16, dtype=np.float64)


def _prepare(color_lin, gray_lin, size):
    h, w = color_lin.shape[:2]
    f = max(h, w) / size
    if f > 1:
        oh, ow = max(1, round(h / f)), max(1, round(w / f))
        Ay, Ax = ref.area_matrix(h, oh), ref.area_matrix(w, ow)
        color_lin = np.einsum("ij,jk...->ik...", Ay, np.einsum("ij,kj...->ki...", Ax, color_lin))
        gray_lin = Ay @ gray_lin @ Ax.T
    lab = ref.rgb_to_lab(np.clip(color_lin, 0, None))
    g = ref.lstar_from_y(np.clip(gray_lin, 0, None))
    return lab, g


def _pairs(h, w, random_per_pixel, seed):
    idx = np.arange(h * w).reshape(h, w)
    pa = [idx[:, :-1].ravel(), idx[:-1, :].ravel()]
    pb = [idx[:, 1:].ravel(), idx[1:, :].ravel()]
    rng = np.random.default_rng(seed)
    n = h * w
    for _ in range(random_per_pixel):
        a = np.arange(n)
        b = rng.integers(0, n, n)
        keep = a != b
        pa.append(a[keep])
        pb.append(b[keep])
    return np.concatenate(pa), np.concatenate(pb)


def scores(color_lin, gray_lin, size=256, random_per_pixel=4, seed=20140101):
    """color_lin: HxWx3 linear sRGB; gray_lin: HxW linear Y. Returns a dict."""
    lab, g = _prepare(np.asarray(color_lin, np.float64)[..., :3], np.asarray(gray_lin, np.float64), size)
    h, w = g.shape
    pa, pb = _pairs(h, w, random_per_pixel, seed)
    labf = lab.reshape(-1, 3)
    gf = g.ravel()
    delta = np.sqrt(((labf[pa] - labf[pb]) ** 2).sum(-1))
    dg = np.abs(gf[pa] - gf[pb])
    ccpr, ccfr = [], []
    for tau in TAUS:
        omega = delta >= tau
        ccpr.append((dg[omega] >= tau).mean() if omega.any() else 1.0)
        theta = dg > tau
        ccfr.append(1.0 - (delta[theta] <= tau).mean() if theta.any() else 1.0)
    ccpr, ccfr = float(np.mean(ccpr)), float(np.mean(ccfr))
    e = 0.0 if ccpr + ccfr == 0 else 2 * ccpr * ccfr / (ccpr + ccfr)
    return {"ccpr": ccpr, "ccfr": ccfr, "escore": float(e)}


def flat_noise(gray_lin, color_lin, thr=0.002, sigma=1.5):
    """Speckle measure: std of L*/100 minus its Gaussian blur (sigma px) over
    flat regions, where the colour image (sRGB-encoded, each channel blurred
    with sigma 2) has gradient magnitude, summed over channels, < thr; colour
    edges of equal luminance are not flat. Returns (noise, flat fraction)."""
    from scipy.ndimage import gaussian_filter
    enc = ref.srgb_oetf(np.clip(color_lin[..., :3], 0.0, None))
    g2 = 0.0
    for c in range(3):
        gy, gx = np.gradient(gaussian_filter(enc[..., c], 2.0))
        g2 = g2 + gx * gx + gy * gy
    mask = np.sqrt(g2) < thr
    L = ref.lstar_from_y(np.clip(gray_lin, 0.0, None)) / 100.0
    return float((L - gaussian_filter(L, sigma))[mask].std()), float(mask.mean())


def local_contrast(gray_lin, sigma=20.0):
    """std of L* minus its Gaussian blur (sigma px): local (retinex) contrast."""
    from scipy.ndimage import gaussian_filter
    L = ref.lstar_from_y(np.clip(gray_lin, 0.0, None))
    return float((L - gaussian_filter(L, sigma)).std())


def _read(path):
    import tifffile
    raw = tifffile.imread(path)
    if raw.dtype.kind in "ui":  # integer TIFFs are sRGB-encoded
        return ref.srgb_eotf(raw.astype(np.float64) / np.iinfo(raw.dtype).max)
    return raw.astype(np.float64)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    color = _read(argv[1])[..., :3]
    for p in argv[2:]:
        g = _read(p)
        g = g[..., 1] if g.ndim == 3 else g
        m = scores(color, g)
        print(f"{p}: CCPR {m['ccpr']:.4f}  CCFR {m['ccfr']:.4f}  E {m['escore']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
