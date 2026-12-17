#!/usr/bin/env python
"""Synthetic renderer tests (section 6.1 of the specification).

    test_render.py [--cli PATH]      writes report/render/index.html

  the CLI defaults to work/bin/depthfocus_cli (build line in depthfocus_cli.c)

Scenes are generated with known depth (bypassing the depth model), rendered
with depthfocus_cli and measured:

  planes   point lights on fronto-parallel planes at 1..16 m: rendered disc
           diameter (from the second moment, d = 4 sqrt(var) for a uniform
           disc) vs the circle-of-confusion formula, ellipses and circles
  ground   checkerboard ground plane: forward tilt from a 3-point solve must
           keep the whole ground sharp; untilted only a band is sharp
  halo     red foreground object over a textured green/blue background,
           focus on either: red outside the silhouette (halo) and dark or
           bright fringes along the edge
  ramp     depth ramp 1..30 m: a uniform colour must come out unchanged
           (no fringes at layer boundaries) and a textured ramp must not
           depend on the number of layers (no banding)
"""

import argparse
import html
import json
import math
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from depth_infer import read_pfm, write_pfm  # noqa: E402

WORK = os.path.join(HERE, "work", "synthetic")
OUT = os.path.join(HERE, "report", "render")
W, H = 1800, 1200
SENSOR_MM, FOCAL_MM = 35.9, 50.0
FPX = FOCAL_MM / SENSOR_MM * W


def save_scene(name, rgb, depth):
    tifffile.imwrite(os.path.join(WORK, name + ".tif"), rgb.astype(np.float32), photometric="rgb")
    write_pfm(os.path.join(WORK, name + ".depth.pfm"), depth.astype(np.float32))


def render(cli, name, out, **kw):
    args = [cli, "render", "--image", os.path.join(WORK, name + ".tif"),
            "--depth", os.path.join(WORK, name + ".depth.pfm"), "--fpx", str(FPX),
            "--focal-mm", str(FOCAL_MM), "--sensor-mm", str(SENSOR_MM), "--edge-refine", "0",
            "--out", os.path.join(WORK, out + ".tif")]
    for k, v in kw.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    t0 = time.perf_counter()
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return tifffile.imread(os.path.join(WORK, out + ".tif")), time.perf_counter() - t0, r.stdout.strip()


def coc_px(z, focus, N, scale=1.0):
    f = FOCAL_MM * 1e-3
    A = f / N
    return A * abs(z - focus) / z * f / (focus - f) * (W / (SENSOR_MM * 1e-3)) * scale


def to_png(img, path, exposure=1.0):
    v = np.clip(img[..., :3] * exposure, 0, None)
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    cv2.imwrite(path, cv2.cvtColor(np.uint8(np.clip(v, 0, 1) * 255 + 0.5), cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------- scenes


def scene_planes():
    """dots on a dark background, columns of dots at increasing depth"""
    rgb = np.full((H, W, 3), 0.002, np.float32)
    depth = np.ones((H, W), np.float32)
    zs = [1.0, 2.0, 4.0, 8.0, 16.0]
    cols = np.array_split(np.arange(W), len(zs))
    dots = []
    for z, c in zip(zs, cols):
        depth[:, c] = z
        xc = int(c.mean())
        for yc in (300, 600, 900):
            rgb[yc - 1:yc + 2, xc - 1:xc + 2] = 1.0     # 3x3 px light
            dots.append((z, xc, yc))
    return rgb, depth, dots


def scene_ground(h=1.5):
    ss = 3
    ys, xs = np.mgrid[0:H * ss, 0:W * ss] / ss + 0.5 / ss
    cy, cx = H / 2, W / 2
    below = ys > cy + 1e-6
    z = np.where(below, h * FPX / np.maximum(ys - cy, 1e-6), 1000.0)
    X = (xs - cx) * z / FPX
    checker = ((np.floor(X / 0.5) + np.floor(z / 0.5)) % 2).astype(np.float32)
    g = np.where(below, 0.05 + 0.6 * checker, 0.0)
    sky = 0.3 + 0.4 * (1 - ys / H)
    rgb = np.stack([np.where(below, g, sky * 0.6), np.where(below, g, sky * 0.8), np.where(below, g, sky)], -1)
    rgb = rgb.reshape(H, ss, W, ss, 3).mean((1, 3)).astype(np.float32)
    depth = z.reshape(H, ss, W, ss).mean((1, 3)).astype(np.float32)
    return rgb, depth


def scene_halo():
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 2.0)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    rgb = np.stack([np.zeros_like(tex), 0.1 + 0.5 * tex, 0.4 * (1 - tex) + 0.1], -1)
    depth = np.full((H, W), 10.0, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    fg = ((xx - 700) ** 2 + (yy - 600) ** 2 < 260 ** 2) | ((abs(xx - 1150) < 90) & (abs(yy - 600) < 380))
    stripes = 0.5 + 0.5 * ((xx // 12) % 2)
    rgb[fg] = np.stack([0.8 * stripes, 0.02 * stripes, 0.02 * stripes], -1)[fg]
    depth[fg] = 2.0
    return rgb.astype(np.float32), depth, fg


def scene_ramp(textured):
    xs = np.arange(W)
    inv = 1 / 1.0 + (1 / 30.0 - 1 / 1.0) * xs / (W - 1)      # 1 m on the left, 30 m on the right
    depth = np.tile((1 / inv).astype(np.float32), (H, 1))
    if textured:
        rng = np.random.default_rng(2)
        tex = rng.random((H, W)).astype(np.float32)
        rgb = np.stack([0.2 + 0.6 * tex] * 3, -1)
    else:
        rgb = np.empty((H, W, 3), np.float32)
        rgb[:] = (0.35, 0.5, 0.2)
    return rgb.astype(np.float32), depth


# ---------------------------------------------------------------- tests


def exact_dot(d, r, ss=32):
    """reference: a uniform disc of diameter d integrated exactly over each
    pixel (supersampled), convolved with the 3x3 px source, same window as
    measure_dot; the second-moment estimator is biased by pixel sampling
    (about 1 % at 5 px), so both are measured the same way"""
    n = 2 * r + 1
    g = (np.arange(n * ss) + 0.5) / ss - (r + 0.5)
    X, Y = np.meshgrid(g, g)
    disc = (X ** 2 + Y ** 2 <= (d / 2) ** 2).reshape(n, ss, n, ss).mean((1, 3))
    return cv2.filter2D(disc, -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT)


def second_moment_diameter(p):
    r = p.shape[0] // 2
    ys, xs = np.mgrid[-r:r + 1, -r:r + 1]
    m = p.sum()
    mx, my = (p * xs).sum() / m, (p * ys).sum() / m
    var = 0.5 * ((p * (xs - mx) ** 2).sum() + (p * (ys - my) ** 2).sum()) / m
    return 4 * math.sqrt(max(var - 9 / 12, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default=os.path.join(HERE, "work", "bin", "depthfocus_cli"))
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    results, html_parts = {}, []

    def section(title, text=""):
        html_parts.append(f"<h2>{html.escape(title)}</h2>" + (f"<p>{text}</p>" if text else ""))

    def img_tag(path, label):
        html_parts.append(f"<div class=cell><img src='{os.path.basename(path)}'><br>{html.escape(label)}</div>")

    # ---- planes
    rgb, depth, dots = scene_planes()
    save_scene("planes", rgb, depth)
    section("fronto-parallel planes: blur diameter vs formula",
            "Point lights (3x3 px) on planes at 1-16 m, f/2, focus 3 m. Diameter from the second moment, "
            "compared with an exact pixel-integrated disc of the formula's diameter measured the same way.")
    rows = []
    for ell in (1, 0):
        out, dt, _ = render(a.cli, "planes", f"planes_e{ell}", fnumber=2, focus=3, layers=12, ellipses=ell,
                            max_blur=0.2)
        for z, xc, yc in dots:
            if yc != 600:
                continue
            ref = coc_px(z, 3.0, 2)
            r_ = int(ref) + 6
            meas = second_moment_diameter(np.clip(out[yc - r_:yc + r_ + 1, xc - r_:xc + r_ + 1, 1] - 0.002, 0, None))
            exact = second_moment_diameter(exact_dot(ref, r_))
            rows.append((ell, z, ref, meas, exact, meas / exact - 1))
        to_png(out, os.path.join(OUT, f"planes_e{ell}.png"), exposure=40)
    results["planes_max_rel_err"] = max(abs(r[5]) for r in rows)
    html_parts.append("<table><tr><th>kernel<th>depth m<th>formula px<th>rendered, measured px"
                      "<th>exact disc, measured px<th>rel. error")
    for ell, z, ref, meas, exact, e in rows:
        html_parts.append(f"<tr><td>{'ellipse' if ell else 'circle'}<td>{z:g}<td>{ref:.2f}<td>{meas:.3f}"
                          f"<td>{exact:.3f}<td>{100 * e:+.2f} %")
    html_parts.append("</table>")
    img_tag(os.path.join(OUT, "planes_e1.png"), "planes, rendered (exposure x40)")

    # ---- ground
    rgb, depth = scene_ground()
    save_scene("ground", rgb, depth)
    # three ground points, full-image pixels
    pts = [300, 1000, 1500, 1000, 900, 700]
    r = subprocess.run([a.cli, "solve3", "--depth", os.path.join(WORK, "ground.depth.pfm"), "--size", str(W), str(H),
                        "--fpx", str(FPX), "--focal-mm", str(FOCAL_MM), "--sensor-mm", str(SENSOR_MM),
                        "--points", *map(str, pts)], capture_output=True, text=True)
    m = re.search(r"1/s_f (-?[\d.e+-]+)\), tilt (-?[\d.]+) deg, swing (-?[\d.]+)", r.stdout)
    inv, tilt, swing = float(m.group(1)), float(m.group(2)), float(m.group(3))
    sharp, _, _ = render(a.cli, "ground", "ground_tilt", fnumber=2, focus_inv=inv, tilt=tilt, swing=swing,
                         layers=12, out_blur=os.path.join(WORK, "ground_tilt.blur.pfm"))
    # the nearest visible ground is 1.5 m * f_px / (H/2) = 6.3 m away
    flat, _, _ = render(a.cli, "ground", "ground_untilted", fnumber=2, focus=10, layers=12,
                        out_blur=os.path.join(WORK, "ground_untilted.blur.pfm"))
    btilt = np.abs(read_pfm(os.path.join(WORK, "ground_tilt.blur.pfm")))
    bflat = np.abs(read_pfm(os.path.join(WORK, "ground_untilted.blur.pfm")))
    gmask = depth < 999
    # sharpness: compare to the input (identity where the blur is 0)
    rmse_tilt = float(np.sqrt(np.mean((sharp[..., :3] - rgb)[gmask] ** 2)))
    results["ground"] = {"tilt_deg": tilt, "swing_deg": swing, "inv_focus": inv, "max_blur_px_ground_tilted":
                         float(btilt[gmask].max()), "rmse_vs_input_ground_tilted": rmse_tilt,
                         "share_ground_below_1px_untilted": float((bflat[gmask] < 1).mean())}
    section("tilted ground plane",
            f"Camera 1.5 m above a checkerboard ground. 3-point solve: tilt {tilt:.3f} deg, swing {swing:.3f} deg, "
            f"1/s_f {inv:.4f}. Tilted: max blur on the ground {btilt[gmask].max():.2e} px, RMSE vs input "
            f"{rmse_tilt:.2e}. Untilted f/2 at 10 m: {100 * (bflat[gmask] < 1).mean():.1f} % of the ground below 1 px.")
    to_png(rgb, os.path.join(OUT, "ground_input.png"))
    to_png(sharp, os.path.join(OUT, "ground_tilt.png"))
    to_png(flat, os.path.join(OUT, "ground_untilted.png"))
    for p, lab in (("ground_input.png", "input"), ("ground_tilt.png", "tilt from 3 points, f/2"),
                   ("ground_untilted.png", "untilted, f/2 at 10 m")):
        img_tag(os.path.join(OUT, p), lab)

    # ---- halo
    rgb, depth, fg = scene_halo()
    save_scene("halo", rgb, depth)
    section("foreground edges: halos and fringes",
            "Red striped foreground at 2 m over a green/blue texture at 10 m, f/2. "
            "halo = mean red in a 4-12 px ring outside the silhouette, relative to the foreground's red; "
            "brightness = mean green+blue in that ring relative to the background far from the object. "
            "With the focus on the background the blurred foreground correctly spreads into the ring; there "
            "the radial luminance profile across the disc edge (left half) must stay between the foreground "
            "and background levels: a dark or bright fringe would leave that range.")
    yy, xx = np.mgrid[0:H, 0:W]
    rad = np.hypot(xx - 700, yy - 600)
    left = (xx < 700 - 10) & (abs(yy - 600) < 200)
    ring = cv2.dilate(fg.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & ~cv2.dilate(
        fg.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    far_bg = ~cv2.dilate(fg.astype(np.uint8), np.ones((301, 301), np.uint8)).astype(bool)
    for focus, lab in ((2.0, "focus on foreground"), (10.0, "focus on background")):
        out, dt, _ = render(a.cli, "halo", f"halo_f{int(focus)}", fnumber=2, focus=focus, layers=12)
        red = float(out[..., 0][ring].mean() / rgb[..., 0][fg].mean())
        gb_ring = float((out[..., 1] + out[..., 2])[ring].mean())
        gb_far = float((out[..., 1] + out[..., 2])[far_bg].mean())
        results[f"halo_focus_{int(focus)}m"] = {"red_in_ring": red, "gb_ring_over_far": gb_ring / gb_far,
                                               "time_s": dt}
        lum_out = out[..., 0]
        bins = np.arange(200, 330, 2)
        prof = np.array([lum_out[left & (rad >= r0) & (rad < r0 + 2)].mean() for r0 in bins])
        fg_level, bg_level = prof[:5].mean(), prof[-5:].mean()
        lo_, hi_ = min(fg_level, bg_level), max(fg_level, bg_level)
        over = float(max(0.0, prof.max() - hi_, lo_ - prof.min()) / (hi_ - lo_))
        results[f"halo_focus_{int(focus)}m"]["edge_profile_excursion"] = over
        html_parts.append(f"<p>{lab}: red in ring {100 * red:.2f} %, background brightness in ring / far "
                          f"{gb_ring / gb_far:.3f}, edge profile outside the [background, foreground] range by "
                          f"{100 * over:.2f} % of the step</p>")
        to_png(out, os.path.join(OUT, f"halo_f{int(focus)}.png"))
        crop = out[350:850, 340:840]
        to_png(cv2.resize(crop, (1000, 1000), interpolation=cv2.INTER_NEAREST), os.path.join(OUT, f"halo_f{int(focus)}_crop.png"))
        img_tag(os.path.join(OUT, f"halo_f{int(focus)}.png"), lab)
        img_tag(os.path.join(OUT, f"halo_f{int(focus)}_crop.png"), lab + ", edge crop 2x")

    # ---- ramp
    section("depth ramp: fringes and banding", "Depth 1-30 m from left to right (linear in 1/z), f/2, focus 4 m.")
    rgb, depth = scene_ramp(False)
    save_scene("ramp_flat", rgb, depth)
    out, _, _ = render(a.cli, "ramp_flat", "ramp_flat", fnumber=2, focus=4, layers=12)
    inner = (slice(200, H - 200), slice(200, W - 200))
    dev = float(np.abs(out[inner][..., :3] / rgb[inner] - 1).max())
    results["ramp_uniform_max_rel_dev"] = dev
    html_parts.append(f"<p>uniform colour: max relative deviation from the input {dev:.2e} (inner area)</p>")
    rgb, depth = scene_ramp(True)
    save_scene("ramp_tex", rgb, depth)
    outs = {}
    for K in (4, 12, 32):
        outs[K], dt, _ = render(a.cli, "ramp_tex", f"ramp_tex_{K}", fnumber=2, focus=4, layers=K)
        results[f"ramp_time_{K}_layers_s"] = dt
    # banding: column profile of local contrast should be smooth; compare layer counts
    def contrast_profile(img):
        g = img[..., 1]
        hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
        return np.sqrt((hp[200:H - 200] ** 2).mean(0))
    prof = {K: contrast_profile(outs[K]) for K in outs}
    d4 = float(np.abs(outs[4][inner] - outs[32][inner]).max())
    d12 = float(np.abs(outs[12][inner] - outs[32][inner]).max())
    # banding would show as layer-count dependent wiggles of the profile
    def dev(K):
        return float(np.abs(prof[K] - prof[32]).max() / prof[32].mean())
    results["ramp_max_abs_diff_4_vs_32_layers"] = d4
    results["ramp_max_abs_diff_12_vs_32_layers"] = d12
    results["ramp_contrast_profile_dev_vs_32_layers"] = {K: dev(K) for K in (4, 12)}
    html_parts.append(f"<p>textured ramp: max |4 layers - 32 layers| {d4:.2e}, max |12 - 32| {d12:.2e} "
                      f"(values 0.2-0.8); local-contrast profile deviation from 32 layers (relative to its "
                      f"mean): 4 layers {dev(4):.2e}, 12 layers {dev(12):.2e}</p>")
    # profile plot
    plot = np.full((300, W, 3), 255, np.uint8)
    pm = max(p.max() for p in prof.values())
    for K, color in ((4, (0, 0, 255)), (12, (0, 160, 0)), (32, (255, 0, 0))):
        pts_ = np.stack([np.arange(len(prof[K])) + 200, 290 - prof[K] / pm * 280], -1).astype(np.int32)
        cv2.polylines(plot, [pts_], False, color, 1)
    cv2.putText(plot, "local contrast vs column: 4 (red), 12 (green), 32 (blue) layers", (10, 20), 0, 0.6, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(OUT, "ramp_profile.png"), plot)
    to_png(outs[12], os.path.join(OUT, "ramp_tex_12.png"))
    img_tag(os.path.join(OUT, "ramp_tex_12.png"), "textured ramp, 12 layers")
    img_tag(os.path.join(OUT, "ramp_profile.png"), "local contrast profiles")

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    page = ["<!doctype html><meta charset=utf-8><title>depthfocus renderer tests</title>",
            "<style>body{font-family:sans-serif;margin:1em}img{max-width:600px}table{border-collapse:collapse}"
            "td,th{border:1px solid #bbb;padding:2px 6px;text-align:right}.cell{display:inline-block;margin:3px;"
            "font-size:12px;vertical-align:top}</style><h1>depthfocus renderer tests</h1>",
            "<pre>" + html.escape(json.dumps(results, indent=1)) + "</pre>"] + html_parts
    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write("\n".join(page))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
