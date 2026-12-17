#!/usr/bin/env python
"""Depth model comparison report (test 6, depth-map part, and test 7 numbers).

    compare_depth.py            reads work/depth, writes report/depth/index.html

Sections: false-colour depth maps side by side, focal length vs EXIF, time
and memory, quantised vs fp32 differences, the z-depth vs ray-distance test
for Depth Pro, and plane fits of floors and walls.
"""

import glob
import html
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from depth_infer import read_pfm  # noqa: E402

DEPTH = os.path.join(HERE, "work", "depth")
SRGB = os.path.join(HERE, "work", "srgb")
OUT = os.path.join(HERE, "report", "depth")

SHOW = ["depthpro-fp32-cuda", "depthpro-fp32-exifK-cuda", "unidepth-s-fp32-cuda", "unidepth-b-fp32-cuda", "unidepth-l-fp32-cuda",
        "unidepth-l-fp32-exifK-cuda"]
REF_Z = "unidepth-l-fp32-cuda"      # z-depth by construction (model_meta.json)

# planar regions, as (x0, x1, y0, y1) fractions of the image; chosen by eye
# on the previews and drawn into regions_<image>.png for checking
PLANES = {
    "DSC00057": {"floor": [(0.02, 0.98, 0.80, 0.99), (0.60, 0.98, 0.70, 0.80), (0.02, 0.30, 0.70, 0.80)],
                 "wall": [(0.00, 0.20, 0.25, 0.60), (0.74, 0.95, 0.25, 0.60),
                          (0.02, 0.35, 0.05, 0.20), (0.58, 0.98, 0.05, 0.20)]},
    "DSCF5411": {"floor": [(0.02, 0.98, 0.88, 0.99), (0.02, 0.25, 0.72, 0.88), (0.65, 0.90, 0.78, 0.88)]},
    "DSC00217": {"ground": [(0.02, 0.20, 0.68, 0.99), (0.25, 0.68, 0.92, 0.99)]},
    "PXL_20260113_013142666": {"floor": [(0.02, 0.28, 0.86, 0.99), (0.62, 0.85, 0.83, 0.99)],
                               "wall": [(0.03, 0.20, 0.05, 0.35)]},
}


def load_runs():
    runs = {}
    for j in sorted(glob.glob(os.path.join(DEPTH, "*.json"))):
        base = j[:-5]
        name, tag = os.path.basename(base).split(".", 1)
        with open(j) as f:
            info = json.load(f)
        runs.setdefault(name, {})[tag] = {"info": info, "depth": base + ".pfm", "conf": base + ".conf.pfm"}
    return runs


def turbo_log(d, lo, hi):
    t = (np.log(np.clip(d, lo, hi)) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return cv2.applyColorMap(np.uint8(np.round(255 * (1 - t))), cv2.COLORMAP_TURBO)


def legend(lo, hi, width, height=46):
    bar = np.linspace(0, 1, width)[None, :].repeat(18, 0)
    img = np.full((height, width, 3), 255, np.uint8)
    img[:18] = cv2.applyColorMap(np.uint8(np.round(255 * (1 - bar))), cv2.COLORMAP_TURBO)
    ticks = [v for v in (0.3, 0.5, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000) if lo <= v <= hi]
    for v in ticks:
        x = int((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (width - 1))
        cv2.line(img, (x, 14), (x, 24), (0, 0, 0), 1)
        cv2.putText(img, f"{v:g} m", (max(0, x - 14), 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def thumb(img, w=480):
    h = int(round(img.shape[0] * w / img.shape[1]))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def rect_mask(shape, rects):
    m = np.zeros(shape, bool)
    h, w = shape
    for x0, x1, y0, y1 in rects:
        m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    return m


def backproject(depth, f, ray_distance=False):
    """Pinhole, principal point at the grid centre, pixel centres at +0.5."""
    h, w = depth.shape
    u = (np.arange(w) + 0.5 - w / 2) / f
    v = (np.arange(h) + 0.5 - h / 2) / f
    U, V = np.meshgrid(u, v)
    P = np.stack([U, V, np.ones_like(U)], -1)
    if ray_distance:
        P /= np.linalg.norm(P, axis=-1, keepdims=True)
    return P * depth[..., None]


def fit_plane(P, trim=0.1, iters=3):
    """Least-squares plane, refitted twice without the worst `trim` share of
    points. Returns (unit normal, rms residual / median distance)."""
    X = P.reshape(-1, 3)
    keep = np.ones(len(X), bool)
    for _ in range(iters):
        c = X[keep].mean(0)
        _, _, vt = np.linalg.svd(X[keep] - c, full_matrices=False)
        n = vt[2]
        r = np.abs((X - c) @ n)
        keep = r <= np.quantile(r, 1 - trim)
    rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    return n, rms / float(np.median(np.linalg.norm(X[keep], axis=1)))


def angle_deg(a, b):
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = load_runs()
    names = sorted(runs)
    parts = ["<!doctype html><meta charset=utf-8><title>depth model comparison</title>",
             "<style>body{font-family:sans-serif;margin:1em}table{border-collapse:collapse;margin:.5em 0}"
             "td,th{border:1px solid #bbb;padding:2px 6px;text-align:right}th{background:#eee}"
             "td:first-child{text-align:left}img{margin:2px}.row{display:flex;flex-wrap:wrap}"
             ".cell{margin:3px;font-size:12px}</style>",
             "<h1>depth model comparison</h1>",
             "<p>Depth maps are z-depth on the 1536 px depth grid, false colour on a log scale shared by "
             "all models of one image. Confidence: UniDepth's error estimate mapped to (0, 1] "
             "(see depth_infer.py); white = 1.</p>"]

    # ---- maps ----------------------------------------------------------
    for name in names:
        r = runs[name]
        tags = [t for t in SHOW if t in r]
        if not tags:
            continue
        depths = {t: read_pfm(r[t]["depth"]) for t in tags}
        allv = np.concatenate([d.ravel() for d in depths.values()])
        lo, hi = float(np.percentile(allv, 0.5)), float(np.percentile(allv, 99.5))
        src = glob.glob(os.path.join(SRGB, name + ".*"))[0]
        rgb = cv2.imread(src, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_ANYDEPTH)
        if rgb.dtype == np.uint16:
            rgb = np.uint8(rgb // 257)
        th = thumb(rgb)
        cv2.imwrite(os.path.join(OUT, f"{name}_input.jpg"), th)
        parts.append(f"<h2>{html.escape(name)}</h2><div class=row>")
        parts.append(f"<div class=cell><img src='{name}_input.jpg'><br>input (sRGB)</div>")
        if name in PLANES:
            reg = th.copy()
            colors = [(0, 255, 255), (255, 0, 255), (0, 255, 0)]
            for k, (pname, rects) in enumerate(PLANES[name].items()):
                for x0, x1, y0, y1 in rects:
                    h, w = reg.shape[:2]
                    cv2.rectangle(reg, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), colors[k], 2)
            cv2.imwrite(os.path.join(OUT, f"{name}_regions.jpg"), reg)
            parts.append(f"<div class=cell><img src='{name}_regions.jpg'><br>plane regions: "
                         f"{', '.join(PLANES[name])}</div>")
        for t in tags:
            img = np.vstack([thumb(turbo_log(depths[t], lo, hi)), legend(lo, hi, 480)])
            cv2.imwrite(os.path.join(OUT, f"{name}_{t}.png"), img)
            f = r[t]["info"]["f_px"]
            parts.append(f"<div class=cell><img src='{name}_{t}.png'><br>{t}, f = {f:.0f} px</div>")
            if t.startswith("unidepth"):
                c = read_pfm(r[t]["conf"])
                cv2.imwrite(os.path.join(OUT, f"{name}_{t}_conf.png"), thumb(np.uint8(np.round(255 * c))))
                parts.append(f"<div class=cell><img src='{name}_{t}_conf.png'><br>{t} confidence</div>")
        parts.append("</div>")

    # ---- focal length --------------------------------------------------
    tags = [t for t in SHOW if any(t in runs[n] for n in names)]
    parts.append("<h2>focal length, full-image pixels (model estimate vs EXIF)</h2><table><tr><th>image"
                 "<th>EXIF" + "".join(f"<th>{t}" for t in tags))
    for name in names:
        ex = next((v["info"]["f_px_exif"] for v in runs[name].values() if v["info"]["f_px_exif"]), None)
        row = f"<tr><td>{name}<td>{ex:.0f}" if ex else f"<tr><td>{name}<td>-"
        for t in tags:
            if t in runs[name]:
                fm = runs[name][t]["info"]["f_px_model"]
                row += f"<td>{fm:.0f}" + (f" ({100 * (fm / ex - 1):+.1f} %)" if ex else "")
            else:
                row += "<td>-"
        parts.append(row)
    parts.append("</table><p>For the exifK run, the model is conditioned on the EXIF focal length; the "
                 "column shows the focal length it estimates nonetheless.</p>")

    # ---- time and memory -----------------------------------------------
    alltags = sorted({t for n in names for t in runs[n]})
    parts.append("<h2>time and memory per image</h2><table><tr><th>configuration<th>session load s"
                 "<th>first run s<th>warm run s (median)<th>peak RSS MB<th>images")
    for t in alltags:
        infos = [runs[n][t]["info"] for n in names if t in runs[n]]
        load = np.median([i["time_s"]["session_load"] for i in infos])
        first = np.median([i["time_s"]["first_run"] for i in infos])
        warm = [i["time_s"]["warm_median"] for i in infos if i["time_s"]["warm_median"]]
        rss = max(i["peak_rss_mb"] for i in infos)
        parts.append(f"<tr><td>{t}<td>{load:.1f}<td>{first:.2f}<td>{np.median(warm):.2f}" if warm else
                     f"<tr><td>{t}<td>{load:.1f}<td>{first:.2f}<td>-")
        parts.append(f"<td>{rss:.0f}<td>{len(infos)}")
    parts.append("</table><p>Medians over the images. CPU: Ryzen 7 5800X, 16 threads; GPU: RTX 3090. "
                 "Peak RSS is the host process; for CUDA runs the GPU memory is not included.</p>")

    # ---- quantisation --------------------------------------------------
    pairs = [("depthpro-fp16-cuda", "depthpro-fp32-cuda"), ("depthpro-q4-cuda", "depthpro-fp32-cuda"),
             ("unidepth-l-fp16-cpu", "unidepth-l-fp32-cpu"), ("unidepth-l-int8-cpu", "unidepth-l-fp32-cpu"),
             ("unidepth-l-fp32-cpu", "unidepth-l-fp32-cuda")]
    parts.append("<h2>reduced precision vs fp32 (and CPU vs CUDA)</h2><table><tr><th>pair<th>image"
                 "<th>mean |rel| depth diff<th>p99 |rel|<th>median ratio<th>f_px ratio")
    for a, b in pairs:
        for name in names:
            if a in runs[name] and b in runs[name]:
                da, db = read_pfm(runs[name][a]["depth"]), read_pfm(runs[name][b]["depth"])
                rel = np.abs(da - db) / db
                fr = runs[name][a]["info"]["f_px_model"] / runs[name][b]["info"]["f_px_model"]
                parts.append(f"<tr><td>{a} / {b}<td>{name}<td>{100 * rel.mean():.2f} %"
                             f"<td>{100 * np.percentile(rel, 99):.2f} %<td>{np.median(da / db):.4f}<td>{fr:.4f}")
    parts.append("</table>")

    # ---- z-depth vs ray distance ---------------------------------------
    parts.append("<h2>is Depth Pro's depth z-depth or distance along the ray?</h2>"
                 f"<p>Reference: {REF_Z} (z-depth by construction). For each pixel, sec θ is the "
                 "off-axis angle from the EXIF focal length. If a model returned ray distance, "
                 "log(D / D_ref) would grow as 1 · log sec θ; for z-depth the slope is 0. Slope fitted on "
                 "medians of 20 sec θ bins, pixels with reference confidence 1. Control: UniDepth-S vs L.</p>"
                 "<table><tr><th>model<th>image<th>max sec θ<th>slope b")
    for test in ["depthpro-fp32-cuda", "unidepth-s-fp32-cuda"]:
        for name in names:
            r = runs[name]
            if test not in r or REF_Z not in r or not r[REF_Z]["info"]["f_px_exif"]:
                continue
            d, dr = read_pfm(r[test]["depth"]), read_pfm(r[REF_Z]["depth"])
            conf = read_pfm(r[REF_Z]["conf"])
            info = r[REF_Z]["info"]
            f = info["f_px_exif"] * info["grid_wh"][0] / info["image_wh"][0]
            h, w = d.shape
            U, V = np.meshgrid((np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f)
            sec = np.sqrt(1 + U ** 2 + V ** 2)
            m = conf >= 0.999
            ls, lr = np.log(sec[m]), np.log(d[m] / dr[m])
            edges = np.quantile(ls, np.linspace(0, 1, 21))
            idx = np.clip(np.searchsorted(edges, ls, side="right") - 1, 0, 19)
            xs = np.array([np.median(ls[idx == k]) for k in range(20)])
            ys = np.array([np.median(lr[idx == k]) for k in range(20)])
            b = np.polyfit(xs, ys, 1)[0]
            parts.append(f"<tr><td>{test}<td>{name}<td>{sec.max():.3f}<td>{b:+.2f}")
    parts.append("</table>")

    # ---- planes --------------------------------------------------------
    parts.append("<h2>planarity of floors and walls</h2><p>Back-projection with each model's own focal "
                 "length (and for the first row also with the EXIF focal length). rms = RMS distance to "
                 "the fitted plane / median distance, after dropping the worst 10 % of points. For Depth Pro "
                 "the depth is also read as ray distance. floor-wall: angle between the fitted planes "
                 "(ideal 90°). camera height: distance of the floor/ground plane from the camera centre, a "
                 "check of the metric scale.</p><table><tr><th>image<th>model<th>focal<th>depth read as"
                 "<th>plane rms<th>floor-wall angle<th>camera height")
    for name in names:
        if name not in PLANES:
            continue
        r = runs[name]
        for t in SHOW:
            if t not in r:
                continue
            info = r[t]["info"]
            d = read_pfm(r[t]["depth"])
            gs = info["grid_wh"][0] / info["image_wh"][0]
            variants = [("model", info["f_px_model"] * gs, False)]
            if info["f_px_exif"]:
                variants.append(("EXIF", info["f_px_exif"] * gs, False))
            if t.startswith("depthpro"):
                variants += [(lbl, f, True) for lbl, f, _ in list(variants)]
            for flabel, f, ray in variants:
                P = backproject(d, f, ray)
                normals, cells, height = {}, [], "-"
                for pname, rects in PLANES[name].items():
                    X = P[rect_mask(d.shape, rects)]
                    n, rms = fit_plane(X)
                    normals[pname] = n
                    cells.append(f"{pname} {100 * rms:.2f} %")
                    if pname in ("floor", "ground"):
                        height = f"{abs(float(X.mean(0) @ n)):.2f} m"
                ang = (f"{angle_deg(normals['floor'], normals['wall']):.1f}°"
                       if "floor" in normals and "wall" in normals else "-")
                parts.append(f"<tr><td>{name}<td>{t}<td>{flabel} {f / gs:.0f}<td>{'ray' if ray else 'z'}"
                             f"<td>{'; '.join(cells)}<td>{ang}<td>{height}")
    parts.append("</table>")

    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write("\n".join(parts))
    print(os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
