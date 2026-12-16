#!/usr/bin/env python3
"""Contact sheets comparing colour-to-gray conversions.

For every input (the test raws and the synthetic images) this exports through
darktable-cli (throwaway configdir) and writes, under out/compare/:
  <image>/<column>.png     full-size 8-bit sRGB results
  <image>/sheet.png        contact sheet (4 columns)
  index.html               all sheets, CCPR/CCFR/E-score and timings

Columns:
  color        c2g disabled
  luminance    c2g strength 0 (Y of the working profile)
  monochrome   darktable's monochrome module, default parameters
  gegl         gegl:c2g on the exported colour image (radius scaled to it)
  stress       c2g STRESS (module defaults)
  stread       c2g STRESS-AD (module defaults); exported with OpenCL on the
               NVIDIA device (--stread-device), since its CPU path takes
               about 12 minutes on a 33 MP raw; GPU and CPU outputs agree
               within the itest_opencl tolerance
  cv2          cv2.decolor on the 8-bit sRGB colour export
  rtcpd, gcs   c2g global; weights estimated with c2g_cli on the colour
               export in darktable's working space (linear Rec.2020), which
               is what "estimate from image" does on the preview
  gradient     c2g gradient (module defaults)

Raws are exported at --width (default 1200) with --hq true, i.e. processed at
full resolution and downscaled at the end. Synthetic images are used at their
native size. Metrics are computed on the exported images (see metrics.py);
they do not replace looking at the pictures.
"""
import argparse
import html
import os
import re
import struct
import subprocess
import sys
import time

import numpy as np
import tifffile
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "itests"))

import c2g_ref as ref  # noqa: E402
import dtcli  # noqa: E402
import make_test_images as mti  # noqa: E402
import metrics  # noqa: E402
import xmp  # noqa: E402

CLI = os.path.join(HERE, "build", "c2g_cli")
COLUMNS = [
    ("color", "color"),
    ("luminance", "luminance (strength 0)"),
    ("monochrome", "darktable monochrome"),
    ("gegl", "GEGL c2g"),
    ("stress", "STRESS"),
    ("stread", "STRESS-AD"),
    ("cv2", "cv2.decolor"),
    ("rtcpd", "global Lu/Xu/Jia"),
    ("gcs", "global GcsDecolor"),
    ("gradient", "gradient (Farup)"),
]
MONOCHROME = ("monochrome", 2, struct.pack("<4f", 0.0, 0.0, 2.0, 0.0), True)
SYNTHETIC = ["isoluminant", "hue_sweep", "ishihara", "smooth", "gray_ramp"]
PERF_RE = r"took ([0-9.]+) secs .*processed `{}' on (\w+)"


def to_png(lin, path):
    enc = ref.srgb_oetf(np.clip(lin, 0.0, 1.0))
    Image.fromarray(np.round(enc * 255).astype(np.uint8)).save(path)


STREAD_DEVICE = {"opencl": True, "conf": ()}


def dt_export(src, entries, out, width, auto_presets, device=None):
    x = os.path.splitext(out)[0] + ".xmp"
    with open(x, "w") as f:
        f.write(xmp.xmp(entries, auto_presets_applied=auto_presets))
    t0 = time.time()
    dev = device or {"opencl": False, "conf": ()}
    img, log = dtcli.export(src, x, out, width=width, hq=True, debug=("perf",), opencl=dev["opencl"],
                            extra_conf=dev["conf"])
    total = time.time() - t0
    # time of the module under test (the last history entry)
    op_re = re.compile(PERF_RE.format(re.escape(entries[-1][0])))
    c2g = sum(float(m.group(1)) for m in op_re.finditer(log))
    return img[..., :3], total, c2g


def c2g_entry(enabled=True, **kw):
    return ("c2g", xmp.MODVERSION, xmp.params(**kw), enabled)


def estimate_weights(rec2020_tif, method, outdir):
    p = subprocess.run([CLI, "--method", method, "--rgb-space", "rec2020", rec2020_tif,
                        os.path.join(outdir, f"cli_{method}.tif")], capture_output=True, text=True, check=True)
    m = re.search(r"weights=([-0-9.]+),([-0-9.]+),([-0-9.]+)", p.stdout)
    return tuple(float(v) for v in m.groups())


def gegl_c2g(color_lin, radius, outdir):
    # GEGL's TIFF loader treats untagged float data as sRGB-encoded and the
    # saver writes Y sRGB-encoded: feed oetf(linear) and decode the result
    src = os.path.join(outdir, "gegl_in.tif")
    dst = os.path.join(outdir, "gegl_out.tif")
    tifffile.imwrite(src, ref.srgb_oetf(np.clip(color_lin, 0, None)).astype(np.float32))
    t0 = time.time()
    subprocess.run(["gegl", src, "-o", dst, "--", "c2g", f"radius={radius}", "samples=4", "iterations=10"],
                   check=True, capture_output=True)
    t = time.time() - t0
    g = tifffile.imread(dst).astype(np.float64)
    g = g[..., 0] if g.ndim == 3 else g
    return ref.srgb_eotf(g), t


def cv2_decolor(color_lin):
    import cv2
    bgr = np.round(ref.srgb_oetf(np.clip(color_lin, 0, 1))[..., ::-1] * 255).astype(np.uint8)
    t0 = time.time()
    gray, _ = cv2.decolor(bgr)
    t = time.time() - t0
    return ref.srgb_eotf(gray.astype(np.float64) / 255.0), t


def process(name, src, outdir, width, is_raw, full_width):
    os.makedirs(outdir, exist_ok=True)
    auto = not is_raw  # raws: let darktable apply its default workflow
    w = width if is_raw else None
    res = {}

    def add(col, gray, total, c2g):
        res[col] = dict(gray=gray, total=total, c2g=c2g)

    color, t_col, _ = dt_export(src, [c2g_entry(enabled=False)], os.path.join(outdir, "color.tif"), w, auto)
    add("color", color, t_col, 0.0)
    # colour in the working space for the weight estimate
    x = os.path.join(outdir, "color_rec2020.xmp")
    with open(x, "w") as f:
        f.write(xmp.xmp([c2g_entry(enabled=False)], auto_presets_applied=auto))
    rec2020 = os.path.join(outdir, "color_rec2020.tif")
    dtcli.export(src, x, rec2020, icc="LIN_REC2020", width=w, hq=True)

    g, t, c = dt_export(src, [c2g_entry(strength=0.0)], os.path.join(outdir, "luminance.tif"), w, auto)
    add("luminance", g[..., 1], t, c)
    g, t, c = dt_export(src, [MONOCHROME], os.path.join(outdir, "monochrome.tif"), w, auto)
    add("monochrome", g[..., 1], t, c)
    scale = color.shape[1] / full_width
    radius = max(2, int(round(300 * scale)))
    g, t = gegl_c2g(color, radius, outdir)
    add("gegl", g, t, t)
    g, t, c = dt_export(src, [c2g_entry(method="stress")], os.path.join(outdir, "stress.tif"), w, auto)
    add("stress", g[..., 1], t, c)
    g, t, c = dt_export(src, [c2g_entry(method="stread")], os.path.join(outdir, "stread.tif"), w, auto,
                        STREAD_DEVICE)
    add("stread", g[..., 1], t, c)
    g, t = cv2_decolor(color)
    add("cv2", g, t, t)
    weights = {}
    for m in ("rtcpd", "gcs"):
        weights[m] = estimate_weights(rec2020, m, outdir)
        g, t, c = dt_export(src, [c2g_entry(method=m, weights=weights[m])], os.path.join(outdir, f"{m}.tif"), w, auto)
        add(m, g[..., 1], t, c)
    g, t, c = dt_export(src, [c2g_entry(method="gradient")], os.path.join(outdir, "gradient.tif"), w, auto)
    add("gradient", g[..., 1], t, c)

    for col, r in res.items():
        to_png(r["gray"], os.path.join(outdir, f"{col}.png"))
        if col != "color":
            r.update(metrics.scores(color, r["gray"]))
    sheet(name, outdir, res)
    return dict(res=res, weights=weights, gegl_radius=radius, size=color.shape[:2])


def sheet(name, outdir, res, tile=420):
    ims = []
    for col, label in COLUMNS:
        im = Image.open(os.path.join(outdir, f"{col}.png")).convert("RGB")
        h = round(im.height * tile / im.width)
        im = im.resize((tile, h), Image.Resampling.LANCZOS)
        cap = Image.new("RGB", (tile, h + 34), "white")
        cap.paste(im, (0, 34))
        d = ImageDraw.Draw(cap)
        d.text((4, 2), label, fill="black")
        r = res[col]
        if "escore" in r:
            d.text((4, 17), f"E {r['escore']:.3f}  CCPR {r['ccpr']:.3f}  CCFR {r['ccfr']:.3f}", fill="black")
        ims.append(cap)
    th = max(i.height for i in ims)
    nc = 4
    nr = (len(ims) + nc - 1) // nc
    out = Image.new("RGB", (nc * tile + 2 * nc + 2, nr * th + 2 * nr + 2 + 24), "white")
    ImageDraw.Draw(out).text((4, 4), name, fill="black")
    for k, im in enumerate(ims):
        out.paste(im, (2 + (k % nc) * (tile + 2), 26 + (k // nc) * (th + 2)))
    out.save(os.path.join(outdir, "sheet.png"))


def write_index(root, results):
    rows = []
    for name, r in results.items():
        rows.append(f"<h2>{html.escape(name)}</h2>\n<p>size {r['size'][1]}x{r['size'][0]}, "
                    f"GEGL radius {r['gegl_radius']} px; estimated weights (Rec.2020 working space): "
                    + ", ".join(f"{m} {tuple(round(v, 3) for v in w)}" for m, w in r["weights"].items())
                    + "</p>\n")
        rows.append(f'<a href="{name}/sheet.png"><img src="{name}/sheet.png" width="1268"></a>\n')
        rows.append("<table><tr><th>method</th><th>CCPR</th><th>CCFR</th><th>E-score</th>"
                    "<th>method time [s]</th><th>export time [s]</th><th>full size</th></tr>\n")
        for col, label in COLUMNS:
            x = r["res"][col]
            mt = "" if col == "color" else f"{x['c2g']:.2f}"
            met = ("<td></td>" * 3 if "escore" not in x else
                   f"<td>{x['ccpr']:.3f}</td><td>{x['ccfr']:.3f}</td><td>{x['escore']:.3f}</td>")
            rows.append(f"<tr><td>{html.escape(label)}</td>{met}<td>{mt}</td><td>{x['total']:.2f}</td>"
                        f'<td><a href="{name}/{col}.png">png</a></td></tr>\n')
        rows.append("</table>\n")
    doc = ("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>c2g comparison</title>\n"
           "<style>body{font-family:sans-serif;margin:16px}td,th{padding:2px 8px;text-align:right}"
           "td:first-child,th:first-child{text-align:left}table{border-collapse:collapse;margin-bottom:24px}"
           "tr:nth-child(even){background:#f0f0f0}</style></head><body>\n"
           "<h1>c2g: colour-to-gray comparison</h1>\n"
           "<p>Metrics: CCPR / CCFR / E-score (Lu, Xu, Jia, IJCV 2014), tau = 1..15 L*, on the exported images. "
           "Method time: time of the module under test (c2g or monochrome) from darktable -d perf; GEGL and cv2: their own run time. "
           "Export time: whole darktable-cli run. Metrics do not replace looking at the pictures.</p>\n"
           + "".join(rows) + "</body></html>\n")
    with open(os.path.join(root, "index.html"), "w") as f:
        f.write(doc)


def raw_width(raw):
    """Full width after darktable's default crop: export once at scale 1 is
    expensive, so read it from a tiny export's aspect and the sensor size."""
    x = os.path.join(dtcli.CONFIGDIR + "-probe.xmp")
    with open(x, "w") as f:
        f.write(xmp.xmp([c2g_entry(enabled=False)]))
    _, log = dtcli.export(raw, x, dtcli.CONFIGDIR + "-probe.tif", width=64, hq=False, debug=("pipe",))
    m = re.findall(r"demosaic\s+\S+\s+\S+\s+(\d+)x(\d+)", log)
    return int(m[-1][0]) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "compare"))
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--raws", nargs="*", default=[os.path.join(dtcli.RAWS, f) for f in
                                                   ("DSC00057.ARW", "DSCF5282.RAF", "DSCF5411.RAF")])
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--stread-device", choices=("nvidia", "cpu"), default="nvidia",
                    help="device of the STRESS-AD export (default nvidia)")
    a = ap.parse_args()
    from itest_opencl import DEVICES
    STREAD_DEVICE.update(DEVICES[a.stread_device])
    os.makedirs(a.out, exist_ok=True)
    dtcli.reset_configdir()
    results = {}
    if not a.no_synthetic:
        syn = os.path.join(a.out, "inputs")
        files = mti.generate(syn)
        for n in SYNTHETIC:
            print(f"[compare] {n}", flush=True)
            img = tifffile.imread(files[n]["lin"])
            results[n] = process(n, files[n]["lin"], os.path.join(a.out, n), None, False, img.shape[1])
    for raw in a.raws:
        if not os.path.exists(raw):
            print(f"[compare] missing {raw}, skipped")
            continue
        n = os.path.splitext(os.path.basename(raw))[0]
        print(f"[compare] {n}", flush=True)
        fw = raw_width(raw)
        results[n] = process(n, raw, os.path.join(a.out, n), a.width, True, fw)
    write_index(a.out, results)
    print(f"[compare] wrote {os.path.join(a.out, 'index.html')}")


if __name__ == "__main__":
    main()
