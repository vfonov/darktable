#!/usr/bin/env python
"""Contact sheets and consistency checks through darktable (section 6.2,
6.3 and 6.7 of the specification).

    sheets.py --raws DIR [--images DSC00057 ...] [--width 1800] [--no-full]

  writes report/sheets/index.html; darktable work files go to work/sheets.
  DIR (default $DEPTHFOCUS_RAWS) holds the test raws named in SCENES

Every render is a darktable-cli export of a raw from DIR with a
one-entry history (the depthfocus module; darktable's default modules run
as usual), on the test configdir and a library of its own. The first
export of an image estimates the depth (preference estimate_on_export);
the script then reads darktable's cached depth to choose focus points and
solve the tilts with depthfocus_cli, so the parameters belong to the depth
darktable renders with.

Per image: module off, untilted at f/1.4, f/2.8 and f/5.6 focused on the
subject, "miniature" (reverse tilt, plane through the subject) and "ground"
(forward tilt from a 3-point solve on the floor), the depth map and focus
overlays. Checks:

  cache     a second export finds the cached depth (no inference)
  stale     a history that rotates the image (flip, a geometry module
            before depthfocus) makes the depth out of date: the export
            must render with the old depth, as the darkroom does, log a
            warning and run no inference
  preview   full-size export vs a quarter-size one, module on and off;
            the module's share of the difference is on minus off

darktable needs the environment of README.md (LD_LIBRARY_PATH,
DT_ORT_LIBRARY, DT_AI_CUDA_ALLOW_MINOR_MISMATCH in the dev container).
"""

import argparse
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import struct
import subprocess
import sys
import time

import cv2
import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from depth_infer import write_pfm  # noqa: E402

WORK = os.path.join(HERE, "work", "sheets")
OUT = os.path.join(HERE, "report", "sheets")
CFG = os.path.join(HERE, "work", "dt-config")
CLI = os.path.join(HERE, "work", "bin", "depthfocus_cli")
MODEL = "depth-depthpro"  # --model; the validation numbers in README.md are from it
DT_CLI = os.path.join(HERE, "work", "install", "bin", "darktable-cli")

# subject and floor points as fractions of the image (x, y), chosen by eye
SCENES = {
    "DSC00057": {"file": "DSC00057.ARW", "subject": (0.45, 0.45),
                 "ground": [(0.15, 0.95), (0.85, 0.95), (0.50, 0.75)]},
    "DSCF5411": {"file": "DSCF5411.RAF", "subject": (0.37, 0.50),
                 "ground": [(0.10, 0.95), (0.90, 0.95), (0.50, 0.80)]},
    # landscape: near railing post as the subject, the sea and the
    # foreground terrace as the "ground"
    "DSCF5282": {"file": "DSCF5282.RAF", "subject": (0.93, 0.76),
                 "ground": [(0.20, 0.70), (0.80, 0.70), (0.50, 0.95)]},
}
MINIATURE_TILT = -8.0
SHEET_FNUMBER = 2.8

# depthfocus params v1, in struct order (src/iop/depthfocus.c)
FIELDS = [("focus_inv", "f", 1 / 3), ("tilt", "f", 0), ("swing", "f", 0), ("f_number", "f", 2.8),
          ("focal_length_mm", "f", 0), ("sensor_width_mm", "f", 0), ("depth_scale", "f", 1),
          ("blades", "i", 0), ("blade_rotation", "f", 0), ("cat_eye", "f", 0),
          ("highlight_boost", "f", 0), ("highlight_threshold", "f", 1), ("edge_refine", "f", 0.5),
          ("quality", "i", 12), ("max_blur", "f", 0.08), ("mask_mode", "i", 0),
          ("mask_near", "f", 0), ("mask_far", "f", 3), ("mask_feather", "f", 0.5)]
BLEND = "gz11eJxjYGBgkGAAgRNODGiAEV0AJ2iwh+CRyscOAAdeGQQ="  # default blend params, v9


def _li(num, op, enabled, modversion, params):
    return (f'     <rdf:li darktable:num="{num}" darktable:operation="{op}" darktable:enabled="{enabled}"'
            f' darktable:modversion="{modversion}" darktable:params="{params}" darktable:multi_name=""'
            f' darktable:multi_priority="0" darktable:blendop_version="9"'
            f' darktable:blendop_params="{BLEND}"/>\n')


def write_xmp(path, enabled=True, flip=None, **params):
    vals = {n: d for n, _, d in FIELDS}
    vals.update(params)
    blob = b"".join(struct.pack("<" + t, int(vals[n]) if t == "i" else float(vals[n])) for n, t, _ in FIELDS)
    items = []
    if flip is not None:
        # flip v2 params: one int32 dt_image_orientation_t (6 = rotate 90 cw)
        items.append(("flip", 1, 2, struct.pack("<i", flip).hex()))
    items.append(("depthfocus", 1 if enabled else 0, 1, blob.hex()))
    lis = "".join(_li(k, op, en, mv, p) for k, (op, en, mv, p) in enumerate(items))
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">\n'
                ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
                '  <rdf:Description rdf:about="" xmlns:darktable="http://darktable.sf.net/"\n'
                '   darktable:xmp_version="5" darktable:raw_params="0" darktable:auto_presets_applied="0"\n'
                f'   darktable:history_end="{len(items)}">\n'
                '   <darktable:history>\n    <rdf:Seq>\n' + lis +
                '    </rdf:Seq>\n   </darktable:history>\n  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n')


def darktable(name, xmp, out, width=None, estimate=False, log=None):
    """export; returns (seconds, log text, depthfocus pipe seconds or None)"""
    img = os.path.join(WORK, "img", SCENES[name]["file"])
    if os.path.exists(out):
        os.unlink(out)
    args = [DT_CLI, img, xmp, out, "--apply-custom-presets", "false"]
    if width:
        args += ["--width", str(width), "--height", str(width), "--hq", "false"]
    args += ["--core", "--configdir", CFG, "--cachedir", os.path.join(CFG, "cache"),
             "--library", os.path.join(WORK, "library.db"),
             "--conf", "write_sidecar_files=never",
             "--conf", "plugins/darkroom/depthfocus/model=" + MODEL,
             "--conf", "plugins/darkroom/depthfocus/estimate_on_export=" + ("true" if estimate else "false"),
             "-d", "ai", "-d", "perf"]
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    dt = time.time() - t0
    text = r.stdout + r.stderr
    if log:
        with open(log, "w") as f:
            f.write(" ".join(args) + "\n\n" + text)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"darktable-cli failed for {name} ({r.returncode}), see {log}")
    m = re.findall(r"took ([0-9.]+) secs[^\n]*processed `depthfocus", text)
    return dt, text, (float(m[-1]) if m else None)


def image_info(name):
    db = sqlite3.connect(os.path.join(WORK, "library.db"))
    row = db.execute("SELECT id, focal_length, crop FROM images WHERE filename = ?",
                     (SCENES[name]["file"],)).fetchone()
    db.close()
    return row


def read_cache(imgid):
    """darktable's saved depth: next to the image, or in the cache when that
    folder is not writable (src/common/ai/depth.c)"""
    lib = os.path.realpath(os.path.join(WORK, "library.db"))
    db = sqlite3.connect(lib)
    folder, filename, version = db.execute(
        "SELECT f.folder, i.filename, i.version FROM images AS i JOIN film_rolls AS f"
        " ON f.id = i.film_id WHERE i.id = ?", (imgid,)).fetchone()
    db.close()
    if version > 0:
        stem, ext = os.path.splitext(filename)
        filename = f"{stem}_{version:02d}{ext}"
    d = os.path.join(CFG, "cache", "depthfocus-" + hashlib.sha1(lib.encode()).hexdigest() + ".d")
    paths = [os.path.join(folder, filename + ".depth.tif"), os.path.join(d, f"{imgid}.depth.tif")]
    path = next(p for p in paths if os.path.exists(p))
    with tifffile.TiffFile(path) as t:
        depth = t.asarray()
        lines = t.pages[0].description.split("\n")
    assert lines[0] == "darktable depth map 1", "unknown depth file format"
    meta = dict(line.split("=", 1) for line in lines[1:] if "=" in line)
    h, w = depth.shape
    fw, fh = int(meta["image_width"]), int(meta["image_height"])
    return {"model": meta["model"], "w": w, "h": h, "W": fw, "H": fh,
            "fpx": float(meta["f_px"]) * fw / w, "fpx_model": float(meta["f_px_model"]) * fw / w,
            "seconds": float(meta["seconds"]), "depth": depth, "path": path}


def cli(cmd, cache, lens, extra):
    args = [CLI, cmd, "--depth", cache["pfm"], "--size", str(cache["W"]), str(cache["H"]),
            "--fpx", str(cache["fpx"]), "--focal-mm", str(lens[0]), "--sensor-mm", str(lens[1])] + extra
    r = subprocess.run(args, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def parse_lens(text):
    m = re.search(r"focus (\S+) m \(1/s_f (\S+)\), tilt (\S+) deg, swing (\S+) deg, hinge J (\S+) m, "
                  r"focus plane vs sensor (\S+) deg", text)
    if not m:
        return None
    k = ("focus", "focus_inv", "tilt", "swing", "hinge", "plane_angle")
    return dict(zip(k, (float(v) for v in m.groups())))


def false_color(depth, near, far):
    t = np.clip((np.log(depth) - math.log(near)) / (math.log(far) - math.log(near)), 0, 1)
    return cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def depth_sheet(cache, width):
    d = cache["depth"]
    near, far = np.percentile(d, 1), np.percentile(d, 99)
    h = int(round(width * d.shape[0] / d.shape[1]))
    img = cv2.resize(false_color(d, near, far), (width, h), interpolation=cv2.INTER_LINEAR)
    # legend: 5 log-spaced distances
    bar = np.zeros((60, width, 3), np.uint8)
    for x in range(width):
        bar[:24, x] = false_color(np.array([[near * (far / near) ** (x / (width - 1))]]), near, far)[0, 0]
    for k in range(5):
        z = near * (far / near) ** (k / 4)
        x = int(k / 4 * (width - 1))
        cv2.putText(bar, f"{z:.2f} m", (min(max(x - 30, 2), width - 110), 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([img, bar])


def focus_overlay(render, cache, lens, params, width):
    """tint where the blur at the sheet width is under 1 px; computed from
    the cached (unrefined) depth grid"""
    blur = os.path.join(WORK, "tmp_blur.pfm")
    extra = ["--fnumber", str(params["f_number"]), "--focus-inv", str(params["focus_inv"]),
             "--tilt", str(params["tilt"]), "--swing", str(params["swing"]), "--out", blur]
    rc, text = cli("blurmap", cache, lens, extra)
    if rc:
        raise RuntimeError(text)
    from depth_infer import read_pfm
    b = np.abs(read_pfm(blur)) * width / max(cache["W"], cache["H"])
    sharp = cv2.resize((b < 1).astype(np.float32), (render.shape[1], render.shape[0]),
                       interpolation=cv2.INTER_LINEAR) > 0.5
    out = render.astype(np.float32)
    out[sharp] = 0.5 * out[sharp] + 0.5 * np.array([60, 220, 60], np.float32)
    return out.astype(np.uint8)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def grid(tiles, cols, tile_w):
    th = max(int(round(t.shape[0] * tile_w / t.shape[1])) for t in tiles)
    cells = []
    for t in tiles:
        s = cv2.resize(t, (tile_w, int(round(t.shape[0] * tile_w / t.shape[1]))), interpolation=cv2.INTER_AREA)
        cells.append(cv2.copyMakeBorder(s, 0, th - s.shape[0] + 4, 0, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 40))
    return np.vstack([np.hstack(cells[r:r + cols]) for r in range(0, len(cells), cols)])


def srgb_diff(a, b):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return {"mean": float(d.mean()), "p99": float(np.percentile(d, 99)), "max": float(d.max()),
            "frac_gt2": float((d.max(axis=2) > 2).mean())}


def do_image(name, width, results):
    sc = SCENES[name]
    xd, od = os.path.join(WORK, "xmp"), os.path.join(WORK, "out")
    lg = os.path.join(WORK, "log")
    r = {"name": name, "renders": []}

    # 1. estimate (if needed) with an untilted render, then read the depth
    xmp = os.path.join(xd, f"{name}_estimate.xmp")
    write_xmp(xmp, f_number=SHEET_FNUMBER)
    t, text, _ = darktable(name, xmp, os.path.join(od, f"{name}_estimate.jpg"), width, estimate=True,
                           log=os.path.join(lg, f"{name}_estimate.log"))
    m = re.search(r"\[depth\] (\S+): (\d+)x(\d+) in ([0-9.]+) s", text)
    r["estimate"] = {"ran": bool(m), "inference_s": float(m.group(4)) if m else None, "export_s": t}
    imgid, focal, crop = image_info(name)
    cache = read_cache(imgid)
    cache["pfm"] = os.path.join(WORK, "depth", f"{name}.pfm")
    write_pfm(cache["pfm"], cache["depth"])
    W, H = cache["W"], cache["H"]
    sensor = math.hypot(36, 24) / crop * max(W, H) / math.hypot(W, H) if crop > 0 else 36.0
    lens = (focal, sensor)
    r.update({"imgid": imgid, "model": cache["model"], "size": [W, H], "grid": [cache["w"], cache["h"]],
              "focal_mm": focal, "crop": crop, "sensor_mm": sensor, "fpx": cache["fpx"],
              "fpx_exif": focal / sensor * max(W, H) if focal > 0 else None,
              "depth_p1_p99": [float(np.percentile(cache["depth"], 1)), float(np.percentile(cache["depth"], 99))]})

    # 2. cache hit: a second export must not run inference
    t, text, _ = darktable(name, xmp, os.path.join(od, f"{name}_cache.jpg"), width, estimate=True,
                           log=os.path.join(lg, f"{name}_cache.log"))
    r["cache"] = {"inference_ran": bool(re.search(r"\[depth\] \S+: \d+x\d+ in", text)),
                  "skipped": "module skipped" in text}

    # 3. variants
    su = (sc["subject"][0] * W, sc["subject"][1] * H)
    variants = [("off", "module off", None)]
    rc, text = cli("focus", cache, lens, ["--point", str(su[0]), str(su[1])])
    subj = parse_lens(text) if rc == 0 else None
    r["subject_focus"] = subj
    if subj:
        for N in (1.4, 2.8, 5.6):
            variants.append((f"f{N}", f"f/{N}, focus {subj['focus']:.2f} m",
                             {"f_number": N, "focus_inv": subj["focus_inv"], "tilt": 0, "swing": 0}))
    rc, text = cli("focus", cache, lens, ["--point", str(su[0]), str(su[1]), "--tilt", str(MINIATURE_TILT)])
    mini = parse_lens(text) if rc == 0 else None
    r["miniature"] = mini or text.strip()
    if mini:
        variants.append(("miniature", f"miniature: tilt {MINIATURE_TILT:g} deg, f/{SHEET_FNUMBER}",
                         {"f_number": SHEET_FNUMBER, "focus_inv": mini["focus_inv"], "tilt": mini["tilt"],
                          "swing": 0}))
    pts = []
    for gx, gy in sc["ground"]:
        pts += [str(gx * W), str(gy * H)]
    rc, text = cli("solve3", cache, lens, ["--points"] + pts)
    gnd = parse_lens(text) if rc == 0 else None
    r["ground"] = gnd or text.strip()
    r["ground_points"] = re.findall(r"point \d .*", text)
    if gnd:
        variants.append(("ground", f"ground: tilt {gnd['tilt']:.2f}, swing {gnd['swing']:.2f} deg, f/{SHEET_FNUMBER}",
                         {"f_number": SHEET_FNUMBER, "focus_inv": gnd["focus_inv"], "tilt": gnd["tilt"],
                          "swing": gnd["swing"]}))

    tiles, overlays = [], []
    for key, title, p in variants:
        xmp = os.path.join(xd, f"{name}_{key}.xmp")
        if p is None:
            write_xmp(xmp, enabled=False)
        else:
            write_xmp(xmp, **p)
        out = os.path.join(od, f"{name}_{key}.jpg")
        t, text, mod_s = darktable(name, xmp, out, width, log=os.path.join(lg, f"{name}_{key}.log"))
        if p is not None and "module skipped" in text:
            raise RuntimeError(f"{name} {key}: module skipped, depth not found")
        img = cv2.imread(out)
        r["renders"].append({"key": key, "title": title, "params": p, "export_s": t, "module_s": mod_s})
        tiles.append(label(img, title))
        if key in ("f2.8", "miniature", "ground"):
            overlays.append(label(focus_overlay(img, cache, lens, p, width), title + ": blur < 1 px"))
    dmap = depth_sheet(cache, width)
    tiles.append(label(dmap, f"depth ({cache['model']}), log scale"))
    cv2.imwrite(os.path.join(OUT, f"{name}_sheet.jpg"), grid(tiles, 3, 900), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if overlays:
        cv2.imwrite(os.path.join(OUT, f"{name}_overlays.jpg"), grid(overlays, 3, 900),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    for key, _, _ in variants:
        os.replace(os.path.join(od, f"{name}_{key}.jpg"), os.path.join(OUT, f"{name}_{key}.jpg"))
    cv2.imwrite(os.path.join(OUT, f"{name}_depth.jpg"), dmap)

    # 4. out of date: rotating the image changes the geometry hash
    xmp = os.path.join(xd, f"{name}_stale.xmp")
    write_xmp(xmp, flip=6, f_number=SHEET_FNUMBER)
    t, text, _ = darktable(name, xmp, os.path.join(od, f"{name}_stale.jpg"), width, estimate=False,
                           log=os.path.join(lg, f"{name}_stale.log"))
    r["stale"] = {"warned": "depth out of date" in text and "module skipped" not in text,
                  "inference_ran": bool(re.search(r"\[depth\] \S+: \d+x\d+ in", text))}
    results.append(r)
    return cache, lens


def preview_check(name, results):
    """full-size export vs a quarter-size one, module on and off"""
    sc = next(r for r in results if r["name"] == name)
    W = sc["size"][0]
    p = next(x["params"] for x in sc["renders"] if x["key"] == "f2.8")
    xd, od, lg = (os.path.join(WORK, k) for k in ("xmp", "out", "log"))
    res = {"name": name, "quarter_width": W // 4}
    outs = {}
    for state in ("on", "off"):
        xmp = os.path.join(xd, f"{name}_prev_{state}.xmp")
        if state == "on":
            write_xmp(xmp, **p)
        else:
            write_xmp(xmp, enabled=False)
        for size in ("full", "quarter"):
            out = os.path.join(od, f"{name}_{state}_{size}.png")
            t, _, mod_s = darktable(name, xmp, out, None if size == "full" else W // 4,
                                    log=os.path.join(lg, f"{name}_prev_{state}_{size}.log"))
            outs[state, size] = cv2.imread(out)
            res[f"{state}_{size}_export_s"] = t
            res[f"{state}_{size}_module_s"] = mod_s
    for state in ("on", "off"):
        q = outs[state, "quarter"]
        f = cv2.resize(outs[state, "full"], (q.shape[1], q.shape[0]), interpolation=cv2.INTER_AREA)
        res[state] = srgb_diff(f, q)
        if state == "on":
            d = np.abs(f.astype(np.float32) - q.astype(np.float32)).max(axis=2)
            cv2.imwrite(os.path.join(OUT, f"{name}_preview_diff.png"), np.clip(d * 16, 0, 255).astype(np.uint8))
            cv2.imwrite(os.path.join(OUT, f"{name}_preview_full_down.jpg"), f)
            cv2.imwrite(os.path.join(OUT, f"{name}_preview_quarter.jpg"), q)
    return res


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}" if isinstance(v, float) else html.escape(str(v))


def write_index(results, preview):
    rows = []
    for r in results:
        g = r["ground"] if isinstance(r["ground"], dict) else None
        m = r["miniature"] if isinstance(r["miniature"], dict) else None
        s = r["subject_focus"]
        rows.append(
            f"<h2>{r['name']}</h2>"
            f"<p>{r['size'][0]}x{r['size'][1]}, depth grid {r['grid'][0]}x{r['grid'][1]} from "
            f"<b>{html.escape(r['model'])}</b>; EXIF {fmt(r['focal_mm'], 1)} mm, crop {fmt(r['crop'])}, "
            f"sensor {fmt(r['sensor_mm'])} mm; f_px {fmt(r['fpx'], 0)} (EXIF {fmt(r['fpx_exif'], 0)}); "
            f"depth 1..99 %: {r['depth_p1_p99'][0]:.2f}..{r['depth_p1_p99'][1]:.2f} m.<br>"
            f"subject focus {fmt(s['focus'] if s else None)} m; "
            f"miniature: {('hinge %.2f m, plane %.1f deg' % (m['hinge'], m['plane_angle'])) if m else html.escape(str(r['miniature']))}; "
            f"ground: {('tilt %.2f, swing %.2f deg, hinge %.2f m, plane %.1f deg' % (g['tilt'], g['swing'], g['hinge'], g['plane_angle'])) if g else html.escape(str(r['ground']))}"
            + (("<br><small>" + "<br>".join(html.escape(x) for x in r["ground_points"]) + "</small>") if g else "")
            + "</p>"
            f"<p><a href='{r['name']}_sheet.jpg'><img src='{r['name']}_sheet.jpg' width=100%></a></p>"
            f"<p>focus overlays (green: blur under 1 px at the sheet width, from the unrefined depth grid)<br>"
            f"<a href='{r['name']}_overlays.jpg'><img src='{r['name']}_overlays.jpg' width=100%></a></p>"
            "<table><tr><th>render</th><th>f</th><th>1/s_f</th><th>tilt</th><th>swing</th>"
            "<th>export s</th><th>module s</th></tr>"
            + "".join(f"<tr><td><a href='{r['name']}_{x['key']}.jpg'>{html.escape(x['title'])}</a></td>"
                      + ("".join(f"<td>{fmt(x['params'][k], 3)}</td>" for k in ("f_number", "focus_inv", "tilt", "swing"))
                         if x["params"] else "<td colspan=4>-</td>")
                      + f"<td>{fmt(x['export_s'], 1)}</td><td>{fmt(x['module_s'], 2)}</td></tr>"
                      for x in r["renders"])
            + "</table>")
    checks = "<table><tr><th>image</th><th>first export: inference</th><th>second export: inference</th>" \
             "<th>rotated (flip): old depth used, warned</th><th>rotated: inference</th></tr>" + "".join(
        f"<tr><td>{r['name']}</td><td>{'ran, %.2f s' % r['estimate']['inference_s'] if r['estimate']['ran'] else 'cached'}</td>"
        f"<td>{'ran (FAIL)' if r['cache']['inference_ran'] else 'none (cache hit)'}</td>"
        f"<td>{'yes' if r['stale']['warned'] else 'no (FAIL)'}</td>"
        f"<td>{'ran (FAIL)' if r['stale']['inference_ran'] else 'none'}</td></tr>" for r in results) + "</table>"
    prev = ""
    for p in preview:
        prev += (f"<h3>{p['name']}: full size vs width {p['quarter_width']} (--hq false)</h3>"
                 "<p>8-bit sRGB difference after downscaling the full export (area)</p>"
                 "<table><tr><th>module</th><th>mean</th><th>p99</th><th>max</th><th>pixels &gt; 2</th>"
                 "<th>full export s</th><th>quarter export s</th><th>module s (full / quarter)</th></tr>"
                 + "".join(f"<tr><td>{s}</td><td>{p[s]['mean']:.2f}</td><td>{p[s]['p99']:.1f}</td>"
                           f"<td>{p[s]['max']:.0f}</td><td>{100 * p[s]['frac_gt2']:.2f} %</td>"
                           f"<td>{fmt(p[s + '_full_export_s'], 1)}</td><td>{fmt(p[s + '_quarter_export_s'], 1)}</td>"
                           f"<td>{fmt(p[s + '_full_module_s'])} / {fmt(p[s + '_quarter_module_s'])}</td></tr>"
                           for s in ("off", "on"))
                 + "</table>"
                 f"<p>difference x16 (module on): <a href='{p['name']}_preview_diff.png'>diff</a>, "
                 f"<a href='{p['name']}_preview_full_down.jpg'>full, downscaled</a>, "
                 f"<a href='{p['name']}_preview_quarter.jpg'>quarter</a></p>")
    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write("<!DOCTYPE html><html><head><meta charset=utf-8><title>depthfocus contact sheets</title>"
                "<style>body{font-family:sans-serif;max-width:1800px;margin:auto}"
                "td,th{border:1px solid #bbb;padding:2px 6px;text-align:right}th{background:#eee}"
                "table{border-collapse:collapse}</style></head><body>"
                "<h1>depthfocus: darktable renders of the test raws</h1>"
                "<p>darktable-cli exports (width 1800 unless noted) with the depthfocus module after "
                "darktable's default modules; module off is the reference. Generated by "
                "tools/depthfocus/sheets.py; parameters and timings in results.json.</p>"
                "<h2>depth cache and out-of-date detection</h2>" + checks
                + "<h2>preview vs export</h2>" + (prev or "<p>not run (--no-full)</p>")
                + "".join(rows) + "</body></html>")


def main():
    global MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", default=list(SCENES))
    ap.add_argument("--width", type=int, default=1800)
    ap.add_argument("--no-full", action="store_true", help="skip the full-size preview check")
    ap.add_argument("--preview-image", default="DSC00057")
    ap.add_argument("--model", default=MODEL, help="depth model id (default %(default)s)")
    ap.add_argument("--raws", default=os.environ.get("DEPTHFOCUS_RAWS"),
                    help="folder with the test raws (default $DEPTHFOCUS_RAWS)")
    a = ap.parse_args()
    MODEL = a.model
    if not a.raws:
        ap.error("--raws or DEPTHFOCUS_RAWS is required")
    for d in ("img", "xmp", "out", "log", "depth"):
        os.makedirs(os.path.join(WORK, d), exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    for n in a.images:
        link = os.path.join(WORK, "img", SCENES[n]["file"])
        target = os.path.join(os.path.abspath(a.raws), SCENES[n]["file"])
        if os.path.lexists(link) and os.readlink(link) != target:
            os.unlink(link)
        if not os.path.lexists(link):
            os.symlink(target, link)
    results = []
    for n in a.images:
        print(f"{n} ...", flush=True)
        do_image(n, a.width, results)
    preview = []
    if not a.no_full and a.preview_image in a.images:
        print(f"preview check on {a.preview_image} ...", flush=True)
        preview.append(preview_check(a.preview_image, results))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"images": results, "preview": preview}, f, indent=1)
    write_index(results, preview)
    print(os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
