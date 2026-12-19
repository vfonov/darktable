#!/usr/bin/env python3
"""Render the deblur test images through darktable-cli and build comparison sheets.

  run_sheets.py render   [--images DIR] [--models M ...] [--only STEM ...]
  run_sheets.py sheets   [--crops crops.json]
  run_sheets.py all

render: every raw in --images (default: $DEBLUR_TEST_IMAGES or ../../test-images,
relative to the source tree) is symlinked into work/sheets/<stem>/, so the
module's result (<raw>.deblur.tif) is written next to the link. For each model (deblur-lakdnet-<name>) the script exports, as
full-size JPEGs with the default scene-referred workflow:
  <stem>_off.jpg                  deblur disabled
  <stem>_<model>_100.jpg          strength 100 %  (computes the result once)
  <stem>_<model>_50.jpg           strength 50 %
The result of each model is kept as work/sheets/<stem>/<raw>.deblur.<model>.tif
and copied into place before that model's exports, since the module keeps one
result per image.

sheets: crops from crops.json (rectangles as fractions of the image) side by
side for every variant, one JPEG per image; detail_2x.jpg from the pixel boxes
of "_details" (original and 100 % of each model, enlarged 2x); index.html.

Environment: DARKTABLE_CLI (default build-container/bin/darktable-cli),
DT_CONFIGDIR (default work/dt-config, with the models installed by
install_model.sh), and whatever darktable's AI backend needs (DT_ORT_LIBRARY).
Timing per model is printed from the result file (seconds=).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = HERE / "work"
OUT = WORK / "sheets"
CLI = Path(os.environ.get("DARKTABLE_CLI", ROOT / "build-container/bin/darktable-cli"))
CONFIGDIR = Path(os.environ.get("DT_CONFIGDIR", WORK / "dt-config"))
IMAGES = Path(os.environ.get("DEBLUR_TEST_IMAGES", ROOT.parent / "test-images"))
MODELS = ["lfdpdd-s", "dpdd-l"]
RAW_EXT = {".arw", ".raf", ".nef", ".cr2", ".cr3", ".dng", ".orf", ".rw2", ".pef", ".jpg", ".tif"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def export(src, xmp, out, extra_conf=()):
    """darktable-cli export to out (JPEG, full size); returns seconds."""
    if out.exists():
        return 0.0
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    cmd = [str(CLI), str(src), str(xmp), str(tmp), "--core", "--configdir", str(CONFIGDIR),
           "--cachedir", str(CONFIGDIR / "cache"), "--disable-opencl",
           "--conf", "plugins/imageio/format/jpeg/quality=95",
           "--conf", "plugins/darkroom/deblur/compute_on_export=TRUE"]
    for c in extra_conf:
        cmd += ["--conf", c]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode or not tmp.exists():
        log(p.stdout[-3000:], p.stderr[-3000:])
        sys.exit(f"export failed: {out.name}")
    tmp.rename(out)
    log(f"  {out.name}: {dt:.0f} s")
    return dt


def make_xmp(path, *args):
    subprocess.run([sys.executable, str(HERE / "make_xmp.py"), str(path), *args], check=True)


def result_seconds(tif):
    """seconds= from the ImageDescription of a deblur result file."""
    try:
        import tifffile
        with tifffile.TiffFile(tif) as t:
            desc = t.pages.first.tags["ImageDescription"].value
        for line in desc.splitlines():
            if line.startswith("seconds="):
                return float(line[8:])
    except Exception:
        pass
    return None


def render(a):
    crops = json.loads((HERE / a.crops).read_text())
    raws = sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in RAW_EXT)
    if a.only:
        raws = [p for p in raws if p.stem in a.only]
    timings = {}
    for raw in raws:
        stem = raw.stem
        d = OUT / stem
        d.mkdir(parents=True, exist_ok=True)
        link = d / raw.name
        if not link.exists():
            link.symlink_to(raw.resolve())
        log(f"{raw.name}")
        make_xmp(d / "off.xmp", "--off")
        export(link, d / "off.xmp", d / f"{stem}_off.jpg")
        for m in a.models:
            model_id = f"deblur-lakdnet-{m}"
            conf = [f"plugins/ai/models/active/deblur={model_id}"]
            live = d / f"{raw.name}.deblur.tif"
            kept = d / f"{raw.name}.deblur.{m}.tif"
            if live.exists():
                live.unlink()
            if kept.exists():
                os.link(kept, live)
            make_xmp(d / "s100.xmp", "--strength", "1")
            t = export(link, d / "s100.xmp", d / f"{stem}_{m}_100.jpg", conf)
            if not kept.exists():
                os.link(live, kept)
            timings[f"{stem} {m}"] = {"export_s": round(t, 1), "inference_s": result_seconds(kept)}
            make_xmp(d / "s50.xmp", "--strength", "0.5")
            export(link, d / "s50.xmp", d / f"{stem}_{m}_50.jpg", conf)
    (OUT / "timings.json").write_text(json.dumps(timings, indent=2))
    log(json.dumps(timings, indent=2))


def sheets(a):
    from PIL import Image, ImageDraw
    crops = json.loads((HERE / a.crops).read_text())
    entries = []
    for d in sorted(p for p in OUT.iterdir() if p.is_dir() and not p.name.startswith("_")):
        stem = d.name
        off = d / f"{stem}_off.jpg"
        if not off.exists():
            continue
        cols = [("original", off)]
        for m in a.models:
            for v, label in (("50", "50 %"), ("100", "100 %")):
                f = d / f"{stem}_{m}_{v}.jpg"
                if f.exists():
                    cols.append((f"{m} {label}", f))
        ims = [Image.open(f) for _, f in cols]
        W, H = ims[0].size
        rects = crops.get(stem, {}).get("crops", [])
        cw = 420
        rows = []
        # overview row
        ov = [im.resize((cw, round(cw * H / W)), Image.Resampling.LANCZOS) for im in ims]
        for o in ov[:1]:
            dr = ImageDraw.Draw(o)
            for i, (x, y, w, h) in enumerate(rects):
                r = [x * cw, y * cw * H / W, (x + w) * cw, (y + h) * cw * H / W]
                dr.rectangle(r, outline=(255, 64, 64), width=2)
                dr.text((r[0] + 3, r[1] + 2), str(i + 1), fill=(255, 64, 64))
        rows.append(ov)
        for (x, y, w, h) in rects:
            box = (round(x * W), round(y * H), round((x + w) * W), round((y + h) * H))
            ch = round(cw * (box[3] - box[1]) / (box[2] - box[0]))
            rows.append([im.crop(box).resize((cw, ch), Image.Resampling.NEAREST if box[2] - box[0] <= cw else Image.Resampling.LANCZOS)
                         for im in ims])
        pad, head = 6, 22
        sheet_w = len(cols) * (cw + pad) + pad
        sheet_h = head + sum(max(r.size[1] for r in row) + pad for row in rows) + pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (40, 40, 40))
        dr = ImageDraw.Draw(sheet)
        for i, (label, _) in enumerate(cols):
            dr.text((pad + i * (cw + pad), 5), label, fill=(230, 230, 230))
        yy = head
        for row in rows:
            for i, im in enumerate(row):
                sheet.paste(im, (pad + i * (cw + pad), yy))
            yy += max(r.size[1] for r in row) + pad
        name = f"sheet_{stem}.jpg"
        sheet.save(OUT / name, quality=92)
        entries.append((stem, name, crops.get(stem, {}).get("note", "")))
        log(f"wrote {name}")
    det = crops.get("_details", {}).get("boxes", [])
    if det:
        rows = []
        for stem, *box in det:
            ims = [Image.open(OUT / stem / f"{stem}_{v}.jpg").crop(box) for v in ["off"] + [f"{m}_100" for m in a.models]]
            ims = [im.resize((im.size[0] * 2, im.size[1] * 2), Image.Resampling.NEAREST) for im in ims]
            w, h = ims[0].size
            row = Image.new("RGB", (len(ims) * (w + 4), h))
            for i, im in enumerate(ims):
                row.paste(im, (i * (w + 4), 0))
            rows.append(row)
        fig = Image.new("RGB", (max(r.size[0] for r in rows), sum(r.size[1] + 4 for r in rows)))
        y = 0
        for r in rows:
            fig.paste(r, (0, y))
            y += r.size[1] + 4
        fig.save(OUT / "detail_2x.jpg", quality=92)
        log("wrote detail_2x.jpg")
    timings = json.loads((OUT / "timings.json").read_text()) if (OUT / "timings.json").exists() else {}
    html = ["<!doctype html><meta charset=utf-8><title>deblur comparison sheets</title>",
            "<style>body{font-family:sans-serif;background:#222;color:#ddd;margin:2em}img{max-width:100%}"
            "td,th{padding:2px 8px;text-align:left}</style>",
            "<h1>deblur: comparison sheets</h1>",
            "<p><a href='detail_2x.jpg'>details at 2x</a> (original / lfdpdd-s / dpdd-l).</p><p>Columns: original (deblur off), then per checkpoint 50 % and 100 %. First row: whole image with the crop rectangles; then "
            "the crops, enlarged with nearest neighbour where they are smaller than the column. Crops "
            "are from full-size darktable-cli exports (JPEG q95, default scene-referred workflow).</p>"]
    if timings:
        html.append("<table><tr><th>image, model</th><th>inference s</th><th>export s</th></tr>")
        for k, v in timings.items():
            html.append(f"<tr><td>{k}</td><td>{v['inference_s']}</td><td>{v['export_s']}</td></tr>")
        html.append("</table>")
    for stem, name, note in entries:
        html.append(f"<h2>{stem}</h2><p>{note}</p><a href='{name}'><img src='{name}'></a>")
    (OUT / "index.html").write_text("\n".join(html))
    log(f"wrote {OUT / 'index.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "sheets", "all"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--crops", default="crops.json")
    a = ap.parse_args()
    if a.step in ("render", "all"):
        render(a)
    if a.step in ("sheets", "all"):
        sheets(a)


if __name__ == "__main__":
    main()
