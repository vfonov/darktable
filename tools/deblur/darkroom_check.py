#!/usr/bin/env python3
"""Compare the deblur module in the darkroom with the export.

  darkroom_check.py RAW RESULT.deblur.tif [--display :99]

100 % zoom: two darktable sessions on a private Xvfb display, one with the
deblur history (strength 100 %), one with deblur disabled, each in a fresh
configdir with the models of work/dt-config. Each opens RAW in the darkroom,
zooms to 100 % (alt+1) and takes a screenshot. The same two histories are
exported at full size as PNG. The 900x600 centre of each screenshot is found
in the export by template matching; then the deblur contribution
(on - off) of the darkroom is compared with that of the export at the same
place. RESULT.deblur.tif is linked next to the image so that nothing is
computed.

Reduced size: darktable-cli at --width 1600 (the pipe runs at the reduced
scale, the module samples its full-size result with a box mean as the
darkroom does when zoomed out) against the full-size export resized with
an area filter, again as the on - off contribution.

Needs Xvfb, xdotool and ImageMagick import. Writes to work/darkroom/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = HERE / "work" / "darkroom"
DT = Path(os.environ.get("DARKTABLE", ROOT / "build-container/bin/darktable"))
CLI = Path(os.environ.get("DARKTABLE_CLI", ROOT / "build-container/bin/darktable-cli"))
CONFIGDIR = Path(os.environ.get("DT_CONFIGDIR", HERE / "work/dt-config"))


def sh(*cmd, env=None, check=True):
    return subprocess.run([str(c) for c in cmd], env=env, check=check, capture_output=True, text=True)


def make_xmp(path, *args):
    sh(sys.executable, HERE / "make_xmp.py", path, *args)


def fresh_config(name):
    cfg = WORK / f"cfg-{name}"
    shutil.rmtree(cfg, ignore_errors=True)
    cfg.mkdir(parents=True)
    rc = (CONFIGDIR / "darktablerc").read_text().splitlines()
    rc = [l for l in rc if not l.startswith(("ui_last/window_", "ui_last/maximized"))]
    rc += ["ui_last/window_w=1920", "ui_last/window_h=1080", "ui_last/maximized=false"]
    (cfg / "darktablerc").write_text("\n".join(rc) + "\n")
    (cfg / "models").symlink_to((CONFIGDIR / "models").resolve())
    return cfg


def session(name, image, xmp_src, display):
    """darkroom screenshot at 100 % with the history of xmp_src"""
    cfg = fresh_config(name)
    shutil.copyfile(xmp_src, Path(str(image) + ".xmp"))
    env = dict(os.environ, DISPLAY=display)
    log = open(WORK / f"{name}.log", "w")
    p = subprocess.Popen([str(DT), "--configdir", str(cfg), "--cachedir", str(cfg / "cache"),
                          "--disable-opencl", "-d", "ai", str(image)], env=env, stdout=log, stderr=log)
    try:
        time.sleep(20)
        # the welcome screen of a new configdir: close it (button at the bottom right)
        for w in sh("xdotool", "search", "--name", "darktable", env=env, check=False).stdout.split():
            sh("xdotool", "windowsize", w, 1920, 1080, "windowmove", w, 0, 0, env=env, check=False)
        time.sleep(2)
        sh("xdotool", "mousemove", 1886, 1058, "click", 1, env=env)
        time.sleep(2)
        for w in sh("xdotool", "search", "--name", "darktable", env=env, check=False).stdout.split():
            sh("xdotool", "windowsize", w, 1920, 1080, "windowmove", w, 0, 0, env=env, check=False)
        time.sleep(25)
        sh("xdotool", "mousemove", 975, 500, env=env)
        sh("xdotool", "key", "alt+1", env=env)
        time.sleep(30)
        shot = WORK / f"{name}_100.png"
        sh("import", "-window", "root", shot, env=env)
        sh("xdotool", "key", "ctrl+q", env=env, check=False)
        p.wait(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    return shot


def export(image, xmp, out, *extra):
    if out.exists():
        out.unlink()
    sh(CLI, image, xmp, out, *extra, "--core", "--configdir", CONFIGDIR, "--cachedir", CONFIGDIR / "cache",
       "--disable-opencl", "--conf", "plugins/imageio/format/png/bpp=8")
    return out


def rgb(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)


def stats(a, b):
    """a, b: on - off contributions"""
    return {"mean_abs_darkroom": round(float(np.abs(a).mean()), 3), "mean_abs_export": round(float(np.abs(b).mean()), 3),
            "corr": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4),
            "mean_abs_difference": round(float(np.abs(a - b).mean()), 3),
            "p99_abs_difference": round(float(np.percentile(np.abs(a - b), 99)), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw")
    ap.add_argument("result")
    ap.add_argument("--display", default=":99")
    ap.add_argument("--skip-gui", action="store_true")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    raw = Path(a.raw).resolve()
    img = WORK / "img" / raw.name
    img.parent.mkdir(exist_ok=True)
    if not img.exists():
        img.symlink_to(raw)
    res = Path(str(img) + ".deblur.tif")
    if res.exists():
        res.unlink()
    os.link(a.result, res)
    make_xmp(WORK / "on.xmp", "--strength", "1")
    make_xmp(WORK / "off.xmp", "--off")

    report = {"image": raw.name}
    e_on = rgb(export(img, WORK / "on.xmp", WORK / "export_on.png"))
    e_off = rgb(export(img, WORK / "off.xmp", WORK / "export_off.png"))

    if not a.skip_gui:
        xvfb = subprocess.Popen(["Xvfb", a.display, "-screen", "0", "1920x1080x24", "-nolisten", "tcp"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(2)
            s_on = rgb(session("on", img, WORK / "on.xmp", a.display))
            s_off = rgb(session("off", img, WORK / "off.xmp", a.display))
        finally:
            xvfb.terminate()
        y0, x0, h, w = 200, 520, 600, 900
        loc = {}
        for name, shot, exp in (("on", s_on, e_on), ("off", s_off, e_off)):
            tpl = cv2.cvtColor(shot[y0:y0 + h, x0:x0 + w], cv2.COLOR_RGB2GRAY)
            r = cv2.matchTemplate(cv2.cvtColor(exp, cv2.COLOR_RGB2GRAY), tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, xy = cv2.minMaxLoc(r)
            loc[name] = (xy, score)
        (lx, ly), (ox, oy) = loc["on"][0], loc["off"][0]
        dx, dy = lx - ox, ly - oy
        g = s_on[y0:y0 + h, x0:x0 + w] - s_off[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w]
        e = e_on[ly:ly + h, lx:lx + w] - e_off[ly:ly + h, lx:lx + w]
        report["100%"] = {"export_xy": [lx, ly], "match": [round(loc["on"][1], 4), round(loc["off"][1], 4)],
                          "darkroom_vs_export_on_mean_abs": round(float(np.abs(s_on[y0:y0 + h, x0:x0 + w]
                                                                             - e_on[ly:ly + h, lx:lx + w]).mean()), 3),
                          **stats(g, e)}
        cv2.imwrite(str(WORK / "delta_100.png"),
                    np.concatenate([np.clip(128 + 4 * g, 0, 255), np.clip(128 + 4 * e, 0, 255)], 1)[:, :, ::-1]
                    .astype(np.uint8))

    s_on = rgb(export(img, WORK / "on.xmp", WORK / "small_on.png", "--width", "1600", "--height", "1600"))
    s_off = rgb(export(img, WORK / "off.xmp", WORK / "small_off.png", "--width", "1600", "--height", "1600"))
    hh, ww = s_on.shape[:2]
    r_on = cv2.resize(e_on, (ww, hh), interpolation=cv2.INTER_AREA)
    r_off = cv2.resize(e_off, (ww, hh), interpolation=cv2.INTER_AREA)
    report["1600 px"] = {"size": [ww, hh], **stats(s_on - s_off, r_on - r_off)}
    print(json.dumps(report, indent=2))
    (WORK / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
