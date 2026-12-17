#!/usr/bin/env python
"""Run depth_infer.py for every model/precision/provider on the test images.

    run_depth_models.py [--only cuda|cpu] [--images a,b] [--raws DIR]

  --raws (default $DEPTHFOCUS_RAWS): folder with the raw originals of the
  work/srgb images, for the EXIF focal length the TIFF export drops

Each run is a separate process so its peak RSS is its own. Outputs go to
work/depth/<image>.<tag>.{pfm,conf.pfm,json}; existing results are skipped.
"""

import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRGB = os.path.join(HERE, "work", "srgb")
OUT = os.path.join(HERE, "work", "depth")


CONFIGS = {
    "cuda": [
        ("depthpro", "fp32", []), ("depthpro", "fp32", ["--fpx", "exif"]), ("depthpro", "fp16", []), ("depthpro", "q4", []),
        ("unidepth-s", "fp32", []), ("unidepth-b", "fp32", []), ("unidepth-l", "fp32", []),
        ("unidepth-l", "fp32", ["--fpx", "exif"]),
    ],
    "cpu": [
        ("unidepth-s", "fp32", []), ("unidepth-b", "fp32", []), ("unidepth-l", "fp32", []),
    ],
    # slow on the CPU (Depth Pro fp32 about 50 s, UniDepth-L fp16 18 s per
    # image); only run with --only cpu-slow
    "cpu-slow": [
        ("depthpro", "fp32", []), ("depthpro", "fp16", []), ("depthpro", "int8", []), ("depthpro", "q4", []),
        ("unidepth-l", "fp16", []), ("unidepth-l", "int8", []),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CONFIGS))
    ap.add_argument("--images")
    ap.add_argument("--raws", default=os.environ.get("DEPTHFOCUS_RAWS"))
    a = ap.parse_args()
    # raw originals carry the EXIF the darktable TIFF export drops
    exif_source = ({os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(a.raws, "*"))}
                   if a.raws else {})
    os.makedirs(OUT, exist_ok=True)
    images = sorted(glob.glob(os.path.join(SRGB, "*")))
    if a.images:
        keep = set(a.images.split(","))
        images = [p for p in images if os.path.splitext(os.path.basename(p))[0] in keep]
    env = dict(os.environ)
    # cuda-compat in the image shadows the host driver's libraries (see README)
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get("LD_LIBRARY_PATH", "")
    for provider in ([a.only] if a.only else ["cuda", "cpu"]):
        for model, dtype, extra in CONFIGS[provider]:
            dev = provider.split("-")[0]
            tag = f"{model}-{dtype}{'-exifK' if extra else ''}-{dev}"
            for img in images:
                name = os.path.splitext(os.path.basename(img))[0]
                out = os.path.join(OUT, f"{name}.{tag}.pfm")
                if os.path.exists(out[:-4] + ".json"):
                    continue
                cmd = [sys.executable, "-I", os.path.join(HERE, "depth_infer.py"), img, "--out", out,
                       "--model", model, "--dtype", dtype, "--provider", dev,
                       "--runs", "3" if dev == "cuda" else "1", *extra]
                if name in exif_source:
                    cmd += ["--exif-from", exif_source[name]]
                print(f"[{tag}] {name}", flush=True)
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if r.returncode:
                    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
                else:
                    print(r.stdout.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
