#!/usr/bin/env python3
"""Compare darktable's deblur task with the export's reference consumer.

Runs test_deblur_task (darktable's tiler, colour round trip and ONNX Runtime)
and infer_onnx.infer_tiled (numpy + onnxruntime) on the same sRGB-encoded
pixels, with the same model, tile and overlap, and prints the differences.

  compare_infer.py --configdir DIR --model-dir LAKDNET/<ckpt> IMAGE \
      [--crop X Y W H] [--tile T --overlap O] [--out PREFIX]

IMAGE is anything infer_onnx.read_image reads (8/16-bit TIFF, PNG, JPEG).
--out writes PREFIX_dt.png, PREFIX_ref.png and PREFIX_diff.png (|dt - ref|
x 50). The JSON summary goes to stdout.

Needs: numpy, onnxruntime, Pillow, tifffile; the export's scripts directory
(LAKDNET_SCRIPTS, default models/lakdnet from the top
of the source tree) for infer_onnx.py; test_deblur_task (TEST_DEBLUR_TASK,
default build-container/test_deblur_task).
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
sys.path.insert(0, os.environ.get("LAKDNET_SCRIPTS", str(ROOT / "models/lakdnet")))
import infer_onnx  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--configdir", required=True)
    ap.add_argument("--model-dir", required=True, help="checkpoint directory with model_meta.json")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--tile", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--out")
    ap.add_argument("--exe", default=os.environ.get("TEST_DEBLUR_TASK",
                                                     str(ROOT / "build-container/test_deblur_task")))
    a = ap.parse_args()

    rgb, _, bits, _, _ = infer_onnx.read_image(a.image)
    if a.crop:
        x, y, w, h = a.crop
        rgb = rgb[y:y + h, x:x + w]
    rgb = np.ascontiguousarray(rgb, np.float32)
    h, w = rgb.shape[:2]
    meta = infer_onnx.load_meta(a.model_dir)
    tile = a.tile or meta["tiling"]["tile"]
    overlap = meta["tiling"]["overlap"] if a.overlap is None else a.overlap

    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.f32", Path(td) / "out.f32"
        rgb.tofile(fin)
        cmd = [a.exe, a.configdir, str(fin), str(w), str(h), str(fout)]
        if a.tile or a.overlap is not None:
            cmd += [str(tile), str(overlap)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"test_deblur_task failed:\n{p.stdout}\n{p.stderr}")
        dt_log = p.stdout.strip()
        dt = np.fromfile(fout, np.float32).reshape(h, w, 3)

    sess = infer_onnx.make_session(a.model_dir, meta, a.precision)
    ref = infer_onnx.infer_tiled(sess, meta, rgb, tile, overlap)

    d = np.abs(dt - ref)
    res = {
        "image": str(a.image), "size": [w, h], "bits": bits, "tile": tile, "overlap": overlap,
        "tiles": [len(infer_onnx.tile_starts(w, tile, overlap)), len(infer_onnx.tile_starts(h, tile, overlap))],
        "max_abs": float(d.max()), "mean_abs": float(d.mean()),
        "p99_9_abs": float(np.percentile(d, 99.9)),
        "max_abs_255": float(d.max() * 255), "restoration_mean_abs": float(np.abs(ref - rgb).mean()),
        "darktable": dt_log,
    }
    print(json.dumps(res, indent=2))
    if a.out:
        from PIL import Image
        q = lambda v: Image.fromarray(np.clip(np.rint(v * 255), 0, 255).astype(np.uint8))
        q(dt).save(a.out + "_dt.png")
        q(ref).save(a.out + "_ref.png")
        q(np.clip(d * 50, 0, 1)).save(a.out + "_diff.png")


if __name__ == "__main__":
    main()
