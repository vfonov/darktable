#!/usr/bin/env python
"""Metric depth estimation for the depthfocus prototype (Depth Pro, UniDepth V2).

    depth_infer.py IN --out depth.pfm --model depthpro|unidepth-s|unidepth-b|unidepth-l
                   [--dtype fp32|fp16|int8|q4] [--fpx N|exif] [--provider cpu|cuda]

Common contract (the `depth` AI task in darktable implements the same one):

  input   display-referred sRGB image (8- or 16-bit TIFF/JPEG/PNG), full frame.
          It is first reduced with area averaging to the "depth grid": the
          longest side becomes min(longest side, --grid) (default 1536), with
          the aspect ratio preserved. Grid pixel (i, j) covers the full-image
          rectangle [j*W/gw, (j+1)*W/gw) x [i*H/gh, (i+1)*H/gh).
  outputs on the depth grid:
          depth       float32, metres, z-depth (distance along the optical
                      axis, not along the ray)
          confidence  float32 in (0, 1], 1 = fully trusted; Depth Pro has none
                      and writes 1 everywhere
          f_px        focal length in pixels of the FULL image width, from the
                      model, from --fpx, or from EXIF (--fpx exif)

Files written: OUT (depth PFM), OUT minus .pfm + .conf.pfm, OUT minus .pfm + .json.

Model-specific processing:

  Depth Pro (onnx-community/DepthPro-ONNX). The graph contains Apple's
  DepthPro.infer() post-processing (verified by tracing the graph): it resizes
  any input to 1536x1536 internally (bilinear, half-pixel, no antialias),
  computes f_px = 0.5 * w_in / tan(fov/2), converts canonical inverse depth to
  metric depth with w_in / f_px, resizes back to the input size and returns
  1 / clip(inverse depth, 1e-4, 1e4). Input normalisation: (v/255 - 0.5) / 0.5.
  A user focal length f_u replaces the model's f_m exactly by scaling depth
  with f_u / f_m (depth is proportional to f_px in that formula; the clip only
  matters outside 1e-4 .. 1e4 m).

  UniDepth V2 (ONNX exports in UniDepth/models/unidepth-v2 at the top of
  the source tree). Pre- and post-processing follow model_meta.json and
  the reference consumer
  UniDepth/unidepth-export/scripts/infer_onnx.py; the functions below
  marked "from infer_onnx.py" are copied unchanged. With --fpx the
  image+camera export is used, so the focal length conditions the network
  instead of rescaling its output. The model's "confidence" is
  exp(estimated scale-invariant log error): larger = less reliable, and only
  meaningful within one image. It is mapped to the contract as
  conf = exp(-max(0, log c - median(log c))): 1 for pixels at or below the
  image's median error, falling off above it.
"""

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import tifffile

# defaults relative to the top of the source tree, two levels above this file
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEPTHPRO_DIR = os.environ.get("DEPTHPRO_DIR", os.path.join(ROOT, "models", "depthpro-onnx", "onnx"))
UNIDEPTH_DIR = os.environ.get("UNIDEPTH_DIR", os.path.join(ROOT, "UniDepth", "models", "unidepth-v2"))

DEPTHPRO_FILES = {"fp32": "model.onnx", "fp16": "model_fp16.onnx",
                  "int8": "model_int8.onnx", "q4": "model_q4.onnx"}
UNIDEPTH_SIZES = {"unidepth-s": "vits", "unidepth-b": "vitb", "unidepth-l": "vitl"}

# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_srgb(path):
    """Image as float32 HxWx3 in 0..255 sRGB-encoded code values. 16-bit
    inputs keep their precision instead of being quantised to 8 bit."""
    if path.lower().endswith((".tif", ".tiff")):
        a = tifffile.imread(path)
    else:
        a = cv2.imread(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
        if a is None:
            raise SystemExit(f"cannot read {path}")
        a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB) if a.ndim == 3 else a
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    a = a[..., :3]
    scale = {np.dtype(np.uint8): 1.0, np.dtype(np.uint16): 255.0 / 65535.0}.get(a.dtype)
    if scale is None:
        raise SystemExit(f"unsupported sample type {a.dtype}")
    return a.astype(np.float32) * np.float32(scale)


def to_grid(rgb, grid):
    H, W = rgb.shape[:2]
    s = min(1.0, grid / max(H, W))
    gw, gh = max(1, round(W * s)), max(1, round(H * s))
    if (gw, gh) == (W, H):
        return rgb.copy()
    return cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA)


def write_pfm(path, a):
    """Single-channel float32 PFM (little-endian, rows bottom-to-top)."""
    a = np.asarray(a, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"Pf\n%d %d\n-1.0\n" % (a.shape[1], a.shape[0]))
        f.write(np.ascontiguousarray(a[::-1]).astype("<f4").tobytes())


def read_pfm(path):
    with open(path, "rb") as f:
        kind = f.readline().strip()
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        a = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4")
    c = 3 if kind == b"PF" else 1
    a = a.reshape(h, w, c) if c == 3 else a.reshape(h, w)
    return a[::-1].copy()


def exif_focal(path, W, H, sensor_width_mm=None):
    """f_px for the full image. With a sensor width (long side, mm):
    f_mm * max(W, H) / sensor_width_mm. Otherwise from the 35 mm equivalent
    focal length, which is defined on the diagonal:
    f35 * hypot(W, H) / hypot(36, 24). This holds for any aspect ratio and
    orientation; deriving a sensor width as 36 * f / f35 is only right for
    3:2 sensors (4 % off for the 4:3 phone images)."""
    out = subprocess.run(["exiftool", "-j", "-n", "-FocalLength", "-FocalLengthIn35mmFormat", path],
                         capture_output=True, text=True, check=True)
    tags = json.loads(out.stdout)[0]
    f_mm = tags.get("FocalLength")
    f35 = tags.get("FocalLengthIn35mmFormat")
    info = {"focal_mm": f_mm, "f35_mm": f35, "sensor_width_mm": sensor_width_mm}
    if f_mm and sensor_width_mm:
        return f_mm * max(W, H) / sensor_width_mm, info
    if f35:
        return f35 * math.hypot(W, H) / math.hypot(36.0, 24.0), info
    return None, info


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------


def make_session(model_path, provider, threads=0):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.log_severity_level = 3
    prov = ["CPUExecutionProvider"]
    if provider == "cuda":
        # settings from infer_onnx.py: no TF32 (fp32 results within ~1e-5 of
        # the CPU) and no exhaustive cuDNN search (it asked for tens of GB of
        # workspace at some input sizes)
        prov = [("CUDAExecutionProvider", {"use_tf32": 0, "cudnn_conv_algo_search": "DEFAULT"}),
                "CPUExecutionProvider"]
    sess = ort.InferenceSession(model_path, so, providers=prov)
    if provider == "cuda" and sess.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("CUDA execution provider not available")
    return sess


# ---------------------------------------------------------------------------
# Depth Pro
# ---------------------------------------------------------------------------


class DepthPro:
    def __init__(self, dtype, provider, threads):
        path = os.path.join(DEPTHPRO_DIR, DEPTHPRO_FILES[dtype])
        self.sess = make_session(path, provider, threads)
        self.files = [path] + ([path + "_data"] if os.path.exists(path + "_data") else [])

    def run(self, grid_rgb, fpx_grid=None):
        x = (grid_rgb / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
        depth, f = self.sess.run(["predicted_depth", "focallength_px"], {"pixel_values": x})
        depth = depth[0].astype(np.float32)
        f_model = float(np.asarray(f).ravel()[0])
        f_used = f_model
        if fpx_grid:
            depth *= np.float32(fpx_grid / f_model)
            f_used = fpx_grid
        return {"depth": depth, "confidence": np.ones_like(depth), "f_model_grid": f_model,
                "f_grid": f_used, "net_hw": [1536, 1536]}


# ---------------------------------------------------------------------------
# UniDepth V2: geometry functions copied unchanged from infer_onnx.py
# ---------------------------------------------------------------------------


def _bilinear_taps(n_in, n_out):  # from infer_onnx.py
    f32 = np.float32
    scale = float(f32(n_in) / f32(n_out))
    src = (scale * (np.arange(n_out, dtype=np.float64) + 0.5) - 0.5).astype(f32)
    src = np.maximum(src, f32(0.0))
    i0 = np.minimum(src.astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w1 = (src - i0.astype(f32)).astype(f32)
    w0 = (f32(1.0) - w1).astype(f32)
    return i0, i1, w0, w1


def resize_bilinear(a, out_h, out_w):  # from infer_onnx.py
    c, h, w = a.shape
    if (h, w) == (out_h, out_w):
        return a.copy()
    i0, i1, w0, w1 = _bilinear_taps(w, out_w)
    a = a[:, :, i0] * w0 + a[:, :, i1] * w1
    i0, i1, w0, w1 = _bilinear_taps(h, out_h)
    a = a[:, i0, :] * w0[:, None] + a[:, i1, :] * w1[:, None]
    return a.astype(np.float32)


def upstream_fit(H, W, meta, level=None):  # from infer_onnx.py
    pre = meta["preprocessing"]
    r_lo, r_hi = pre["ratio_bounds"]
    p_lo, p_hi = pre["pixels_bounds"]
    mult = pre["shape_multiple"]
    if level is not None:
        step = (p_hi - p_lo) / 10
        p_lo, p_hi = p_lo + level * step, p_lo + (level + 1) * step
    ar = W / H
    target_ar = min(r_hi, max(r_lo, ar))
    if ar > target_ar:
        Hp, Wp = int(W / target_ar), W
        pt = (Hp - H) // 2
        pad = (0, 0, pt, Hp - H - pt)
    else:
        Hp, Wp = H, int(H * target_ar)
        pl = (Wp - W) // 2
        pad = (pl, Wp - W - pl, 0, 0)
    n = Hp * Wp
    target = min(p_hi, max(p_lo, n))
    f = (target / n) ** 0.5
    h = math.ceil(int(Hp * f) / mult) * mult
    w = math.ceil(int(Wp * f) / mult) * mult
    return {"pad": pad, "padded": (Hp, Wp), "net": (h, w), "scale_xy": (f, f)}


def unidepth_prepare(rgb, meta, level=None, K=None):  # prepare() from infer_onnx.py, dynamic branch
    spec = meta["inputs"]["image"]
    H, W = rgb.shape[:2]
    x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    x = (x - np.asarray(spec["mean"], np.float32)[:, None, None]) / np.asarray(spec["std"], np.float32)[:, None, None]
    fit = upstream_fit(H, W, meta, level)
    l, r, t, b = fit["pad"]
    x = np.pad(x, ((0, 0), (t, b), (l, r)), constant_values=0.0)
    x = resize_bilinear(x, *fit["net"])
    if K is not None:
        K = K.astype(np.float64).copy()
        K[0, 2] += l
        K[1, 2] += t
        K[:2, :] *= fit["scale_xy"][0]
    Kn = None if K is None else K.astype(np.float32)[None]
    return x[None].astype(np.float32), Kn, fit


def unidepth_restore(a, fit):  # restore() from infer_onnx.py, dynamic branch
    Hp, Wp = fit["padded"]
    a = resize_bilinear(a, Hp, Wp)
    l, r, t, b = fit["pad"]
    return a[:, t:Hp - b, l:Wp - r]


def unidepth_restore_intrinsics(Kn, fit):  # restore_intrinsics() from infer_onnx.py, dynamic branch
    K = Kn.astype(np.float64).copy()
    f = fit["scale_xy"][0]
    K[:2, :] /= f
    K[2, 2] = 1.0
    K[0, 2] -= fit["pad"][0]
    K[1, 2] -= fit["pad"][2]
    return K


class UniDepth:
    def __init__(self, size, dtype, provider, threads, with_camera):
        variant = f"{'cam' if with_camera else 'image'}_dyn_{dtype}"
        d = os.path.join(UNIDEPTH_DIR, UNIDEPTH_SIZES[size], variant)
        with open(os.path.join(d, "model_meta.json")) as f:
            self.meta = json.load(f)
        if self.meta["shape_mode"] != "dynamic":
            raise SystemExit(f"{d}: only the dynamic-shape exports are supported")
        path = os.path.join(d, self.meta["file"])
        self.sess = make_session(path, provider, threads)
        self.files = [path]
        self.with_camera = with_camera

    def run(self, grid_rgb, fpx_grid=None):
        gh, gw = grid_rgb.shape[:2]
        K = None
        if self.with_camera:
            K = np.array([[fpx_grid, 0, gw / 2], [0, fpx_grid, gh / 2], [0, 0, 1]], np.float64)
        x, Kn, fit = unidepth_prepare(grid_rgb, self.meta, None, K)
        feed = {"image": x}
        if Kn is not None:
            feed["K"] = Kn
        names = [o.name for o in self.sess.get_outputs()]
        out = dict(zip(names, self.sess.run(None, feed)))
        depth = unidepth_restore(out["depth"][0], fit)[0]
        logc = np.log(np.maximum(unidepth_restore(out["confidence"][0], fit)[0], 1e-30))
        conf = np.exp(-np.maximum(0.0, logc - np.median(logc))).astype(np.float32)
        K_est = unidepth_restore_intrinsics(out["intrinsics"][0], fit)
        f_model = float(0.5 * (K_est[0, 0] + K_est[1, 1]))
        return {"depth": depth.astype(np.float32), "confidence": conf, "f_model_grid": f_model,
                "f_grid": fpx_grid if fpx_grid else f_model, "net_hw": list(fit["net"]),
                "raw_logconf_median": float(np.median(logc))}


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--out", required=True, help="depth PFM path")
    ap.add_argument("--model", required=True, choices=["depthpro", *UNIDEPTH_SIZES])
    ap.add_argument("--dtype", default="fp32", help="depthpro: fp32|fp16|int8|q4; unidepth: fp32|fp16|int8")
    ap.add_argument("--fpx", help="focal length in full-image pixels, or 'exif'")
    ap.add_argument("--exif-from", help="file to read EXIF from (default: the input)")
    ap.add_argument("--sensor-width", type=float, help="sensor width in mm for --fpx exif")
    ap.add_argument("--grid", type=int, default=1536, help="longest side of the depth grid")
    ap.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--runs", type=int, default=1, help="inference runs; timing reports the first and the median of the rest")
    a = ap.parse_args()

    rgb = load_srgb(a.input)
    H, W = rgb.shape[:2]
    grid = to_grid(rgb, a.grid)
    gh, gw = grid.shape[:2]
    grid_scale = gw / W

    exif_f, exif_info = exif_focal(a.exif_from or a.input, W, H, a.sensor_width)
    fpx_full, f_source = None, "model"
    if a.fpx == "exif":
        if exif_f is None:
            raise SystemExit("no usable EXIF focal length: pass --fpx N")
        fpx_full, f_source = exif_f, "exif"
    elif a.fpx:
        fpx_full, f_source = float(a.fpx), "user"
    fpx_grid = fpx_full * grid_scale if fpx_full else None

    t0 = time.perf_counter()
    if a.model == "depthpro":
        if a.dtype not in DEPTHPRO_FILES:
            raise SystemExit(f"depthpro dtype must be one of {list(DEPTHPRO_FILES)}")
        model = DepthPro(a.dtype, a.provider, a.threads)
    else:
        model = UniDepth(a.model, a.dtype, a.provider, a.threads, with_camera=fpx_grid is not None)
    t_load = time.perf_counter() - t0

    times = []
    for _ in range(max(1, a.runs)):
        t0 = time.perf_counter()
        r = model.run(grid, fpx_grid)
        times.append(time.perf_counter() - t0)

    base = a.out[:-4] if a.out.lower().endswith(".pfm") else a.out
    write_pfm(a.out, r["depth"])
    write_pfm(base + ".conf.pfm", r["confidence"])
    d = r["depth"]
    info = {
        "input": os.path.abspath(a.input),
        "model": a.model, "dtype": a.dtype, "provider": model.sess.get_providers()[0],
        "model_files": model.files,
        "image_wh": [W, H], "grid_wh": [gw, gh], "net_hw": r["net_hw"],
        "depth_definition": "z-depth, metres",
        "f_px": r["f_grid"] / grid_scale, "f_px_source": f_source,
        "f_px_model": r["f_model_grid"] / grid_scale,
        "f_px_exif": exif_f, "exif": exif_info,
        "depth_m": {"min": float(d.min()), "p1": float(np.percentile(d, 1)), "median": float(np.median(d)),
                    "p99": float(np.percentile(d, 99)), "max": float(d.max())},
        "time_s": {"session_load": t_load, "first_run": times[0],
                   "warm_median": float(np.median(times[1:])) if len(times) > 1 else None},
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    if "raw_logconf_median" in r:
        info["unidepth_logconf_median"] = r["raw_logconf_median"]
    with open(base + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("model", "dtype", "provider", "grid_wh", "f_px", "f_px_exif",
                                           "depth_m", "time_s", "peak_rss_mb")}))


if __name__ == "__main__":
    sys.exit(main())
