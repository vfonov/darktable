"""darktable-cli helpers for the c2g integration tests.

Always uses a throwaway configdir (never the user's library)."""
import os
import shutil
import subprocess
import sys

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, TOOLS)

PREFIX = os.environ.get("C2G_DT_PREFIX", "/opt/darktable-c2g")
CLI = os.path.join(PREFIX, "bin", "darktable-cli")
CONFIGDIR = os.environ.get("C2G_DT_CONFIGDIR", "/tmp/dt-c2g-test")
RAWS = os.environ.get("C2G_TEST_IMAGES", "/test-images")
assert "/tmp/" in CONFIGDIR or CONFIGDIR.startswith("/tmp"), "configdir must be a throwaway directory"

# Rec.709 -> Rec.2020 (D65), ITU-R BT.2087
REC709_TO_REC2020 = np.array([[0.6274040, 0.3292820, 0.0433136],
                              [0.0690970, 0.9195400, 0.0113612],
                              [0.0163916, 0.0880132, 0.8955950]])

# Bradford D65 -> D50 (as LittleCMS adapts profile matrices to the D50 PCS).
# darktable's working-profile Y is therefore BRADFORD_D65_D50[1] @ M(D65).
BRADFORD_D65_D50 = np.array([[1.0478112, 0.0228866, -0.0501270],
                             [0.0295424, 0.9904844, -0.0170491],
                             [-0.0092345, 0.0150436, 0.7521316]])


def reset_configdir():
    shutil.rmtree(CONFIGDIR, ignore_errors=True)


def export(src, xmp_path, out, icc="LIN_REC709", width=None, height=None, hq=True, opencl=False,
           extra_conf=(), debug=(), check=True):
    """Export src with the XMP as a float32 uncompressed TIFF; returns (array, stderr)."""
    if os.path.exists(out):
        os.remove(out)
    cmd = [CLI, src, xmp_path, out, "--icc-type", icc, "--hq", "true" if hq else "false",
           "--apply-custom-presets", "false"]
    if width:
        cmd += ["--width", str(width)]
    if height:
        cmd += ["--height", str(height)]
    cmd += ["--core", "--configdir", CONFIGDIR,
            "--conf", "plugins/imageio/format/tiff/bpp=32",
            "--conf", "plugins/imageio/format/tiff/compress=0"]
    if not opencl:
        cmd += ["--disable-opencl"]
    for c in extra_conf:
        cmd += ["--conf", c]
    for d in debug:
        cmd += ["-d", d]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and (p.returncode != 0 or not os.path.exists(out)):
        raise RuntimeError(f"darktable-cli failed ({p.returncode}):\n{' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return tifffile.imread(out).astype(np.float64), p.stdout + p.stderr


def area_downsample(img, f):
    """Box-average by an integer factor (crops the remainder)."""
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    a = img[:h, :w]
    return a.reshape(h // f, f, w // f, f, *a.shape[2:]).mean(axis=(1, 3))


def resize_area(img, oh, ow):
    """Exact area resampling to (oh, ow) (separable)."""
    import c2g_ref as ref
    Ay = ref.area_matrix(img.shape[0], oh)
    Ax = ref.area_matrix(img.shape[1], ow)
    return np.einsum("ij,jk...->ik...", Ay, np.einsum("ij,kj...->ki...", Ax, img))


def lstar(y):
    import c2g_ref as ref
    return ref.lstar_from_y(np.clip(y, 0, None))
