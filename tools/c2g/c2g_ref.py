"""Numpy reference implementations used to validate src/iop/c2g_core.h.

These are slow, straightforward transcriptions of the papers / reference code.
They are used only by the tests and the comparison scripts.
"""
import numpy as np

# linear sRGB (Rec.709 primaries), D65 white -- IEC 61966-2-1
SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)
WHITE_D65 = SRGB_TO_XYZ.sum(axis=1)

_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


def srgb_oetf(x):
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    y = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return np.copysign(y, x)


def srgb_eotf(x):
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    y = np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))
    return np.copysign(y, x)


def _f(t):
    return np.where(t > _EPS, np.cbrt(t), (_KAPPA * t + 16.0) / 116.0)


def _finv(f):
    f3 = f ** 3
    return np.where(f3 > _EPS, f3, (116.0 * f - 16.0) / _KAPPA)


def rgb_to_lab(rgb, m=SRGB_TO_XYZ):
    """Linear RGB (..., 3) -> CIELAB, white = XYZ of RGB (1,1,1)."""
    white = m.sum(axis=1)
    xyz = np.asarray(rgb, dtype=np.float64) @ m.T / white
    f = _f(xyz)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab, m=SRGB_TO_XYZ):
    white = m.sum(axis=1)
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    xyz = np.stack([_finv(fx), _finv(fy), _finv(fz)], axis=-1) * white
    return xyz @ np.linalg.inv(m).T


def linear_srgb_to_lab(rgb):
    return rgb_to_lab(rgb, SRGB_TO_XYZ)


def lab_to_linear_srgb(lab):
    return lab_to_rgb(lab, SRGB_TO_XYZ)


def lch_to_lab(L, C, h_deg):
    h = np.radians(h_deg)
    return np.stack(np.broadcast_arrays(L, C * np.cos(h), C * np.sin(h)), axis=-1).astype(np.float64)


def lstar_from_y(y):
    return 116.0 * _f(np.asarray(y, dtype=np.float64)) - 16.0


def y_from_lstar(L):
    return _finv((np.asarray(L, dtype=np.float64) + 16.0) / 116.0)


def max_chroma(L, h_deg, lo=0.0, hi=200.0, iters=40):
    """Largest chroma at (L, h) that stays inside the [0,1] linear sRGB cube."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rgb = lab_to_linear_srgb(lch_to_lab(L, mid, h_deg))
        if np.all(rgb >= 0.0) and np.all(rgb <= 1.0):
            lo = mid
        else:
            hi = mid
    return lo


def lab_to_din99(lab):
    """DIN99 as in Farup's colourlab (space.din99)."""
    lab = np.asarray(lab, dtype=np.float64)
    c16, s16 = np.cos(np.radians(16.0)), np.sin(np.radians(16.0))
    e = lab[..., 1] * c16 + lab[..., 2] * s16
    f = 0.7 * (-lab[..., 1] * s16 + lab[..., 2] * c16)
    C = np.hypot(e, f)
    Cp = np.log1p(0.045 * C) / 0.045
    scale = np.divide(Cp, C, out=np.ones_like(C), where=C > 0)
    L99 = 105.51 * np.log1p(0.0158 * lab[..., 0])
    return np.stack([L99, e * scale, f * scale], axis=-1)
