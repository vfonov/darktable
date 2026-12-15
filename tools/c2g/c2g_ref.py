"""Numpy reference implementations used to validate src/iop/c2g_core.h.

These are slow, straightforward transcriptions of the papers / reference code.
They are used only by the tests and the comparison scripts.
"""
import functools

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


# --------------------------------------------------------------------------
# hashing (must match c2g_splitmix64 / c2g_hash4 in c2g_core.h)
# --------------------------------------------------------------------------
_M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def hash4(a, b, c, d):
    h = splitmix64(a & _M64)
    h = splitmix64(h ^ (b & _M64))
    h = splitmix64(h ^ (c & _M64))
    return splitmix64(h ^ (d & _M64))


# --------------------------------------------------------------------------
# global methods (rtcpd: Lu/Xu/Jia 2012 real-time; gcs: GcsDecolor2, Eq. 18)
# --------------------------------------------------------------------------
GLOBAL_SEED = 0x6332672d676c6f62


def area_matrix(n, m):
    """m x n matrix averaging n samples into m cells with exact overlap areas."""
    A = np.zeros((m, n))
    for o in range(m):
        a, b = o * n / m, (o + 1) * n / m
        for i in range(int(np.floor(a)), min(int(np.ceil(b)), n)):
            A[o, i] = max(0.0, min(b, i + 1) - max(a, i)) * m / n
    return A


def downsample_area(rgb, ow, oh):
    h, w = rgb.shape[:2]
    Ay, Ax = area_matrix(h, oh), area_matrix(w, ow)
    tmp = np.tensordot(Ay, rgb, axes=(1, 0))            # oh x w x 3
    return np.tensordot(tmp, Ax, axes=(1, 1)).transpose(0, 2, 1)  # oh x ow x 3


def candidates():
    return np.array([(r / 10, g / 10, (10 - r - g) / 10) for r in range(11) for g in range(11 - r)])


@functools.lru_cache(maxsize=None)
def _global_pairs_cached(w, h, seed):
    idx = np.arange(w * h).reshape(h, w)
    pa = [idx[:, :-1].ravel(), idx[:-1, :].ravel()]
    pb = [idx[:, 1:].ravel(), idx[1:, :].ravel()]
    n = w * h
    rnd = np.array([hash4(seed, i, 0, 0) % n for i in range(n)])
    rnd = np.where(rnd == np.arange(n), (rnd + 1) % n, rnd)
    pa.append(np.arange(n))
    pb.append(rnd)
    return np.concatenate(pa), np.concatenate(pb)


def global_pairs(w, h, seed=GLOBAL_SEED):
    pa, pb = _global_pairs_cached(w, h, seed)
    return pa.copy(), pb.copy()


def rtcpd_energy(enc, delta, pa, pb, w, sigma=0.05):
    dg = (enc[pa] - enc[pb]) @ w
    a = (dg - delta) ** 2 / (2 * sigma ** 2)
    b = (dg + delta) ** 2 / (2 * sigma ** 2)
    return np.sum(-np.logaddexp(-a, -b))


def gcs_objective(enc, pa, pb, w, eps=0.25):
    dg = np.abs((enc[pa] - enc[pb]) @ w)[:, None]
    di = np.abs(enc[pa] - enc[pb]) + eps
    return -np.sum(2 * di * dg / (di ** 2 + dg ** 2))


def global_estimate(rgb_lin, variant="rtcpd", encoding="perceptual", m=SRGB_TO_XYZ, size=64,
                    pair_threshold=None):
    """Returns (weights, objective, all candidate objectives)."""
    h, w = rgb_lin.shape[:2]
    ow, oh = min(size, w), min(size, h)
    small = downsample_area(np.asarray(rgb_lin, np.float64), ow, oh).reshape(-1, 3)
    enc = srgb_oetf(small) if encoding == "perceptual" else small
    lab = rgb_to_lab(small, m)
    pa, pb = global_pairs(ow, oh)
    thr = (0.07 if variant == "gcs" else 0.0) if pair_threshold is None else pair_threshold
    if thr > 0:
        keep = np.linalg.norm(enc[pa] - enc[pb], axis=1) >= thr
        pa, pb = pa[keep], pb[keep]
    delta = np.linalg.norm(lab[pa] - lab[pb], axis=1) / 100.0
    cand = candidates()
    if variant == "gcs":
        objs = np.array([gcs_objective(enc, pa, pb, c) for c in cand])
    else:
        objs = np.array([rtcpd_energy(enc, delta, pa, pb, c) for c in cand])
    best = int(np.argmin(objs))
    return cand[best], objs[best], objs


# --------------------------------------------------------------------------
# Gradient domain (Farup 2018), explicit reference scheme. Independent of the
# C code: eigen-decomposition with numpy.linalg.eigh. Unsmoothed tensor
# (sigma = 0), forward differences zero on the last column/row, backward
# divergence as their exact negative transpose, c = L*/100, clip each step.
# lambda is in units where white = 1 (metric / 100), per pixel at scale 1.

def _grad_fwd(u):
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]
    gy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    return gx, gy


def _div_bwd(qx, qy):
    """-(G^T q) for the masked forward gradient G."""
    d = np.zeros_like(qx)
    d[:, :-1] += qx[:, :-1]
    d[:, 1:] -= qx[:, :-1]
    d[:-1, :] += qy[:-1, :]
    d[1:, :] -= qy[:-1, :]
    return d


def gradient_fields(rgb_lin, metric="din99", magnitude=0, kappa=1e4, dform=0, strength=1.0,
                    diffusion=0, m=SRGB_TO_XYZ):
    lab = rgb_to_lab(rgb_lin, m)
    u = lab_to_din99(lab) if metric == "din99" else lab
    u = np.moveaxis(u / 100.0, -1, 0)
    L = lab[..., 0] / 100.0
    gx, gy = _grad_fwd(u)
    S = np.empty(L.shape + (2, 2))
    S[..., 0, 0] = (gx * gx).sum(0)
    S[..., 0, 1] = S[..., 1, 0] = (gx * gy).sum(0)
    S[..., 1, 1] = (gy * gy).sum(0)
    lam, E = np.linalg.eigh(S)  # ascending
    l2 = np.maximum(lam[..., 0], 0.0)
    l1 = np.maximum(lam[..., 1], 0.0)
    e1 = E[..., :, 1]
    glx, gly = _grad_fwd(L)
    sgn = np.where(e1[..., 0] * glx + e1[..., 1] * gly < 0, -1.0, 1.0)
    e1 = e1 * sgn[..., None]
    mag = np.sqrt(np.maximum(l1 - l2, 0.0) if magnitude else l1)
    vx = glx + strength * (e1[..., 0] * mag - gx[0])
    vy = gly + strength * (e1[..., 1] * mag - gy[0])
    if diffusion:
        d11, d12, d22 = np.ones_like(L), np.zeros_like(L), np.ones_like(L)
    else:
        def dfun(lmb):
            return 1.0 / (1.0 + kappa * (lmb * lmb if dform else lmb))
        da, db = dfun(l1), dfun(l2)
        ex, ey = e1[..., 0], e1[..., 1]
        d11 = da * ex * ex + db * ey * ey
        d12 = (da - db) * ex * ey
        d22 = da * ey * ey + db * ex * ex
    return L, vx, vy, d11, d12, d22


def gradient_explicit(rgb_lin, nit, dt=0.25, **kw):
    """Explicit Euler (paper / colourlab c2g_diffusion); returns linear Y."""
    c, vx, vy, d11, d12, d22 = gradient_fields(rgb_lin, **kw)
    c = c.copy()
    for _ in range(nit):
        gx, gy = _grad_fwd(c)
        gx -= vx
        gy -= vy
        c += dt * _div_bwd(d11 * gx + d12 * gy, d12 * gx + d22 * gy)
        np.clip(c, 0.0, 1.0, out=c)
    return y_from_lstar(100.0 * c)
