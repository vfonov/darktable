/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

/*
 * c2g_core.h: colour-to-gray algorithms, plain C99, no darktable dependencies.
 *
 * Shared by the darktable module (src/iop/c2g.c) and the standalone
 * prototype/CLI (tools/c2g/c2g_cli.c), so both run exactly the same code.
 *
 * Buffers are interleaved float RGB with a caller-given channel stride
 * (3 for the CLI, 4 for darktable). Values are linear in the working space
 * unless stated otherwise.
 */

#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define C2G_INLINE static inline

/* ------------------------------------------------------------------------ */
/* sRGB-like transfer function (IEC 61966-2-1), odd-symmetric for negatives */
/* ------------------------------------------------------------------------ */

C2G_INLINE float c2g_srgb_oetf(const float x)
{
  const float a = fabsf(x);
  const float y = a <= 0.0031308f ? 12.92f * a : 1.055f * powf(a, 1.0f / 2.4f) - 0.055f;
  return copysignf(y, x);
}

C2G_INLINE float c2g_srgb_eotf(const float x)
{
  const float a = fabsf(x);
  const float y = a <= 0.04045f ? a / 12.92f : powf((a + 0.055f) / 1.055f, 2.4f);
  return copysignf(y, x);
}

#define C2G_PI 3.14159265358979323846

/* ------------------------------------------------------------------------ */
/* Colour space description: RGB -> XYZ matrix of the working space.          */
/* The Lab reference white is taken as XYZ of RGB (1,1,1), so neutral input   */
/* has a = b = 0 whatever the matrix adaptation (D50 in darktable, D65 for    */
/* plain sRGB).                                                               */
/* ------------------------------------------------------------------------ */

typedef struct c2g_colorspace_t
{
  float rgb_to_xyz[3][3];
  float white[3];     /* XYZ of RGB (1,1,1) */
  float inv_white[3];
} c2g_colorspace_t;

/* linear sRGB / Rec.709 primaries, D65 white (IEC 61966-2-1) */
static const float c2g_srgb_to_xyz_d65[3][3] = { { 0.4124564f, 0.3575761f, 0.1804375f },
                                                 { 0.2126729f, 0.7151522f, 0.0721750f },
                                                 { 0.0193339f, 0.1191920f, 0.9503041f } };

C2G_INLINE void c2g_colorspace_init(c2g_colorspace_t *cs, const float m[3][3])
{
  for(int r = 0; r < 3; r++)
  {
    cs->white[r] = 0.0f;
    for(int c = 0; c < 3; c++)
    {
      cs->rgb_to_xyz[r][c] = m[r][c];
      cs->white[r] += m[r][c];
    }
    cs->inv_white[r] = 1.0f / cs->white[r];
  }
}

/* relative luminance Y of a linear RGB triplet, normalised so white = 1 */
C2G_INLINE float c2g_luminance(const c2g_colorspace_t *cs, const float rgb[3])
{
  return (cs->rgb_to_xyz[1][0] * rgb[0] + cs->rgb_to_xyz[1][1] * rgb[1] + cs->rgb_to_xyz[1][2] * rgb[2])
         * cs->inv_white[1];
}

C2G_INLINE float c2g_lab_f(const float t)
{
  const float eps = 216.0f / 24389.0f, kappa = 24389.0f / 27.0f;
  return t > eps ? cbrtf(t) : (kappa * t + 16.0f) / 116.0f;
}

C2G_INLINE float c2g_lab_f_inv(const float f)
{
  const float eps = 216.0f / 24389.0f, kappa = 24389.0f / 27.0f;
  const float f3 = f * f * f;
  return f3 > eps ? f3 : (116.0f * f - 16.0f) / kappa;
}

/* CIE L* (0..100) from relative luminance (white = 1) and back */
C2G_INLINE float c2g_lstar_from_y(const float y)
{
  return 116.0f * c2g_lab_f(y) - 16.0f;
}

C2G_INLINE float c2g_y_from_lstar(const float l)
{
  return c2g_lab_f_inv((l + 16.0f) / 116.0f);
}

C2G_INLINE void c2g_rgb_to_lab(const c2g_colorspace_t *cs, const float rgb[3], float lab[3])
{
  float f[3];
  for(int r = 0; r < 3; r++)
  {
    const float v = cs->rgb_to_xyz[r][0] * rgb[0] + cs->rgb_to_xyz[r][1] * rgb[1] + cs->rgb_to_xyz[r][2] * rgb[2];
    f[r] = c2g_lab_f(v * cs->inv_white[r]);
  }
  lab[0] = 116.0f * f[1] - 16.0f;
  lab[1] = 500.0f * (f[0] - f[1]);
  lab[2] = 200.0f * (f[1] - f[2]);
}

/* DIN99 (Euclidean Delta E99), as in Farup's colourlab space.din99:
 *   L99 = 105.51 ln(1 + 0.0158 L*)
 *   e = a cos16 + b sin16,  f = 0.7 (-a sin16 + b cos16)
 *   C99 = ln(1 + 0.045 C) / 0.045, applied as a radial scale on (e, f) */
C2G_INLINE void c2g_lab_to_din99(const float lab[3], float din[3])
{
  const float c16 = 0.96126169593831886f, s16 = 0.27563735581699916f;
  const float e = lab[1] * c16 + lab[2] * s16;
  const float f = 0.7f * (-lab[1] * s16 + lab[2] * c16);
  const float C = sqrtf(e * e + f * f);
  const float scale = C > 0.0f ? logf(1.0f + 0.045f * C) / (0.045f * C) : 1.0f;
  din[0] = 105.51f * logf(1.0f + 0.0158f * lab[0]);
  din[1] = e * scale;
  din[2] = f * scale;
}

/* ------------------------------------------------------------------------ */
/* Buffer helpers. `stride` is the number of floats per pixel (3 or 4).      */
/* ------------------------------------------------------------------------ */

C2G_INLINE void c2g_luminance_buf(const c2g_colorspace_t *cs, const float *rgb, const int stride,
                                  const size_t npix, float *Y)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < npix; k++) Y[k] = c2g_luminance(cs, rgb + k * stride);
}

/* Write the final gray into channels 0..2 of `out` (other channels untouched).
 * gray and Y are linear; strength blends Y (0) -> gray (1). */
C2G_INLINE void c2g_output_gray(float *out, const int stride, const size_t npix, const float *gray,
                                const float *Y, const float strength)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < npix; k++)
  {
    const float g = Y[k] + strength * (gray[k] - Y[k]);
    out[k * stride + 0] = out[k * stride + 1] = out[k * stride + 2] = g;
  }
}

/* ------------------------------------------------------------------------ */
/* Stateless hashing (splitmix64). Used wherever randomness is needed, so   */
/* results depend only on (seed, coordinates, indices), never on call order */
/* or tiling.                                                               */
/* ------------------------------------------------------------------------ */

C2G_INLINE uint64_t c2g_splitmix64(uint64_t x)
{
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

C2G_INLINE uint64_t c2g_hash4(const uint64_t a, const uint64_t b, const uint64_t c, const uint64_t d)
{
  uint64_t h = c2g_splitmix64(a);
  h = c2g_splitmix64(h ^ b);
  h = c2g_splitmix64(h ^ c);
  return c2g_splitmix64(h ^ d);
}

/* uniform float in [0,1) from a hash */
C2G_INLINE float c2g_hash_to_unit(const uint64_t h)
{
  return (float)(h >> 40) * (1.0f / 16777216.0f);
}

/* ------------------------------------------------------------------------ */
/* Exact area-average downsample of a strided RGB buffer to ow x oh (3 ch). */
/* ------------------------------------------------------------------------ */

/* weights of source samples [0,n) contributing to output cell o of m cells */
C2G_INLINE void c2g__area_span(const int n, const int m, const int o, int *i0, int *i1)
{
  const double a = (double)o * n / m, b = (double)(o + 1) * n / m;
  *i0 = (int)floor(a);
  *i1 = (int)ceil(b);
  if(*i1 > n) *i1 = n;
}

C2G_INLINE double c2g__area_weight(const int n, const int m, const int o, const int i)
{
  const double a = (double)o * n / m, b = (double)(o + 1) * n / m;
  const double lo = a > i ? a : i, hi = b < i + 1 ? b : i + 1;
  return hi > lo ? (hi - lo) * m / n : 0.0;
}

C2G_INLINE void c2g_downsample_area(const float *in, const int w, const int h, const int stride, const int ow,
                                    const int oh, float *out)
{
  double *tmp = (double *)malloc(sizeof(double) * 3 * (size_t)ow * h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int y = 0; y < h; y++)
    for(int ox = 0; ox < ow; ox++)
    {
      int x0, x1;
      c2g__area_span(w, ow, ox, &x0, &x1);
      double acc[3] = { 0.0, 0.0, 0.0 };
      for(int x = x0; x < x1; x++)
      {
        const double wt = c2g__area_weight(w, ow, ox, x);
        const float *p = in + ((size_t)y * w + x) * stride;
        for(int c = 0; c < 3; c++) acc[c] += wt * p[c];
      }
      for(int c = 0; c < 3; c++) tmp[3 * ((size_t)y * ow + ox) + c] = acc[c];
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int oy = 0; oy < oh; oy++)
  {
    int y0, y1;
    c2g__area_span(h, oh, oy, &y0, &y1);
    for(int ox = 0; ox < ow; ox++)
    {
      double acc[3] = { 0.0, 0.0, 0.0 };
      for(int y = y0; y < y1; y++)
      {
        const double wt = c2g__area_weight(h, oh, oy, y);
        for(int c = 0; c < 3; c++) acc[c] += wt * tmp[3 * ((size_t)y * ow + ox) + c];
      }
      for(int c = 0; c < 3; c++) out[3 * ((size_t)oy * ow + ox) + c] = (float)acc[c];
    }
  }
  free(tmp);
}

/* ------------------------------------------------------------------------ */
/* Global methods: one image-wide linear mix gray = wr R + wg G + wb B.      */
/*                                                                          */
/*  rtcpd: Lu, Xu & Jia, "Real-time Contrast Preserving Decolorization",    */
/*         SIGGRAPH Asia 2012 technical brief. Bimodal energy               */
/*         E(w) = -sum log(exp(-(dg-d)^2/2s^2) + exp(-(dg+d)^2/2s^2)),      */
/*         d = CIELAB Delta E / 100, s = 0.05, minimised over 66 candidates.*/
/*  gcs:   Liu et al., "GcsDecolor", IEEE TIP 24(9) 2015, GcsDecolor2       */
/*         (discrete search), Eq. 18:                                       */
/*         Gcs(w) = -sum_pairs sum_c 2(|dI_c|+e)|dg| / ((|dI_c|+e)^2+dg^2), */
/*         e = 0.25; pairs with RGB distance < 0.07 are removed; minimised. */
/*                                                                          */
/* Both work on a 64x64 area-averaged copy, with 4-neighbour pairs plus one */
/* random partner per pixel (fixed seed). Mixing happens on the encoded RGB */
/* (sRGB transfer if encoding = perceptual) and the result is decoded.      */
/* ------------------------------------------------------------------------ */

#define C2G_GLOBAL_NCAND 66
#define C2G_GLOBAL_SIZE 64

typedef enum c2g_global_variant_t
{
  C2G_VARIANT_RTCPD = 0,
  C2G_VARIANT_GCS = 1,
} c2g_global_variant_t;

typedef struct c2g_global_params_t
{
  int variant;          /* c2g_global_variant_t */
  int encoding;         /* 0 linear, 1 perceptual (sRGB transfer) */
  int stride;           /* floats per pixel of the input buffer */
  int size;             /* estimation resolution (64) */
  float sigma;          /* rtcpd bimodal sigma (0.05) */
  float eps;            /* gcs epsilon_2 (0.25) */
  float pair_threshold; /* drop pairs whose encoded-RGB distance is below this */
  uint64_t seed;
  c2g_colorspace_t cs;
  /* outputs of c2g_global_estimate */
  float weights[3];
  double objective;
  int npairs;
} c2g_global_params_t;

C2G_INLINE void c2g_global_params_init(c2g_global_params_t *p, const int variant, const int encoding,
                                       const float rgb_to_xyz[3][3])
{
  memset(p, 0, sizeof(*p));
  p->variant = variant;
  p->encoding = encoding;
  p->stride = 3;
  p->size = C2G_GLOBAL_SIZE;
  p->sigma = 0.05f;
  p->eps = 0.25f;
  p->pair_threshold = variant == C2G_VARIANT_GCS ? 0.07f : 0.0f;
  p->seed = 0x6332672d676c6f62ull; /* "c2g-glob" */
  c2g_colorspace_init(&p->cs, rgb_to_xyz);
  for(int c = 0; c < 3; c++) p->weights[c] = p->cs.rgb_to_xyz[1][c] * p->cs.inv_white[1];
}

/* (wr, wg, wb) on a 0.1 grid, all >= 0, sum = 1; order: wr outer, wg inner */
C2G_INLINE int c2g_global_candidates(float w[C2G_GLOBAL_NCAND][3])
{
  int n = 0;
  for(int r = 0; r <= 10; r++)
    for(int g = 0; g <= 10 - r; g++)
    {
      w[n][0] = r / 10.0f;
      w[n][1] = g / 10.0f;
      w[n][2] = (10 - r - g) / 10.0f;
      n++;
    }
  return n;
}

C2G_INLINE int c2g_global_max_pairs(const int w, const int h)
{
  return (w - 1) * h + w * (h - 1) + w * h;
}

/* pairs: all horizontal neighbours, all vertical neighbours, then one random
 * partner per pixel: hash(seed, i) mod n (bumped by one if it hits i). */
C2G_INLINE int c2g_global_pairs(const int w, const int h, const uint64_t seed, int *pa, int *pb)
{
  const int n = w * h;
  int k = 0;
  for(int y = 0; y < h; y++)
    for(int x = 0; x + 1 < w; x++, k++) { pa[k] = y * w + x; pb[k] = y * w + x + 1; }
  for(int y = 0; y + 1 < h; y++)
    for(int x = 0; x < w; x++, k++) { pa[k] = y * w + x; pb[k] = (y + 1) * w + x; }
  for(int i = 0; i < n; i++, k++)
  {
    int j = n > 1 ? (int)(c2g_hash4(seed, (uint64_t)i, 0, 0) % (uint64_t)n) : 0;
    if(j == i && n > 1) j = (j + 1) % n;
    pa[k] = i;
    pb[k] = j;
  }
  return k;
}

/* -log(exp(-a) + exp(-b)), stable */
C2G_INLINE double c2g__neglog_sum_exp(const double a, const double b)
{
  const double m = a < b ? a : b;
  return m - log1p(exp(-fabs(a - b)));
}

/* enc: 3 floats per pixel; delta per pair */
C2G_INLINE double c2g_rtcpd_energy(const float *enc, const float *delta, const int *pa, const int *pb,
                                   const int npairs, const float w[3], const double sigma)
{
  const double inv2s2 = 1.0 / (2.0 * sigma * sigma);
  double e = 0.0;
  for(int k = 0; k < npairs; k++)
  {
    const float *x = enc + 3 * pa[k], *y = enc + 3 * pb[k];
    const double dg = (double)w[0] * ((double)x[0] - y[0]) + (double)w[1] * ((double)x[1] - y[1])
                      + (double)w[2] * ((double)x[2] - y[2]);
    const double dm = dg - delta[k], dp = dg + delta[k];
    e += c2g__neglog_sum_exp(dm * dm * inv2s2, dp * dp * inv2s2);
  }
  return e;
}

C2G_INLINE double c2g_gcs_objective(const float *enc, const int *pa, const int *pb, const int npairs,
                                    const float w[3], const double eps)
{
  double s = 0.0;
  for(int k = 0; k < npairs; k++)
  {
    const float *x = enc + 3 * pa[k], *y = enc + 3 * pb[k];
    const double dg = fabs((double)w[0] * ((double)x[0] - y[0]) + (double)w[1] * ((double)x[1] - y[1])
                           + (double)w[2] * ((double)x[2] - y[2]));
    for(int c = 0; c < 3; c++)
    {
      const double di = fabs((double)x[c] - y[c]) + eps;
      s += 2.0 * di * dg / (di * di + dg * dg);
    }
  }
  return -s;
}

C2G_INLINE float c2g_encode(const int encoding, const float v)
{
  return encoding ? c2g_srgb_oetf(v) : v;
}

C2G_INLINE float c2g_decode(const int encoding, const float v)
{
  return encoding ? c2g_srgb_eotf(v) : v;
}

C2G_INLINE void c2g_global_estimate(const float *rgb, const int w, const int h, c2g_global_params_t *p)
{
  const int ow = w < p->size ? w : p->size, oh = h < p->size ? h : p->size;
  const int n = ow * oh;
  float *small = (float *)malloc(sizeof(float) * 3 * n);
  float *enc = (float *)malloc(sizeof(float) * 3 * n);
  float *lab = (float *)malloc(sizeof(float) * 3 * n);
  c2g_downsample_area(rgb, w, h, p->stride > 0 ? p->stride : 3, ow, oh, small);
  for(int i = 0; i < n; i++)
  {
    c2g_rgb_to_lab(&p->cs, small + 3 * i, lab + 3 * i);
    for(int c = 0; c < 3; c++) enc[3 * i + c] = c2g_encode(p->encoding, small[3 * i + c]);
  }

  const int maxp = c2g_global_max_pairs(ow, oh);
  int *pa = (int *)malloc(sizeof(int) * (maxp > 0 ? maxp : 1));
  int *pb = (int *)malloc(sizeof(int) * (maxp > 0 ? maxp : 1));
  float *delta = (float *)malloc(sizeof(float) * (maxp > 0 ? maxp : 1));
  const int nall = c2g_global_pairs(ow, oh, p->seed, pa, pb);
  int np = 0;
  const float thr2 = p->pair_threshold * p->pair_threshold;
  for(int k = 0; k < nall; k++)
  {
    const float *ea = enc + 3 * pa[k], *eb = enc + 3 * pb[k];
    const float d2 = (ea[0] - eb[0]) * (ea[0] - eb[0]) + (ea[1] - eb[1]) * (ea[1] - eb[1])
                     + (ea[2] - eb[2]) * (ea[2] - eb[2]);
    if(p->pair_threshold > 0.0f && d2 < thr2) continue;
    const float *la = lab + 3 * pa[k], *lb = lab + 3 * pb[k];
    delta[np] = sqrtf((la[0] - lb[0]) * (la[0] - lb[0]) + (la[1] - lb[1]) * (la[1] - lb[1])
                      + (la[2] - lb[2]) * (la[2] - lb[2]))
                / 100.0f;
    pa[np] = pa[k];
    pb[np] = pb[k];
    np++;
  }

  float cand[C2G_GLOBAL_NCAND][3];
  c2g_global_candidates(cand);
  int best = -1;
  double best_obj = INFINITY;
  for(int i = 0; i < C2G_GLOBAL_NCAND; i++)
  {
    const double obj = p->variant == C2G_VARIANT_GCS ? c2g_gcs_objective(enc, pa, pb, np, cand[i], p->eps)
                                                     : c2g_rtcpd_energy(enc, delta, pa, pb, np, cand[i], p->sigma);
    if(obj < best_obj) { best_obj = obj; best = i; }
  }
  if(best < 0) best = 0; /* no pairs at all (tiny/flat image): every candidate ties */
  for(int c = 0; c < 3; c++) p->weights[c] = cand[best][c];
  p->objective = best_obj;
  p->npairs = np;
  free(delta); free(pb); free(pa);
  free(lab); free(enc); free(small);
}

/* gray (linear) = decode(sum_c w_c encode(rgb_c)) */
C2G_INLINE void c2g_global_apply(const float *rgb, float *gray, const size_t npix, const c2g_global_params_t *p)
{
  const int stride = p->stride > 0 ? p->stride : 3, enc = p->encoding;
  const float w0 = p->weights[0], w1 = p->weights[1], w2 = p->weights[2];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < npix; k++)
  {
    const float *px = rgb + k * stride;
    const float g = w0 * c2g_encode(enc, px[0]) + w1 * c2g_encode(enc, px[1]) + w2 * c2g_encode(enc, px[2]);
    gray[k] = c2g_decode(enc, g);
  }
}

/* ------------------------------------------------------------------------ */
/* Optional 2nd-order polynomial global model (Lu, Xu & Jia, ICCP 2012 /    */
/* IJCV 2014), ported from OpenCV's cv::decolor (modules/photo/src/          */
/* contrast_preserve.{cpp,hpp}): 9 terms R^r G^g B^b with 0 < r+g+b <= 2,   */
/* weak-order alpha, sigma = 0.02, at most 16 fixed-point iterations, tol    */
/* 1e-4 on the energy, output min-max normalised. Differences: the input is */
/* area-averaged (OpenCV: bilinear) when h + w > 800, and the 9x9 normal     */
/* system is solved with a pseudo-inverse (OpenCV: DECOMP_NORMAL), which    */
/* also handles neutral input where the system is singular.                 */
/* Core/CLI only: the darktable module exposes the linear models.            */
/* ------------------------------------------------------------------------ */

#define C2G_POLY_NTERMS 9

typedef struct c2g_poly_params_t
{
  int encoding;
  int stride;
  c2g_colorspace_t cs;
  double weights[C2G_POLY_NTERMS];
  int iterations;
} c2g_poly_params_t;

C2G_INLINE int c2g_poly_terms(int e[C2G_POLY_NTERMS][3])
{
  int n = 0;
  for(int r = 0; r <= 2; r++)
    for(int g = 0; g <= 2; g++)
      for(int b = 0; b <= 2; b++)
        if(r + g + b > 0 && r + g + b <= 2)
        {
          e[n][0] = r;
          e[n][1] = g;
          e[n][2] = b;
          n++;
        }
  return n;
}

C2G_INLINE void c2g_poly_params_init(c2g_poly_params_t *p, const int encoding, const float rgb_to_xyz[3][3])
{
  memset(p, 0, sizeof(*p));
  p->encoding = encoding;
  p->stride = 3;
  c2g_colorspace_init(&p->cs, rgb_to_xyz);
}

/* OpenCV's gradient: d(x) = I(x) - I(x+1), 0 on the last column (row);
 * output: all x-derivatives, then all y-derivatives (2 n values) */
C2G_INLINE void c2g__poly_gradvec(const double *im, const int w, const int h, double *out)
{
  const size_t n = (size_t)w * h;
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t i = (size_t)y * w + x;
      out[i] = x + 1 < w ? im[i] - im[i + 1] : 0.0;
      out[n + i] = y + 1 < h ? im[i] - im[i + w] : 0.0;
    }
}

/* Moore-Penrose pseudo-inverse of a symmetric 9x9 matrix (cyclic Jacobi) */
C2G_INLINE void c2g__pinv_sym9(const double A[9][9], double Ainv[9][9])
{
  double a[9][9], v[9][9];
  memcpy(a, A, sizeof(a));
  for(int i = 0; i < 9; i++)
    for(int j = 0; j < 9; j++) v[i][j] = i == j;
  for(int sweep = 0; sweep < 100; sweep++)
  {
    double off = 0.0;
    for(int i = 0; i < 9; i++)
      for(int j = i + 1; j < 9; j++) off += a[i][j] * a[i][j];
    if(off < 1e-30) break;
    for(int p = 0; p < 9; p++)
      for(int q = p + 1; q < 9; q++)
      {
        if(fabs(a[p][q]) < 1e-300) continue;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
        for(int k = 0; k < 9; k++)
        {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for(int k = 0; k < 9; k++)
        {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for(int k = 0; k < 9; k++)
        {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  double emax = 0.0;
  for(int i = 0; i < 9; i++) emax = fmax(emax, fabs(a[i][i]));
  const double cut = emax * 1e-12;
  for(int i = 0; i < 9; i++)
    for(int j = 0; j < 9; j++)
    {
      double s = 0.0;
      for(int k = 0; k < 9; k++)
        if(fabs(a[k][k]) > cut) s += v[i][k] * v[j][k] / a[k][k];
      Ainv[i][j] = s;
    }
}

C2G_INLINE void c2g_poly_estimate(const float *rgb, const int w, const int h, c2g_poly_params_t *p)
{
  const int stride = p->stride > 0 ? p->stride : 3;
  int ow = w, oh = h;
  float *small = NULL;
  if(w + h > 800)
  {
    const double sf = 800.0 / (w + h);
    ow = (int)floor(w * sf + 0.5);
    oh = (int)floor(h * sf + 0.5);
  }
  small = (float *)malloc(sizeof(float) * 3 * (size_t)ow * oh);
  if(ow == w && oh == h)
    for(size_t k = 0; k < (size_t)w * h; k++)
      for(int c = 0; c < 3; c++) small[3 * k + c] = rgb[k * stride + c];
  else
    c2g_downsample_area(rgb, w, h, stride, ow, oh, small);

  const size_t n = (size_t)ow * oh, m = 2 * n;
  double *ch = (double *)malloc(sizeof(double) * n * 4);
  double *lab_grad = (double *)malloc(sizeof(double) * m * 3);
  double *cg = (double *)malloc(sizeof(double) * m);
  double *alf = (double *)malloc(sizeof(double) * m);
  double *P = (double *)malloc(sizeof(double) * m * C2G_POLY_NTERMS);
  double *tmpg = (double *)malloc(sizeof(double) * m * 3);

  /* colour gradient magnitude in CIELAB / 100 */
  for(int c = 0; c < 3; c++)
  {
    for(size_t i = 0; i < n; i++)
    {
      float lab[3];
      c2g_rgb_to_lab(&p->cs, small + 3 * i, lab);
      ch[i] = lab[c];
    }
    c2g__poly_gradvec(ch, ow, oh, lab_grad + c * m);
  }
  for(size_t i = 0; i < m; i++)
    cg[i] = sqrt(lab_grad[i] * lab_grad[i] + lab_grad[m + i] * lab_grad[m + i]
                 + lab_grad[2 * m + i] * lab_grad[2 * m + i])
            / 100.0;

  /* encoded channels: ch[0..n) R, [n..2n) G, [2n..3n) B */
  double *R = ch, *G = ch + n, *B = ch + 2 * n, *cur = ch + 3 * n;
  for(size_t i = 0; i < n; i++)
  {
    R[i] = c2g_encode(p->encoding, small[3 * i + 0]);
    G[i] = c2g_encode(p->encoding, small[3 * i + 1]);
    B[i] = c2g_encode(p->encoding, small[3 * i + 2]);
  }

  /* weak order: +1 if all channel gradients > 0.05, -1 if all < -0.05 */
  c2g__poly_gradvec(R, ow, oh, tmpg);
  c2g__poly_gradvec(G, ow, oh, tmpg + m);
  c2g__poly_gradvec(B, ow, oh, tmpg + 2 * m);
  for(size_t i = 0; i < m; i++)
  {
    const double a = tmpg[i], b = tmpg[m + i], c = tmpg[2 * m + i];
    alf[i] = (a > 0.05 && b > 0.05 && c > 0.05) - (a < -0.05 && b < -0.05 && c < -0.05);
  }

  /* gradients of the polynomial terms */
  int e[C2G_POLY_NTERMS][3];
  c2g_poly_terms(e);
  for(int t = 0; t < C2G_POLY_NTERMS; t++)
  {
    for(size_t i = 0; i < n; i++)
      cur[i] = (float)(pow(R[i], e[t][0]) * pow(G[i], e[t][1]) * pow(B[i], e[t][2]));
    c2g__poly_gradvec(cur, ow, oh, P + t * m);
  }

  /* A = P P^T and its pseudo-inverse */
  double A[9][9], Ainv[9][9];
  for(int i = 0; i < 9; i++)
    for(int j = 0; j <= i; j++)
    {
      double s = 0.0;
      for(size_t k = 0; k < m; k++) s += P[i * m + k] * P[j * m + k];
      A[i][j] = A[j][i] = s;
    }
  c2g__pinv_sym9(A, Ainv);

  double wei[9];
  for(int t = 0; t < 9; t++) wei[t] = (e[t][0] + e[t][1] + e[t][2] == 1) ? 0.33 : 0.0;

  const double sigma = 0.02, tol = 1e-4;
  const int max_iter = 15;
  double E = 0.0, preE = INFINITY;
  int iter = 0;
  double *expterm = tmpg; /* reuse */
  while(fabs(E - preE) > tol)
  {
    iter++;
    preE = E;
    double esum = 0.0;
    for(size_t k = 0; k < m; k++)
    {
      double val = 0.0;
      for(int t = 0; t < 9; t++) val += P[t * m + k] * wei[t];
      const double tm = val - cg[k], tp = val + cg[k];
      const double gpos = 0.5 * (1.0 + alf[k]) * exp(-0.5 * tm * tm / (sigma * sigma));
      const double gneg = 0.5 * (1.0 - alf[k]) * exp(-0.5 * tp * tp / (sigma * sigma));
      const double s = gpos + gneg;
      expterm[k] = (gpos - gneg) / (s + (s == 0.0 ? 1.0 : 0.0));
    }
    double v[9];
    for(int t = 0; t < 9; t++)
    {
      double s = 0.0;
      for(size_t k = 0; k < m; k++) s += P[t * m + k] * cg[k] * expterm[k];
      v[t] = s;
    }
    for(int i = 0; i < 9; i++)
    {
      double s = 0.0;
      for(int j = 0; j < 9; j++) s += Ainv[i][j] * v[j];
      wei[i] = s;
    }
    /* energy as in OpenCV's energyCalcu (note: divides by sigma, not 2 sigma^2) */
    for(size_t k = 0; k < m; k++)
    {
      double val = 0.0;
      for(int t = 0; t < 9; t++) val += P[t * m + k] * wei[t];
      const double tm = val - cg[k], tp = val + cg[k];
      esum += c2g__neglog_sum_exp(tm * tm / sigma, tp * tp / sigma);
    }
    E = esum / (double)m;
    if(iter > max_iter) break;
  }
  memcpy(p->weights, wei, sizeof(wei));
  p->iterations = iter;
  free(tmpg); free(P); free(alf); free(cg); free(lab_grad); free(ch); free(small);
}

/* gray (linear) = decode(poly(encoded rgb)), optionally min-max normalised in
 * the encoded domain as OpenCV does */
C2G_INLINE void c2g_poly_apply(const float *rgb, float *gray, const size_t npix, const c2g_poly_params_t *p,
                               const int normalize)
{
  const int stride = p->stride > 0 ? p->stride : 3, enc = p->encoding;
  int e[C2G_POLY_NTERMS][3];
  c2g_poly_terms(e);
  float gmin = INFINITY, gmax = -INFINITY;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(min : gmin) reduction(max : gmax)
#endif
  for(size_t k = 0; k < npix; k++)
  {
    const float *px = rgb + k * stride;
    double pw[3][3];
    for(int c = 0; c < 3; c++)
    {
      const double x = c2g_encode(enc, px[c]);
      pw[c][0] = 1.0;
      pw[c][1] = x;
      pw[c][2] = x * x;
    }
    double g = 0.0;
    for(int t = 0; t < C2G_POLY_NTERMS; t++) g += p->weights[t] * pw[0][e[t][0]] * pw[1][e[t][1]] * pw[2][e[t][2]];
    gray[k] = (float)g;
    gmin = fminf(gmin, gray[k]);
    gmax = fmaxf(gmax, gray[k]);
  }
  const float range = gmax - gmin;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < npix; k++)
  {
    const float g = normalize ? (range > 0.0f ? (gray[k] - gmin) / range : 0.0f) : gray[k];
    gray[k] = c2g_decode(enc, g);
  }
}

/* ------------------------------------------------------------------------ */
/* STRESS: port of GEGL's gegl:c2g (operations/common/c2g.c, envelopes.h).  */
/*                                                                          */
/* The ported parts below are derived from GEGL, which is:                  */
/*   GEGL is free software; you can redistribute it and/or modify it under  */
/*   the terms of the GNU Lesser General Public License as published by the */
/*   Free Software Foundation; either version 3 of the License, or (at your */
/*   option) any later version.                                             */
/*   Copyright 2007,2009,2018 Øyvind Kolås     <pippin@gimp.org>            */
/*             2007           Ivar Farup       <ivarf@hig.no>               */
/*             2007           Allesandro Rizzi <rizzi@dti.unimi.it>         */
/*                                                                          */
/* Kolås, Farup & Rizzi, "STRESS: A new spatial colour algorithm", 2009.    */
/*                                                                          */
/* Faithful to GEGL: per channel, `iterations` times take `samples` samples  */
/* at golden-angle directions and radius u^2 * R, track min/max (including  */
/* the pixel), average the relative brightness and range, build the min/max */
/* envelopes and output |p| / (|p| + |p - max|), or with enhance_shadows     */
/* |p - min| / (|p - min| + |p - max|). Samples outside the image are       */
/* redrawn. GEGL works on linear "RGBA float" and writes the ratio as linear */
/* Y: that is encoding = linear here.                                       */
/*                                                                          */
/* Changes: GEGL's shared, order-dependent counters into its angle/radius   */
/* LUTs are replaced by a stateless hash of (full-image x, y, attempt): the  */
/* angle index starts at hash(x, y) and steps by one per attempt (as GEGL's */
/* counter does), the radius is u^2 R with u = hash(x, y, attempt). Results */
/* therefore do not depend on tiling, thread order or zoom. R is given in   */
/* full-resolution pixels and scaled to the buffer. Out-of-image redraws are */
/* capped at 256 per sample (then the pixel itself is used); GEGL retries    */
/* forever. Transparent-sample skipping is not ported (no alpha in the       */
/* darktable pipe; the CLI ignores alpha).                                   */
/* ------------------------------------------------------------------------ */

#define C2G_STRESS_ANGLE_PRIME 95273
#define C2G_STRESS_MAX_RETRIES 256

/* buffer geometry: width x height pixels; (x0, y0) = full-image coordinates of
 * the buffer's top-left corner; scale = buffer pixels per full-image pixel.
 * x0 * scale and y0 * scale must be integers (true for darktable ROIs). */
typedef struct c2g_roi_t
{
  int width, height;
  float x0, y0;
  float scale;
} c2g_roi_t;

typedef struct c2g_stress_params_t
{
  float radius;        /* full-resolution pixels (GEGL default 300) */
  int samples;         /* per iteration (4) */
  int iterations;      /* (10) */
  int enhance_shadows; /* (0) */
  int encoding;        /* 0 linear (as GEGL), 1 perceptual */
  int stride;          /* floats per input pixel */
  uint64_t seed;
} c2g_stress_params_t;

C2G_INLINE void c2g_stress_params_init(c2g_stress_params_t *p)
{
  memset(p, 0, sizeof(*p));
  p->radius = 300.0f;
  p->samples = 4;
  p->iterations = 10;
  p->enhance_shadows = 0;
  p->encoding = 1;
  p->stride = 3;
  p->seed = 0x6332672d73747273ull; /* "c2g-strs" */
}

/* GEGL's angle LUT: golden-angle sequence */
C2G_INLINE void c2g_stress_luts(float *lut_cos, float *lut_sin)
{
  const double golden = C2G_PI * (3.0 - sqrt(5.0));
  for(int i = 0; i < C2G_STRESS_ANGLE_PRIME; i++)
  {
    const double a = fmod(i * golden, 2.0 * C2G_PI);
    lut_cos[i] = (float)cos(a);
    lut_sin[i] = (float)sin(a);
  }
}

/* margin (buffer pixels) an input region needs around the output region */
C2G_INLINE int c2g_stress_margin(const c2g_stress_params_t *p, const float scale)
{
  return (int)ceilf(p->radius * scale) + 1;
}

C2G_INLINE uint64_t c2g__stress_key(const int64_t X, const int64_t Y)
{
  return ((uint64_t)(uint32_t)X << 32) | (uint64_t)(uint32_t)Y;
}

C2G_INLINE uint32_t c2g__stress_k0(const uint64_t seed, const uint64_t key)
{
  return (uint32_t)(c2g_hash4(seed, key, 0, 0) % C2G_STRESS_ANGLE_PRIME);
}

/* offset of sampling attempt `attempt` of full-image pixel (X, Y), for radius R
 * in whatever unit R is given */
C2G_INLINE void c2g__stress_offset_k0(const uint64_t seed, const uint64_t key, const uint32_t k0,
                                      const uint32_t attempt, const float radius, const float *lut_cos,
                                      const float *lut_sin, float o[2])
{
  const uint32_t idx = (uint32_t)((k0 + (uint64_t)attempt) % C2G_STRESS_ANGLE_PRIME);
  const float u = c2g_hash_to_unit(c2g_hash4(seed, key, 1, attempt));
  const float rm = u * u * radius;
  o[0] = rm * lut_cos[idx];
  o[1] = rm * lut_sin[idx];
}

C2G_INLINE void c2g_stress_offset(const uint64_t seed, const int64_t X, const int64_t Y, const uint32_t attempt,
                                  const float radius, const float *lut_cos, const float *lut_sin, float o[2])
{
  const uint64_t key = c2g__stress_key(X, Y);
  c2g__stress_offset_k0(seed, key, c2g__stress_k0(seed, key), attempt, radius, lut_cos, lut_sin, o);
}

/* STRESS colour-to-gray step (GEGL c2g.c) for one pixel p (encoded) with
 * per-channel envelopes: |p| / (|p| + |p - max|), or with enhance_shadows
 * |p - min| / (|p - min| + |p - max|); decoded to linear. Shared by STRESS
 * (sampled envelopes) and STRESS-AD (diffused envelopes). */
C2G_INLINE float c2g__stress_gray(const float p[3], const float min_env[3], const float max_env[3],
                                  const int enhance, const int enc)
{
  float nom = 0.0f, den = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    const float a = enhance ? p[c] - min_env[c] : p[c];
    nom += a * a;
    den += (p[c] - max_env[c]) * (p[c] - max_env[c]);
  }
  nom = sqrtf(nom);
  den = sqrtf(den);
  const float sum = nom + den;
  const float ratio = sum > 0.0f ? nom / sum : 0.5f;
  return c2g_decode(enc, ratio);
}

/* gray (linear, one float per pixel) from a strided RGB buffer */
C2G_INLINE void c2g_stress(const float *rgb, float *gray, const c2g_roi_t roi, const c2g_stress_params_t *p)
{
  const int W = roi.width, H = roi.height;
  const int stride = p->stride > 0 ? p->stride : 3;
  const float scale = roi.scale > 0.0f ? roi.scale : 1.0f;
  const float *src = rgb;
  int ss = stride;
  float *encbuf = NULL;
  if(p->encoding)
  {
    encbuf = (float *)malloc(sizeof(float) * 3 * (size_t)W * H);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(size_t k = 0; k < (size_t)W * H; k++)
      for(int c = 0; c < 3; c++) encbuf[3 * k + c] = c2g_srgb_oetf(rgb[k * stride + c]);
    src = encbuf;
    ss = 3;
  }
  float *lut_cos = (float *)malloc(sizeof(float) * C2G_STRESS_ANGLE_PRIME);
  float *lut_sin = (float *)malloc(sizeof(float) * C2G_STRESS_ANGLE_PRIME);
  c2g_stress_luts(lut_cos, lut_sin);

  const float radius_px = p->radius * scale;
  const long ox = lrintf(roi.x0 * scale), oy = lrintf(roi.y0 * scale);
  const int samples = p->samples, iterations = p->iterations, enhance = p->enhance_shadows;
  const uint64_t seed = p->seed;
  const int enc = p->encoding;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for(int j = 0; j < H; j++)
  {
    const int64_t Y = (int64_t)floorf(roi.y0 + (j + 0.5f) / scale);
    const float gy = (float)(oy + j);
    for(int i = 0; i < W; i++)
    {
      const int64_t X = (int64_t)floorf(roi.x0 + (i + 0.5f) / scale);
      const float gx = (float)(ox + i);
      const uint64_t key = c2g__stress_key(X, Y);
      const uint32_t k0 = c2g__stress_k0(seed, key);
      const float *pixel = src + ((size_t)j * W + i) * ss;
      float rb_sum[3] = { 0.0f, 0.0f, 0.0f }, range_sum[3] = { 0.0f, 0.0f, 0.0f };
      uint32_t attempt = 0;
      for(int it = 0; it < iterations; it++)
      {
        float mn[3], mx[3];
        for(int c = 0; c < 3; c++) mn[c] = mx[c] = pixel[c];
        for(int s = 0; s < samples; s++)
        {
          const float *smp = pixel;
          for(int retry = 0; retry < C2G_STRESS_MAX_RETRIES; retry++)
          {
            float o[2];
            c2g__stress_offset_k0(seed, key, k0, attempt++, radius_px, lut_cos, lut_sin, o);
            const long sx = (long)floorf(gx + o[0]) - ox, sy = (long)floorf(gy + o[1]) - oy;
            if(sx >= 0 && sx < W && sy >= 0 && sy < H)
            {
              smp = src + ((size_t)sy * W + sx) * ss;
              break;
            }
          }
          for(int c = 0; c < 3; c++)
          {
            mn[c] = fminf(mn[c], smp[c]);
            mx[c] = fmaxf(mx[c], smp[c]);
          }
        }
        for(int c = 0; c < 3; c++)
        {
          const float range = mx[c] - mn[c];
          rb_sum[c] += range > 0.0f ? (pixel[c] - mn[c]) / range : 0.5f;
          range_sum[c] += range;
        }
      }
      float max_env[3], min_env[3];
      for(int c = 0; c < 3; c++)
      {
        const float rb = rb_sum[c] / iterations, range = range_sum[c] / iterations;
        max_env[c] = pixel[c] + (1.0f - rb) * range;
        min_env[c] = pixel[c] - rb * range;
      }
      gray[(size_t)j * W + i] = c2g__stress_gray(pixel, min_env, max_env, enhance, enc);
    }
  }
  free(lut_sin);
  free(lut_cos);
  free(encbuf);
}

/* ------------------------------------------------------------------------ */
/* Gradient domain: Farup, Pedersen & Alsam, "Colour-to-Greyscale Image     */
/* Conversion by Linear Anisotropic Diffusion of Perceptual Colour Metrics",*/
/* CVCS 2018, cross-checked with Farup's colourlab (image.c2g_diffusion).    */
/*                                                                          */
/*  u  = colour image in CIELAB or DIN99 (Euclidean Delta E99), divided by   */
/*       100 so black-to-white is 1 (colourlab's `scale`)                    */
/*  S  = Di Zenzo structure tensor of u (Eq. 1) from forward differences of  */
/*       u smoothed with a Gaussian of sigma (full-res px; 0 = unsmoothed)   */
/*  G  = e+ sqrt(l+) (Eq. 2) or e+ sqrt(l+ - l-) (Eq. 3), e+ . grad L* >= 0  */
/*  V  = grad L + strength (G - grad L_m): L = L* / 100, L_m = lightness of  */
/*       the metric at the same smoothing. For strength 1, CIELAB, sigma 0   */
/*       this is exactly G; neutral input gives V = grad L exactly.          */
/*  D  = E diag(d(l+), d(l-)) E^T (Eq. 6), d = 1/(1 + kappa l) as coded in   */
/*       colourlab (kappa = 1e4 = 1/0.01^2) or 1/(1 + kappa l^2) as printed  */
/*       in Eq. 7. l is per full-resolution pixel in units where white = 1   */
/*       (colourlab's default use is unit-range data with scale = 1). D = I  */
/*       gives the isotropic variant (Eq. 4/5).                              */
/*  dc/dt = div(D(grad c - V)) (Eq. 8) from c = L, i.e. dc/dt = b - A c with */
/*       A = G^T D G (forward-difference G, zero on the last column/row; its */
/*       exact transpose is minus the backward divergence) and b = G^T D V.  */
/*                                                                          */
/* Solvers:                                                                 */
/*  implicit (default): `steps` backward-Euler steps (I + tau A) c' = c +    */
/*       tau b over the time T = radius^2 / 2 (radius in full-res px, the    */
/*       std of the isotropic heat kernel), tau = T s^2 / steps at buffer    */
/*       scale s; c is clipped to [0,1] after every step as the paper        */
/*       projects. Same steps at every zoom -> same result. Each step is a   */
/*       well-conditioned SPD solve (PCG + aggregation multigrid).           */
/*  steady: G^T D G c = G^T D V solved by the same PCG (radius = infinity),  */
/*       free constant fixed by mean(c) = mean(L), then clipped. Badly      */
/*       conditioned when D has strong edges; kept as a reference.           */
/*  explicit: the paper's Euler scheme, `steps` steps of dt, clipped every   */
/*       step; depends on the image size. Reference only.                    */
/* ------------------------------------------------------------------------ */

enum { C2G_METRIC_LAB = 0, C2G_METRIC_DIN99 = 1 };
enum { C2G_SOLVER_IMPLICIT = 0, C2G_SOLVER_STEADY = 1, C2G_SOLVER_EXPLICIT = 2 };

typedef struct c2g_gradient_params_t
{
  float strength;  /* 0..2 (1) */
  float sigma;     /* full-res px (2) */
  float radius;    /* diffusion radius, full-res px (100) */
  int steps;       /* implicit (or explicit) time steps (4) */
  int metric;      /* C2G_METRIC_* (DIN99) */
  int magnitude;   /* 0: sqrt(l+) Eq. 2, 1: sqrt(l+ - l-) Eq. 3 */
  int diffusion;   /* 0 anisotropic Eq. 8, 1 isotropic Eq. 5 */
  float kappa;     /* (1e4) */
  int dform;       /* 0: 1/(1 + kappa l) colourlab, 1: 1/(1 + kappa l^2) paper */
  int solver;      /* C2G_SOLVER_* */
  int max_iter;    /* PCG iterations per solve (200) */
  float tol;       /* PCG relative residual (1e-5) */
  float dt;        /* explicit step (0.25) */
  int stride;
  c2g_colorspace_t cs;
  /* outputs */
  int iterations;  /* total PCG iterations */
  double residual; /* worst final relative residual over the solves */
} c2g_gradient_params_t;

C2G_INLINE void c2g_gradient_params_init(c2g_gradient_params_t *p, const float rgb_to_xyz[3][3])
{
  memset(p, 0, sizeof(*p));
  p->strength = 1.0f;
  p->sigma = 2.0f;
  p->radius = 100.0f;
  p->steps = 4;
  p->metric = C2G_METRIC_DIN99;
  p->magnitude = 0;
  p->diffusion = 0;
  p->kappa = 1e4f;
  p->dform = 0;
  p->solver = C2G_SOLVER_IMPLICIT;
  p->max_iter = 200;
  p->tol = 1e-5f;
  p->dt = 0.25f;
  p->stride = 3;
  c2g_colorspace_init(&p->cs, rgb_to_xyz);
}

C2G_INLINE float c2g_dfun(const float lambda, const float kappa, const int form)
{
  const float l = lambda > 0.0f ? lambda : 0.0f;
  return 1.0f / (1.0f + kappa * (form ? l * l : l));
}

/* normalised Gaussian weights k[0 .. 2r], r = ceil(3 sigma) (sigma > 0.1);
 * shared by the CPU blur and the OpenCL driver */
C2G_INLINE float *c2g__gauss_weights(const float sigma, int *radius)
{
  const int r = (int)ceilf(3.0f * sigma);
  float *k = (float *)malloc(sizeof(float) * (2 * r + 1));
  if(!k) return NULL;
  double ks = 0.0;
  for(int i = -r; i <= r; i++) ks += k[i + r] = expf(-0.5f * i * i / (sigma * sigma));
  for(int i = 0; i <= 2 * r; i++) k[i] = (float)(k[i] / ks);
  *radius = r;
  return k;
}

/* eigen-decomposition of the 2x2 structure tensor (s11 s12; s12 s22):
 * l1 >= l2 >= 0 and the principal eigenvector (unaligned sign) */
C2G_INLINE void c2g__tensor_eig(const float s11, const float s12, const float s22, float *l1, float *l2,
                                float *e1x, float *e1y)
{
  const float disc = sqrtf((s11 - s22) * (s11 - s22) + 4.0f * s12 * s12);
  *l1 = fmaxf(0.5f * (s11 + s22 + disc), 0.0f);
  *l2 = fmaxf(0.5f * (s11 + s22 - disc), 0.0f);
  const float th = 0.5f * atan2f(2.0f * s12, s11 - s22);
  *e1x = cosf(th);
  *e1y = sinf(th);
}

/* diffusion tensor D = E diag(d(l1), d(l2)) E^T, e2 = (-e1y, e1x); the
 * eigenvalues are converted to per-full-resolution-pixel units by s2 =
 * scale^2; iso gives D = I */
C2G_INLINE void c2g__diffusion_tensor(const float l1, const float l2, const float e1x, const float e1y,
                                      const float s2, const float kappa, const int dform, const int iso,
                                      float *d11, float *d12, float *d22)
{
  if(iso)
  {
    *d11 = 1.0f;
    *d12 = 0.0f;
    *d22 = 1.0f;
    return;
  }
  const float da = c2g_dfun(l1 * s2, kappa, dform), db = c2g_dfun(l2 * s2, kappa, dform);
  *d11 = da * e1x * e1x + db * e1y * e1y;
  *d12 = (da - db) * e1x * e1y;
  *d22 = da * e1y * e1y + db * e1x * e1x;
}

/* separable Gaussian, clamp-to-edge; sigma <= 0.1 copies */
C2G_INLINE void c2g__gauss_blur(const float *in, float *out, const int w, const int h, const float sigma)
{
  if(sigma <= 0.1f)
  {
    if(out != in) memcpy(out, in, sizeof(float) * w * h);
    return;
  }
  int r = 0;
  float *k = c2g__gauss_weights(sigma, &r);
  float *tmp = (float *)malloc(sizeof(float) * w * h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float s = 0.0f;
      for(int i = -r; i <= r; i++)
      {
        const int xx = x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i;
        s += k[i + r] * in[(size_t)y * w + xx];
      }
      tmp[(size_t)y * w + x] = s;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float s = 0.0f;
      for(int i = -r; i <= r; i++)
      {
        const int yy = y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i;
        s += k[i + r] * tmp[(size_t)yy * w + x];
      }
      out[(size_t)y * w + x] = s;
    }
  free(tmp);
  free(k);
}

/* forward differences, zero on the last column (x) / row (y) */
C2G_INLINE void c2g__grad_fwd(const float *g, const int w, const int h, float *gx, float *gy)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      gx[k] = i + 1 < w ? g[k + 1] - g[k] : 0.0f;
      gy[k] = j + 1 < h ? g[k + w] - g[k] : 0.0f;
    }
}

/* exact transpose of c2g__grad_fwd (= minus the backward divergence) */
C2G_INLINE void c2g__grad_adj(const float *qx, const float *qy, const int w, const int h, float *out)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      float s = 0.0f;
      if(i + 1 < w) s -= qx[k];
      if(i > 0) s += qx[k - 1];
      if(j + 1 < h) s -= qy[k];
      if(j > 0) s += qy[k - w];
      out[k] = s;
    }
}

/* operator alpha I + tau G^T D G on a w x h grid */
typedef struct c2g__op_t
{
  const float *d11, *d12, *d22;
  int w, h;
  float alpha, tau;
} c2g__op_t;

/* flux q = D grad x at cell (i,j), masked like G's rows */
C2G_INLINE void c2g__flux(const c2g__op_t *op, const float *x, const int i, const int j, float *qx, float *qy)
{
  const int w = op->w;
  const size_t k = (size_t)j * w + i;
  const int mx = i + 1 < w, my = j + 1 < op->h;
  const float gx = mx ? x[k + 1] - x[k] : 0.0f, gy = my ? x[k + w] - x[k] : 0.0f;
  *qx = mx ? op->d11[k] * gx + op->d12[k] * gy : 0.0f;
  *qy = my ? op->d12[k] * gx + op->d22[k] * gy : 0.0f;
}

/* (G^T D G x)_p */
C2G_INLINE float c2g__opA_point(const c2g__op_t *op, const float *x, const int i, const int j)
{
  float qx, qy, s;
  c2g__flux(op, x, i, j, &qx, &qy);
  s = -qx - qy;
  if(i > 0)
  {
    c2g__flux(op, x, i - 1, j, &qx, &qy);
    s += qx;
  }
  if(j > 0)
  {
    c2g__flux(op, x, i, j - 1, &qx, &qy);
    s += qy;
  }
  return s;
}

C2G_INLINE float c2g__op_point(const c2g__op_t *op, const float *x, const int i, const int j)
{
  const float ax = c2g__opA_point(op, x, i, j);
  return op->alpha * x[(size_t)j * op->w + i] + op->tau * ax;
}

C2G_INLINE void c2g__op_apply(const c2g__op_t *op, const float *x, float *y)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < op->h; j++)
    for(int i = 0; i < op->w; i++) y[(size_t)j * op->w + i] = c2g__op_point(op, x, i, j);
}

/* y = G^T D G x (tests, explicit solver) */
C2G_INLINE void c2g__op0_apply(const float *d11, const float *d12, const float *d22, const int w, const int h,
                               const float *x, float *y)
{
  const c2g__op_t op = { d11, d12, d22, w, h, 0.0f, 1.0f };
  c2g__op_apply(&op, x, y);
}

/* diagonal of G^T D G */
C2G_INLINE float c2g__opA_diag(const c2g__op_t *op, const int i, const int j)
{
  const int w = op->w;
  const size_t k = (size_t)j * w + i;
  const int mx = i + 1 < w, my = j + 1 < op->h;
  float s = (mx ? op->d11[k] : 0.0f) + (mx && my ? 2.0f * op->d12[k] : 0.0f) + (my ? op->d22[k] : 0.0f);
  if(i > 0) s += op->d11[k - 1];
  if(j > 0) s += op->d22[k - w];
  return s;
}

/* deterministic dot product: per-row partial sums, then a serial sum */
C2G_INLINE double c2g__dot(const float *a, const float *b, const int w, const int h, double *rows)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
  {
    double s = 0.0;
    for(int i = 0; i < w; i++) s += (double)a[(size_t)j * w + i] * b[(size_t)j * w + i];
    rows[j] = s;
  }
  double s = 0.0;
  for(int j = 0; j < h; j++) s += rows[j];
  return s;
}

/* ---- black-box multigrid for alpha I + tau G^T D G ---------------------- */
/*                                                                          */
/* Vertex-centred coarsening (coarse node (I,J) = fine node (2I,2J)) with    */
/* operator-dependent interpolation (Dendy, "Black box multigrid", J. Comp.  */
/* Phys. 48, 1982; de Zeeuw, J. Comp. Appl. Math. 33, 1990): fine nodes     */
/* between two coarse nodes take weights from the stencil collapsed across  */
/* the connecting line, the remaining nodes from their full stencil and     */
/* their neighbours' weights. The hierarchy is built from the lumped        */
/* operator (positive off-diagonals of the cross term moved to the          */
/* diagonal, so the interpolation sees an M-matrix); coarse operators are   */
/* Galerkin P^T A_lumped P with 3x3 stencils. The level-0 smoother and PCG  */
/* use the true operator, so the solution is unchanged; only convergence    */
/* differs. Weights: pw[4 k + 2 py + px] for the coarse parent              */
/* ((i >> 1) + px, (j >> 1) + py) of fine node k = (i, j).                  */

#define C2G_MG_MAX_LEVELS 24

typedef struct c2g__mg_level_t
{
  int w, h;
  float *st;      /* 9 coefficients per node (levels >= 1), k = (dy+1)*3 + (dx+1) */
  float *pw;      /* 4 interpolation weights per node (all but the coarsest level) */
  float *x, *b, *r;
} c2g__mg_level_t;

typedef struct c2g__mg_t
{
  int nlev;
  c2g__mg_level_t lev[C2G_MG_MAX_LEVELS];
  c2g__op_t op;
  float *diag0;
} c2g__mg_t;

/* 3x3 stencil s[(dy+1)*3 + (dx+1)] of alpha I + tau G^T D G at node (i,j),
 * summed from the element matrices of the cells (i,j), (i-1,j), (i,j-1);
 * lumped: positive off-diagonals moved to the diagonal */
C2G_INLINE void c2g__op_stencil(const c2g__op_t *op, const int i, const int j, const int lumped, float s[9])
{
  const int w = op->w, h = op->h;
  const size_t k = (size_t)j * w + i;
  const float t = op->tau;
  for(int q = 0; q < 9; q++) s[q] = 0.0f;
  {
    /* cell (i,j), node 0 */
    const int mx = i + 1 < w, my = j + 1 < h;
    const float a = mx ? t * op->d11[k] : 0.0f, b = (mx && my) ? t * op->d12[k] : 0.0f,
                c = my ? t * op->d22[k] : 0.0f;
    s[4] += a + 2.0f * b + c;
    if(mx) s[5] += -a - b;
    if(my) s[7] += -c - b;
  }
  if(i > 0)
  {
    /* cell (i-1,j), node 1 */
    const int my = j + 1 < h;
    const float a = t * op->d11[k - 1], b = my ? t * op->d12[k - 1] : 0.0f, c = my ? t * op->d22[k - 1] : 0.0f;
    (void)c;
    s[4] += a;
    s[3] += -a - b;
    if(my) s[6] += b;
  }
  if(j > 0)
  {
    /* cell (i,j-1), node 2 */
    const int mx = i + 1 < w;
    const float a = mx ? t * op->d11[k - w] : 0.0f, b = mx ? t * op->d12[k - w] : 0.0f, c = t * op->d22[k - w];
    (void)a;
    s[4] += c;
    s[1] += -c - b;
    if(mx) s[2] += b;
  }
  s[4] += op->alpha;
  if(lumped)
    for(int q = 0; q < 9; q++)
      if(q != 4 && s[q] > 0.0f)
      {
        s[4] += s[q];
        s[q] = 0.0f;
      }
}

/* stencil of node (i,j) of level l: lumped fine operator (l = 0) or the
 * stored Galerkin stencil */
C2G_INLINE void c2g__mg_stencil(const c2g__mg_t *mg, const int l, const int i, const int j, float s[9])
{
  if(l == 0)
    c2g__op_stencil(&mg->op, i, j, 1, s);
  else
    memcpy(s, mg->lev[l].st + 9 * ((size_t)j * mg->lev[l].w + i), sizeof(float) * 9);
}

/* interpolation weights of node (i,j) of a level with stencil s: pass 0
 * handles the nodes on coarse rows or columns, pass 1 the others (they use
 * their neighbours' pass-0 weights) */
C2G_INLINE void c2g__mg_weights(const float s[9], const float *pw, const int w, const int h, const int i,
                                const int j, float out[4])
{
  out[0] = out[1] = out[2] = out[3] = 0.0f;
  const int oi = i & 1, oj = j & 1;
  if(!oi && !oj)
    out[0] = 1.0f;
  else if(oi && !oj)
  {
    /* between (i-1,j) and (i+1,j): collapse the stencil vertically */
    const float aW = s[0] + s[3] + s[6], aE = s[2] + s[5] + s[8], aC = s[1] + s[4] + s[7];
    if(aC > 0.0f)
    {
      out[0] = -aW / aC;
      out[1] = -aE / aC;
    }
    else
      out[0] = out[1] = 0.5f;
    if(i + 1 >= w) out[1] = 0.0f;
  }
  else if(!oi && oj)
  {
    const float aS = s[0] + s[1] + s[2], aN = s[6] + s[7] + s[8], aC = s[3] + s[4] + s[5];
    if(aC > 0.0f)
    {
      out[0] = -aS / aC;
      out[2] = -aN / aC;
    }
    else
      out[0] = out[2] = 0.5f;
    if(j + 1 >= h) out[2] = 0.0f;
  }
  else
  {
    /* from the full stencil and the neighbours' weights */
    const float sc = s[4];
    const int X0 = i >> 1, Y0 = j >> 1;
    for(int dy = -1; dy <= 1; dy++)
      for(int dx = -1; dx <= 1; dx++)
      {
        if(!dx && !dy) continue;
        const int ni = i + dx, nj = j + dy;
        if(ni < 0 || nj < 0 || ni >= w || nj >= h) continue;
        const float c = s[(dy + 1) * 3 + dx + 1];
        if(c == 0.0f) continue;
        const float *wn = pw + 4 * ((size_t)nj * w + ni);
        for(int q = 0; q < 4; q++)
        {
          if(wn[q] == 0.0f) continue;
          const int X = (ni >> 1) + (q & 1), Y = (nj >> 1) + (q >> 1);
          out[(Y - Y0) * 2 + (X - X0)] -= c * wn[q] / sc;
        }
      }
    if(i + 1 >= w) out[1] = out[3] = 0.0f;
    if(j + 1 >= h) out[2] = out[3] = 0.0f;
  }
}

/* Galerkin stencil of coarse node (I,J) of level l+1: sum over the fine
 * nodes k interpolating from it and their stencil neighbours n of
 * P(k,IJ) A(k,n) P(n,.) (fixed order) */
C2G_INLINE void c2g__mg_rap(const c2g__mg_t *mg, const int l, const int I, const int J, float cs[9])
{
  const c2g__mg_level_t *F = &mg->lev[l];
  const int w = F->w, h = F->h;
  for(int q = 0; q < 9; q++) cs[q] = 0.0f;
  for(int ey = -1; ey <= 1; ey++)
    for(int ex = -1; ex <= 1; ex++)
    {
      const int i = 2 * I + ex, j = 2 * J + ey;
      if(i < 0 || j < 0 || i >= w || j >= h) continue;
      const int px = I - (i >> 1), py = J - (j >> 1);
      if(px < 0 || px > 1 || py < 0 || py > 1) continue;
      const float wk = F->pw[4 * ((size_t)j * w + i) + 2 * py + px];
      if(wk == 0.0f) continue;
      float s[9];
      c2g__mg_stencil(mg, l, i, j, s);
      for(int dy = -1; dy <= 1; dy++)
        for(int dx = -1; dx <= 1; dx++)
        {
          const float v = s[(dy + 1) * 3 + dx + 1];
          if(v == 0.0f) continue;
          const int ni = i + dx, nj = j + dy;
          if(ni < 0 || nj < 0 || ni >= w || nj >= h) continue;
          const float *wn = F->pw + 4 * ((size_t)nj * w + ni);
          const float wv = wk * v;
          for(int q = 0; q < 4; q++)
          {
            if(wn[q] == 0.0f) continue;
            const int X = (ni >> 1) + (q & 1), Y = (nj >> 1) + (q >> 1);
            cs[(Y - J + 1) * 3 + (X - I + 1)] += wv * wn[q];
          }
        }
    }
}

C2G_INLINE void c2g__mg_build(c2g__mg_t *mg, const c2g__op_t *op)
{
  const int w = op->w, h = op->h;
  memset(mg, 0, sizeof(*mg));
  mg->op = *op;
  int nl = 1, lw = w, lh = h;
  while(nl < C2G_MG_MAX_LEVELS && lw > 8 && lh > 8)
  {
    lw = (lw + 1) / 2;
    lh = (lh + 1) / 2;
    nl++;
  }
  mg->nlev = nl;
  lw = w;
  lh = h;
  for(int l = 0; l < nl; l++)
  {
    c2g__mg_level_t *L = &mg->lev[l];
    L->w = lw;
    L->h = lh;
    const size_t n = (size_t)lw * lh;
    L->x = (float *)calloc(n, sizeof(float));
    L->b = (float *)calloc(n, sizeof(float));
    L->r = (float *)calloc(n, sizeof(float));
    if(l > 0) L->st = (float *)calloc(9 * n, sizeof(float));
    lw = (lw + 1) / 2;
    lh = (lh + 1) / 2;
  }
  mg->diag0 = (float *)malloc(sizeof(float) * (size_t)w * h);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const float d = op->alpha + op->tau * c2g__opA_diag(op, i, j);
      mg->diag0[(size_t)j * w + i] = d > 0.0f ? d : 1.0f;
    }
  for(int l = 0; l + 1 < nl; l++)
  {
    c2g__mg_level_t *F = &mg->lev[l];
    c2g__mg_level_t *C = &mg->lev[l + 1];
    const int fw = F->w, fh = F->h;
    F->pw = (float *)calloc(4 * (size_t)fw * fh, sizeof(float));
    for(int pass = 0; pass < 2; pass++)
    {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(int j = 0; j < fh; j++)
        for(int i = 0; i < fw; i++)
        {
          if(((i & 1) && (j & 1)) != pass) continue;
          float st[9];
          c2g__mg_stencil(mg, l, i, j, st);
          c2g__mg_weights(st, F->pw, fw, fh, i, j, F->pw + 4 * ((size_t)j * fw + i));
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int J = 0; J < C->h; J++)
      for(int I = 0; I < C->w; I++) c2g__mg_rap(mg, l, I, J, C->st + 9 * ((size_t)J * C->w + I));
  }
}

C2G_INLINE void c2g__mg_free(c2g__mg_t *mg)
{
  for(int l = 0; l < mg->nlev; l++)
  {
    free(mg->lev[l].x);
    free(mg->lev[l].b);
    free(mg->lev[l].r);
    free(mg->lev[l].st);
    free(mg->lev[l].pw);
  }
  free(mg->diag0);
  memset(mg, 0, sizeof(*mg));
}

C2G_INLINE float c2g__stencil_offdiag(const c2g__mg_level_t *L, const float *x, const int i, const int j)
{
  const float *st = L->st + 9 * ((size_t)j * L->w + i);
  float s = 0.0f;
  for(int dy = -1; dy <= 1; dy++)
    for(int dx = -1; dx <= 1; dx++)
    {
      if(!dx && !dy) continue;
      const float v = st[(dy + 1) * 3 + (dx + 1)];
      if(v != 0.0f) s += v * x[(size_t)(j + dy) * L->w + (i + dx)];
    }
  return s;
}

/* one 4-colour Gauss-Seidel sweep; colour order 0..3 or reversed */
C2G_INLINE void c2g__mg_smooth(const c2g__mg_t *mg, const int l, float *x, const float *b, const int reverse)
{
  const c2g__mg_level_t *L = &mg->lev[l];
  const int w = L->w, h = L->h;
  for(int cc = 0; cc < 4; cc++)
  {
    const int col = reverse ? 3 - cc : cc;
    const int pi = col & 1, pj = col >> 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int j = pj; j < h; j += 2)
      for(int i = pi; i < w; i += 2)
      {
        const size_t k = (size_t)j * w + i;
        if(l == 0)
          x[k] += (b[k] - c2g__op_point(&mg->op, x, i, j)) / mg->diag0[k];
        else
        {
          const float d = L->st[9 * k + 4];
          if(d > 0.0f) x[k] = (b[k] - c2g__stencil_offdiag(L, x, i, j)) / d;
        }
      }
  }
}

C2G_INLINE void c2g__mg_residual(const c2g__mg_t *mg, const int l, const float *x, const float *b, float *r)
{
  const c2g__mg_level_t *L = &mg->lev[l];
  const int w = L->w, h = L->h;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      const float ax = l == 0 ? c2g__op_point(&mg->op, x, i, j)
                              : L->st[9 * k + 4] * x[k] + c2g__stencil_offdiag(L, x, i, j);
      r[k] = b[k] - ax;
    }
}

/* restriction P^T r at coarse node (I,J): fine nodes 2I-1, 2I, 2I+1 use
 * parent slot 1, 0, 0 (likewise in y); weights outside the image are 0 */
C2G_INLINE float c2g__mg_restrict_point(const c2g__mg_level_t *L, const int I, const int J)
{
  float s = 0.0f;
  for(int ey = -1; ey <= 1; ey++)
  {
    const int j = 2 * J + ey;
    if(j < 0 || j >= L->h) continue;
    const int py = ey < 0;
    for(int ex = -1; ex <= 1; ex++)
    {
      const int i = 2 * I + ex;
      if(i < 0 || i >= L->w) continue;
      const size_t k = (size_t)j * L->w + i;
      s += L->pw[4 * k + 2 * py + (ex < 0)] * L->r[k];
    }
  }
  return s;
}

/* prolongation (P x_c) at fine node (i,j); parents outside the coarse grid
 * have weight 0 and are clamped */
C2G_INLINE float c2g__mg_prolong_point(const c2g__mg_level_t *L, const c2g__mg_level_t *C, const int i,
                                       const int j)
{
  const float *wk = L->pw + 4 * ((size_t)j * L->w + i);
  const int X0 = i >> 1, Y0 = j >> 1;
  const int X1 = X0 + 1 < C->w ? X0 + 1 : X0, Y1 = Y0 + 1 < C->h ? Y0 + 1 : Y0;
  const float *r0 = C->x + (size_t)Y0 * C->w, *r1 = C->x + (size_t)Y1 * C->w;
  return wk[0] * r0[X0] + wk[1] * r0[X1] + wk[2] * r1[X0] + wk[3] * r1[X1];
}

/* V-cycle: x_l = M_l b_l, starting from x_l = 0; symmetric (forward colour
 * order before, reverse after the coarse correction) */
C2G_INLINE void c2g__mg_vcycle(c2g__mg_t *mg, const int l)
{
  c2g__mg_level_t *L = &mg->lev[l];
  const size_t n = (size_t)L->w * L->h;
  memset(L->x, 0, sizeof(float) * n);
  if(l == mg->nlev - 1)
  {
    for(int s = 0; s < 20; s++)
    {
      c2g__mg_smooth(mg, l, L->x, L->b, 0);
      c2g__mg_smooth(mg, l, L->x, L->b, 1);
    }
    return;
  }
  for(int s = 0; s < 2; s++) c2g__mg_smooth(mg, l, L->x, L->b, 0);
  c2g__mg_residual(mg, l, L->x, L->b, L->r);
  c2g__mg_level_t *C = &mg->lev[l + 1];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int J = 0; J < C->h; J++)
    for(int I = 0; I < C->w; I++) C->b[(size_t)J * C->w + I] = c2g__mg_restrict_point(L, I, J);
  c2g__mg_vcycle(mg, l + 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < L->h; j++)
    for(int i = 0; i < L->w; i++) L->x[(size_t)j * L->w + i] += c2g__mg_prolong_point(L, C, i, j);
  for(int s = 0; s < 2; s++) c2g__mg_smooth(mg, l, L->x, L->b, 1);
}

/* PCG on (alpha I + tau G^T D G) x = b with a prebuilt multigrid; x holds
 * the initial guess and the result */
C2G_INLINE void c2g__pcg_run(c2g__mg_t *mg, const float *b, float *x, const int max_iter, const double tol,
                             int *iters, double *res)
{
  const c2g__op_t *op = &mg->op;
  const int w = op->w, h = op->h;
  const size_t n = (size_t)w * h;
  float *r = (float *)malloc(sizeof(float) * n), *p = (float *)malloc(sizeof(float) * n);
  float *q = (float *)malloc(sizeof(float) * n);
  double *rows = (double *)malloc(sizeof(double) * h);
  c2g__op_apply(op, x, q);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++) r[k] = b[k] - q[k];
  double bn = sqrt(c2g__dot(b, b, w, h, rows));
  if(bn <= 0.0) bn = 1.0;
  double rn = sqrt(c2g__dot(r, r, w, h, rows)) / bn;
  int it = 0;
  if(rn > tol)
  {
    memcpy(mg->lev[0].b, r, sizeof(float) * n);
    c2g__mg_vcycle(mg, 0);
    memcpy(p, mg->lev[0].x, sizeof(float) * n);
    double rz = c2g__dot(r, mg->lev[0].x, w, h, rows);
    while(it < max_iter)
    {
      it++;
      c2g__op_apply(op, p, q);
      const double pq = c2g__dot(p, q, w, h, rows);
      if(pq <= 0.0) break;
      const float alpha = (float)(rz / pq);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(size_t k = 0; k < n; k++)
      {
        x[k] += alpha * p[k];
        r[k] -= alpha * q[k];
      }
      rn = sqrt(c2g__dot(r, r, w, h, rows)) / bn;
      if(rn <= tol) break;
      memcpy(mg->lev[0].b, r, sizeof(float) * n);
      c2g__mg_vcycle(mg, 0);
      const float *z = mg->lev[0].x;
      const double rz_new = c2g__dot(r, z, w, h, rows);
      const float beta = (float)(rz_new / rz);
      rz = rz_new;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(size_t k = 0; k < n; k++) p[k] = z[k] + beta * p[k];
    }
  }
  *iters = it;
  *res = rn;
  free(rows); free(q); free(p); free(r);
}

/* PCG on G^T D G x = b (steady state) */
C2G_INLINE void c2g__pcg_solve(const float *d11, const float *d12, const float *d22, const int w, const int h,
                               const float *b, float *x, const int max_iter, const double tol, int *iters,
                               double *res)
{
  const c2g__op_t op = { d11, d12, d22, w, h, 0.0f, 1.0f };
  c2g__mg_t mg;
  c2g__mg_build(&mg, &op);
  c2g__pcg_run(&mg, b, x, max_iter, tol, iters, res);
  c2g__mg_free(&mg);
}

/* ---- fields: c0, V, D (and optional eigen data for tests) ------------- */

typedef struct c2g_gradient_fields_t
{
  int w, h;
  float *c0;             /* L* / 100 */
  float *vx, *vy;        /* target gradient, per buffer pixel */
  float *d11, *d12, *d22;
  float *lam1, *lam2;    /* debug: eigenvalues (white = 1 units, per buffer px) */
  float *e1x, *e1y;      /* debug: principal eigenvector, sign-aligned */
} c2g_gradient_fields_t;

C2G_INLINE void c2g_gradient_fields_free(c2g_gradient_fields_t *f)
{
  free(f->c0); free(f->vx); free(f->vy); free(f->d11); free(f->d12); free(f->d22);
  free(f->lam1); free(f->lam2); free(f->e1x); free(f->e1y);
  memset(f, 0, sizeof(*f));
}

C2G_INLINE int c2g_gradient_fields(const float *rgb, const c2g_roi_t roi, const c2g_gradient_params_t *p,
                                   c2g_gradient_fields_t *f, const int debug)
{
  const int w = roi.width, h = roi.height, stride = p->stride > 0 ? p->stride : 3;
  const size_t n = (size_t)w * h;
  const float scale = roi.scale > 0.0f ? roi.scale : 1.0f;
  memset(f, 0, sizeof(*f));
  f->w = w;
  f->h = h;
  f->c0 = (float *)malloc(sizeof(float) * n);
  f->vx = (float *)malloc(sizeof(float) * n);
  f->vy = (float *)malloc(sizeof(float) * n);
  f->d11 = (float *)malloc(sizeof(float) * n);
  f->d12 = (float *)malloc(sizeof(float) * n);
  f->d22 = (float *)malloc(sizeof(float) * n);
  if(debug)
  {
    f->lam1 = (float *)malloc(sizeof(float) * n);
    f->lam2 = (float *)malloc(sizeof(float) * n);
    f->e1x = (float *)malloc(sizeof(float) * n);
    f->e1y = (float *)malloc(sizeof(float) * n);
  }
  /* m: metric channels and L*, all divided by 100, smoothed below */
  float *m = (float *)malloc(sizeof(float) * 4 * n);
  if(!f->c0 || !f->vx || !f->vy || !f->d11 || !f->d12 || !f->d22 || !m)
  {
    free(m);
    c2g_gradient_fields_free(f);
    return 1;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++)
  {
    float lab[3], u[3];
    c2g_rgb_to_lab(&p->cs, rgb + k * stride, lab);
    if(p->metric == C2G_METRIC_DIN99) c2g_lab_to_din99(lab, u);
    else memcpy(u, lab, sizeof(u));
    for(int c = 0; c < 3; c++) m[c * n + k] = u[c] / 100.0f;
    m[3 * n + k] = lab[0] / 100.0f;
    f->c0[k] = lab[0] / 100.0f;
  }
  const float sigma_px = p->sigma * scale;
  for(int c = 0; c < 4; c++) c2g__gauss_blur(m + c * n, m + c * n, w, h, sigma_px);

  const float s2 = scale * scale, kappa = p->kappa, strength = p->strength;
  const int eq3 = p->magnitude, iso = p->diffusion, dform = p->dform;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      const int mx = i + 1 < w, my = j + 1 < h;
      float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f, dlm[2] = { 0.0f, 0.0f };
      for(int c = 0; c < 3; c++)
      {
        const float *u = m + c * n;
        const float dx = mx ? u[k + 1] - u[k] : 0.0f, dy = my ? u[k + w] - u[k] : 0.0f;
        s11 += dx * dx;
        s12 += dx * dy;
        s22 += dy * dy;
        if(c == 0)
        {
          dlm[0] = dx;
          dlm[1] = dy;
        }
      }
      const float *ls = m + 3 * n;
      const float glx = mx ? ls[k + 1] - ls[k] : 0.0f, gly = my ? ls[k + w] - ls[k] : 0.0f;
      float l1, l2, e1x, e1y;
      c2g__tensor_eig(s11, s12, s22, &l1, &l2, &e1x, &e1y);
      if(e1x * glx + e1y * gly < 0.0f)
      {
        e1x = -e1x;
        e1y = -e1y;
      }
      const float mag = sqrtf(eq3 ? fmaxf(l1 - l2, 0.0f) : l1);
      const float lx = mx ? f->c0[k + 1] - f->c0[k] : 0.0f, ly = my ? f->c0[k + w] - f->c0[k] : 0.0f;
      f->vx[k] = lx + strength * (e1x * mag - dlm[0]);
      f->vy[k] = ly + strength * (e1y * mag - dlm[1]);
      /* eigenvalues per full-resolution pixel so the edge stop ignores zoom */
      c2g__diffusion_tensor(l1, l2, e1x, e1y, s2, kappa, dform, iso, &f->d11[k], &f->d12[k], &f->d22[k]);
      if(debug)
      {
        f->lam1[k] = l1;
        f->lam2[k] = l2;
        f->e1x[k] = e1x;
        f->e1y[k] = e1y;
      }
    }
  free(m);
  return 0;
}

C2G_INLINE void c2g__clip01(float *c, const size_t n)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++) c[k] = c[k] < 0.0f ? 0.0f : c[k] > 1.0f ? 1.0f : c[k];
}

/* gray (linear) from a strided RGB buffer covering the whole image */
C2G_INLINE int c2g_gradient(const float *rgb, float *gray, const c2g_roi_t roi, c2g_gradient_params_t *p)
{
  const int w = roi.width, h = roi.height;
  const size_t n = (size_t)w * h;
  const float scale = roi.scale > 0.0f ? roi.scale : 1.0f;
  c2g_gradient_fields_t f;
  if(c2g_gradient_fields(rgb, roi, p, &f, 0)) return 1;
  float *b = (float *)malloc(sizeof(float) * n), *t1 = (float *)malloc(sizeof(float) * n);
  float *t2 = (float *)malloc(sizeof(float) * n), *c = gray;
  double *rows = (double *)malloc(sizeof(double) * h);
  /* b = G^T D V */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++)
  {
    t1[k] = f.d11[k] * f.vx[k] + f.d12[k] * f.vy[k];
    t2[k] = f.d12[k] * f.vx[k] + f.d22[k] * f.vy[k];
  }
  c2g__grad_adj(t1, t2, w, h, b);
  memcpy(c, f.c0, sizeof(float) * n);
  p->iterations = 0;
  p->residual = 0.0;

  if(p->solver == C2G_SOLVER_EXPLICIT)
  {
    const c2g__op_t op = { f.d11, f.d12, f.d22, w, h, 0.0f, 1.0f };
    for(int it = 0; it < p->steps; it++)
    {
      c2g__op_apply(&op, c, t1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(size_t k = 0; k < n; k++)
      {
        const float v = c[k] - p->dt * (t1[k] - b[k]);
        c[k] = v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
      }
    }
  }
  else if(p->solver == C2G_SOLVER_STEADY)
  {
    c2g__pcg_solve(f.d11, f.d12, f.d22, w, h, b, c, p->max_iter, p->tol, &p->iterations, &p->residual);
    /* free constant: mean(c) = mean(L) */
    for(size_t k = 0; k < n; k++) t1[k] = 1.0f;
    const double diff = c2g__dot(c, t1, w, h, rows) - c2g__dot(f.c0, t1, w, h, rows);
    const float shift = (float)(diff / (double)n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(size_t k = 0; k < n; k++) c[k] -= shift;
    c2g__clip01(c, n);
  }
  else
  {
    /* implicit: total time T = radius^2 / 2 in full-res px^2, at buffer scale */
    const int steps = p->steps > 0 ? p->steps : 1;
    const double rb = (double)p->radius * scale;
    const float tau = (float)(0.5 * rb * rb / steps);
    const c2g__op_t op = { f.d11, f.d12, f.d22, w, h, 1.0f, tau };
    c2g__mg_t mg;
    c2g__mg_build(&mg, &op);
    for(int s = 0; s < steps; s++)
    {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(size_t k = 0; k < n; k++) t1[k] = c[k] + tau * b[k];
      int it = 0;
      double res = 0.0;
      c2g__pcg_run(&mg, t1, c, p->max_iter, p->tol, &it, &res);
      p->iterations += it;
      if(res > p->residual) p->residual = res;
      c2g__clip01(c, n);
    }
    c2g__mg_free(&mg);
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++) gray[k] = c2g_y_from_lstar(100.0f * c[k]);
  free(rows); free(t2); free(t1); free(b);
  c2g_gradient_fields_free(&f);
  return 0;
}

/* ------------------------------------------------------------------------ */
/* STRESS-AD: STRESS with envelopes from constrained linear anisotropic     */
/* diffusion (STREAD), Sagvold, Farup & Pedersen, "Spatio-Temporal Retinex- */
/* Inspired Envelopes with Anisotropic Diffusion", JIST 67(6) 060407, 2023,  */
/* and Sagvold's NTNU master's thesis (2023).                               */
/*                                                                          */
/* Per channel of the encoded RGB u0 (encoding as STRESS):                  */
/*   dE/dt = div(D grad E) - lambda (E - u0),  E_max >= u0, E_min <= u0      */
/* (paper Eqs. 8-9), D = E diag(d(l+), d(l-)) E^T from the Di Zenzo          */
/* structure tensor of u0, d = 1/(1 + kappa l^2) (Eq. 6), kappa = 1e4. After */
/* every step the envelope is projected onto its constraint and cut to      */
/* [0,1] (thesis Sec. 3.1); for scene-referred values the cut never moves   */
/* an envelope across u0: E_max in [u0, max(1,u0)], E_min in [min(0,u0),u0]. */
/* Start: E_max = 1, E_min = 0 (thesis: "from the top/bottom"; paper Fig. 4) */
/* or u0 (init = image). Gray: STRESS's step (c2g__stress_gray) on the      */
/* envelopes; the paper uses the envelopes for enhancement, not gray.       */
/*                                                                          */
/* implicit (default): `steps` backward-Euler steps over T = radius^2 / 2    */
/*   (full-res px, like the gradient method), each                          */
/*   ((1 + tau lambda) I + tau G^T D G) E' = E + tau lambda u0, solved by the */
/*   gradient method's PCG + multigrid (forward differences), then          */
/*   projected. lambda = attachment / T, so attachment = lambda T is the     */
/*   dimensionless strength of the data term and the result does not depend */
/*   on the buffer scale. Eigenvalues per full-res pixel.                    */
/* explicit (reference, buffer pixels, no scaling): the paper's scheme,      */
/*   `nit` Euler steps of dt with lambda = `lambda`, centred differences     */
/*   with replicated borders (Neumann) for the tensor and the diffusion.     */
/*   The paper does not state dt.                                           */
/* ------------------------------------------------------------------------ */

enum { C2G_STREAD_IMPLICIT = 0, C2G_STREAD_EXPLICIT = 1 };
enum { C2G_STREAD_INIT_BOUNDS = 0, C2G_STREAD_INIT_IMAGE = 1 };

typedef struct c2g_stread_params_t
{
  float radius;      /* full-res px (300): T = radius^2 / 2 */
  float attachment;  /* lambda T (2: local contrast as STRESS; the paper's lambda = 0.001, N = 500
                      * give 0.125 at dt = 0.25, 2 at dt = 4; it does not state dt) */
  int steps;         /* implicit steps (4) */
  float kappa;       /* (1e4) */
  float sigma;       /* Gaussian smoothing of u0 for the tensor, full-res px (0) */
  int diffusion;     /* 0 anisotropic, 1 isotropic (D = I) */
  int enhance_shadows;
  int encoding;      /* 0 linear, 1 perceptual (1) */
  int init;          /* C2G_STREAD_INIT_* */
  int solver;        /* C2G_STREAD_* */
  int nit;           /* explicit: iterations (500) */
  float dt;          /* explicit: time step (0.25) */
  float lambda;      /* explicit: data attachment per unit time (0.001) */
  int max_iter;      /* PCG iterations per solve (200) */
  float tol;         /* PCG relative residual (1e-5) */
  int stride;
  /* outputs */
  int iterations;    /* total PCG iterations */
  double residual;   /* worst final relative residual */
} c2g_stread_params_t;

C2G_INLINE void c2g_stread_params_init(c2g_stread_params_t *p)
{
  memset(p, 0, sizeof(*p));
  p->radius = 300.0f;
  p->attachment = 2.0f;
  p->steps = 4;
  p->kappa = 1e4f;
  p->sigma = 0.0f;
  p->encoding = 1;
  p->init = C2G_STREAD_INIT_BOUNDS;
  p->solver = C2G_STREAD_IMPLICIT;
  p->nit = 500;
  p->dt = 0.25f;
  p->lambda = 0.001f;
  p->max_iter = 200;
  p->tol = 1e-5f;
  p->stride = 3;
}

/* projection onto the envelope constraint plus the conditional [0,1] cut */
C2G_INLINE float c2g__stread_project(const float e, const float u, const int is_max)
{
  if(is_max)
  {
    const float hi = u > 1.0f ? u : 1.0f;
    return e < u ? u : e > hi ? hi : e;
  }
  const float lo = u < 0.0f ? u : 0.0f;
  return e > u ? u : e < lo ? lo : e;
}

/* index clamp for replicated borders */
C2G_INLINE int c2g__clampi(const int v, const int lo, const int hi)
{
  return v < lo ? lo : v > hi ? hi : v;
}

/* D from the structure tensor of n_ch planes (forward differences, as the
 * operator G; centred = 1: centred differences with replicated borders) */
C2G_INLINE void c2g__stread_tensor(const float *u, const int nch, const int w, const int h, const int centred,
                                   const float s2, const float kappa, const int iso, float *d11, float *d12,
                                   float *d22)
{
  const size_t n = (size_t)w * h;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;
      for(int c = 0; c < nch; c++)
      {
        const float *uc = u + c * n;
        float dx, dy;
        if(centred)
        {
          dx = 0.5f * (uc[(size_t)j * w + c2g__clampi(i + 1, 0, w - 1)] - uc[(size_t)j * w + c2g__clampi(i - 1, 0, w - 1)]);
          dy = 0.5f * (uc[(size_t)c2g__clampi(j + 1, 0, h - 1) * w + i] - uc[(size_t)c2g__clampi(j - 1, 0, h - 1) * w + i]);
        }
        else
        {
          dx = i + 1 < w ? uc[k + 1] - uc[k] : 0.0f;
          dy = j + 1 < h ? uc[k + w] - uc[k] : 0.0f;
        }
        s11 += dx * dx;
        s12 += dx * dy;
        s22 += dy * dy;
      }
      float l1, l2, e1x, e1y;
      c2g__tensor_eig(s11, s12, s22, &l1, &l2, &e1x, &e1y);
      c2g__diffusion_tensor(l1, l2, e1x, e1y, s2, kappa, 1, iso, &d11[k], &d12[k], &d22[k]);
    }
}

/* explicit reference step: e += dt (div(D grad e) - lambda (e - u)), centred
 * differences, replicated borders; q: 2 n scratch */
C2G_INLINE void c2g__stread_explicit_step(float *e, const float *u, const float *d11, const float *d12,
                                          const float *d22, const int w, const int h, const float dt,
                                          const float lambda, float *qx, float *qy)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      const float gx = 0.5f * (e[(size_t)j * w + c2g__clampi(i + 1, 0, w - 1)] - e[(size_t)j * w + c2g__clampi(i - 1, 0, w - 1)]);
      const float gy = 0.5f * (e[(size_t)c2g__clampi(j + 1, 0, h - 1) * w + i] - e[(size_t)c2g__clampi(j - 1, 0, h - 1) * w + i]);
      qx[k] = d11[k] * gx + d12[k] * gy;
      qy[k] = d12[k] * gx + d22[k] * gy;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int j = 0; j < h; j++)
    for(int i = 0; i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      const float div = 0.5f * (qx[(size_t)j * w + c2g__clampi(i + 1, 0, w - 1)] - qx[(size_t)j * w + c2g__clampi(i - 1, 0, w - 1)])
                        + 0.5f * (qy[(size_t)c2g__clampi(j + 1, 0, h - 1) * w + i] - qy[(size_t)c2g__clampi(j - 1, 0, h - 1) * w + i]);
      e[k] += dt * (div - lambda * (e[k] - u[k]));
    }
}

/* gray (linear) from a strided RGB buffer covering the whole image; env
 * (optional, 6 w h floats) receives E_max of R, G, B then E_min of R, G, B.
 * Returns 0, or 1 when out of memory. */
C2G_INLINE int c2g_stread(const float *rgb, float *gray, const c2g_roi_t roi, c2g_stread_params_t *p, float *env)
{
  const int w = roi.width, h = roi.height, stride = p->stride > 0 ? p->stride : 3;
  const size_t n = (size_t)w * h;
  const float scale = roi.scale > 0.0f ? roi.scale : 1.0f;
  const int explicit_ = p->solver == C2G_STREAD_EXPLICIT;
  float *u = (float *)malloc(sizeof(float) * 3 * n);
  float *d11 = (float *)malloc(sizeof(float) * n), *d12 = (float *)malloc(sizeof(float) * n);
  float *d22 = (float *)malloc(sizeof(float) * n), *e = (float *)malloc(sizeof(float) * n);
  float *t = (float *)malloc(sizeof(float) * 2 * n), *nom = (float *)calloc(n, sizeof(float));
  float *den = (float *)calloc(n, sizeof(float));
  if(!u || !d11 || !d12 || !d22 || !e || !t || !nom || !den)
  {
    free(u); free(d11); free(d12); free(d22); free(e); free(t); free(nom); free(den);
    return 1;
  }
  p->iterations = 0;
  p->residual = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++)
    for(int c = 0; c < 3; c++) u[c * n + k] = c2g_encode(p->encoding, rgb[k * stride + c]);

  /* diffusion tensor, from u0 (optionally smoothed) */
  {
    const float sigma_px = p->sigma * (explicit_ ? 1.0f : scale);
    const float *src = u;
    float *sm = NULL;
    if(sigma_px > 0.1f)
    {
      sm = (float *)malloc(sizeof(float) * 3 * n);
      if(sm)
      {
        for(int c = 0; c < 3; c++) c2g__gauss_blur(u + c * n, sm + c * n, w, h, sigma_px);
        src = sm;
      }
    }
    c2g__stread_tensor(src, 3, w, h, explicit_, explicit_ ? 1.0f : scale * scale, p->kappa, p->diffusion, d11,
                       d12, d22);
    free(sm);
  }

  c2g__mg_t mg;
  memset(&mg, 0, sizeof(mg));
  float tau = 0.0f, a_step = 0.0f;
  const int steps = p->steps > 0 ? p->steps : 1;
  if(!explicit_)
  {
    /* T and lambda at buffer scale: tau lambda = attachment / steps */
    const double rb = (double)p->radius * scale;
    const double T = 0.5 * rb * rb;
    tau = (float)(T / steps);
    a_step = T > 0.0 ? p->attachment / steps : 0.0f;
    if(T > 0.0)
    {
      const c2g__op_t op = { d11, d12, d22, w, h, 1.0f + a_step, tau };
      c2g__mg_build(&mg, &op);
    }
  }

  /* the six envelopes are independent: each runs all its steps in turn */
  for(int is_max = 1; is_max >= 0; is_max--)
    for(int c = 0; c < 3; c++)
    {
      const float *uc = u + c * n;
      for(size_t k = 0; k < n; k++)
        e[k] = p->init == C2G_STREAD_INIT_IMAGE ? uc[k] : c2g__stread_project(is_max ? 1.0f : 0.0f, uc[k], is_max);
      if(explicit_)
      {
        for(int it = 0; it < p->nit; it++)
        {
          c2g__stread_explicit_step(e, uc, d11, d12, d22, w, h, p->dt, p->lambda, t, t + n);
          for(size_t k = 0; k < n; k++) e[k] = c2g__stread_project(e[k], uc[k], is_max);
        }
      }
      else if(mg.nlev > 0)
      {
        for(int s = 0; s < steps; s++)
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
          for(size_t k = 0; k < n; k++) t[k] = e[k] + a_step * uc[k];
          int it = 0;
          double res = 0.0;
          c2g__pcg_run(&mg, t, e, p->max_iter, p->tol, &it, &res);
          p->iterations += it;
          if(res > p->residual) p->residual = res;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
          for(size_t k = 0; k < n; k++) e[k] = c2g__stread_project(e[k], uc[k], is_max);
        }
      }
      if(env) memcpy(env + ((is_max ? 0 : 3) + c) * n, e, sizeof(float) * n);
      /* accumulate the squared terms of c2g__stress_gray */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(size_t k = 0; k < n; k++)
      {
        if(is_max)
          den[k] += (uc[k] - e[k]) * (uc[k] - e[k]);
        else
        {
          const float a = p->enhance_shadows ? uc[k] - e[k] : uc[k];
          nom[k] += a * a;
        }
      }
    }
  c2g__mg_free(&mg);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(size_t k = 0; k < n; k++)
  {
    const float nm = sqrtf(nom[k]), dn = sqrtf(den[k]);
    const float sum = nm + dn;
    gray[k] = c2g_decode(p->encoding, sum > 0.0f ? nm / sum : 0.5f);
  }
  free(u); free(d11); free(d12); free(d22); free(e); free(t); free(nom); free(den);
  return 0;
}
