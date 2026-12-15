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
      float nom = 0.0f, den = 0.0f;
      for(int c = 0; c < 3; c++)
      {
        const float rb = rb_sum[c] / iterations, range = range_sum[c] / iterations;
        const float max_env = pixel[c] + (1.0f - rb) * range;
        const float min_env = pixel[c] - rb * range;
        const float a = enhance ? pixel[c] - min_env : pixel[c];
        nom += a * a;
        den += (pixel[c] - max_env) * (pixel[c] - max_env);
      }
      nom = sqrtf(nom);
      den = sqrtf(den);
      const float sum = nom + den;
      const float ratio = sum > 0.0f ? nom / sum : 0.5f;
      gray[(size_t)j * W + i] = c2g_decode(enc, ratio);
    }
  }
  free(lut_sin);
  free(lut_cos);
  free(encbuf);
}
