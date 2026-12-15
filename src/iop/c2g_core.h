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
