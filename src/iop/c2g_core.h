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
