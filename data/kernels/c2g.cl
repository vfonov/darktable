/*
    This file is part of darktable,
    copyright (c) 2026 darktable developers.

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

/* c2g (colour to gray): OpenCL versions of the per-pixel global mix and of
 * STRESS. They follow src/iop/c2g_core.h operation by operation (same
 * hashing, sampling order and envelope); see that file for the algorithms.
 * The STRESS sampling is a port of gegl:c2g (GEGL, LGPL-3.0-or-later,
 * Copyright 2007 Øyvind Kolås, Ivar Farup, Allesandro Rizzi). */

#include "common.h"

#define C2G_STRESS_ANGLE_PRIME 95273
#define C2G_STRESS_MAX_RETRIES 256

static inline float c2g_oetf(const float x)
{
  const float a = fabs(x);
  const float y = a <= 0.0031308f ? 12.92f * a : 1.055f * pow(a, 1.0f / 2.4f) - 0.055f;
  return copysign(y, x);
}

static inline float c2g_eotf(const float x)
{
  const float a = fabs(x);
  const float y = a <= 0.04045f ? a / 12.92f : pow((a + 0.055f) / 1.055f, 2.4f);
  return copysign(y, x);
}

static inline float c2g_enc(const int enc, const float v)
{
  return enc ? c2g_oetf(v) : v;
}

static inline float c2g_dec(const int enc, const float v)
{
  return enc ? c2g_eotf(v) : v;
}

static inline ulong c2g_splitmix64(ulong x)
{
  x += 0x9E3779B97F4A7C15UL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

static inline ulong c2g_hash4(const ulong a, const ulong b, const ulong c, const ulong d)
{
  ulong h = c2g_splitmix64(a);
  h = c2g_splitmix64(h ^ b);
  h = c2g_splitmix64(h ^ c);
  return c2g_splitmix64(h ^ d);
}

static inline float c2g_unit(const ulong h)
{
  return (float)(h >> 40) * (1.0f / 16777216.0f);
}

/* gray = Y + strength * (method - Y), alpha kept */
static inline float4 c2g_out(const float4 px, const float g, const float4 yrow, const float strength)
{
  const float Y = yrow.x * px.x + yrow.y * px.y + yrow.z * px.z;
  const float v = Y + strength * (g - Y);
  return (float4)(v, v, v, px.w);
}

kernel void
c2g_global(read_only image2d_t in, write_only image2d_t out, const int width, const int height,
           const float4 weights, const int enc, const float4 yrow, const float strength)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  const float4 px = read_imagef(in, sampleri, (int2)(x, y));
  const float g = c2g_dec(enc, weights.x * c2g_enc(enc, px.x) + weights.y * c2g_enc(enc, px.y)
                                   + weights.z * c2g_enc(enc, px.z));
  write_imagef(out, (int2)(x, y), c2g_out(px, g, yrow, strength));
}

/* encoded copy of the input (3 floats per pixel), as the CPU path does */
kernel void
c2g_encode(read_only image2d_t in, global float *encbuf, const int width, const int height, const int enc)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  const float4 px = read_imagef(in, sampleri, (int2)(x, y));
  const size_t k = 3 * ((size_t)y * width + x);
  encbuf[k + 0] = c2g_enc(enc, px.x);
  encbuf[k + 1] = c2g_enc(enc, px.y);
  encbuf[k + 2] = c2g_enc(enc, px.z);
}

/* one work item per output pixel; (dx, dy): output origin in the input buffer
 * (W x H); (ox, oy) = round(x0 * scale), global buffer coordinates of the
 * input origin; (x0, y0): full-image coordinates of the input origin */
kernel void
c2g_stress(read_only image2d_t in, global const float *encbuf, write_only image2d_t out,
           const int W, const int H, const int wo, const int ho, const int dx, const int dy,
           const int ox, const int oy, const float x0, const float y0, const float scale,
           const float radius_px, const int samples, const int iterations, const int enhance,
           const int enc, const ulong seed, global const float *lut_cos, global const float *lut_sin,
           const float4 yrow, const float strength)
{
  const int io = get_global_id(0);
  const int jo = get_global_id(1);
  if(io >= wo || jo >= ho) return;
  const int i = io + dx, j = jo + dy;

  const long Yf = (long)floor(y0 + (j + 0.5f) / scale);
  const long Xf = (long)floor(x0 + (i + 0.5f) / scale);
  const float gy = (float)(oy + j);
  const float gx = (float)(ox + i);
  const ulong key = ((ulong)(uint)Xf << 32) | (ulong)(uint)Yf;
  const uint k0 = (uint)(c2g_hash4(seed, key, 0, 0) % C2G_STRESS_ANGLE_PRIME);

  global const float *pixel = encbuf + 3 * ((size_t)j * W + i);
  const float p0 = pixel[0], p1 = pixel[1], p2 = pixel[2];
  float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f, rs0 = 0.0f, rs1 = 0.0f, rs2 = 0.0f;
  uint attempt = 0;
  for(int it = 0; it < iterations; it++)
  {
    float mn0 = p0, mn1 = p1, mn2 = p2, mx0 = p0, mx1 = p1, mx2 = p2;
    for(int s = 0; s < samples; s++)
    {
      global const float *smp = pixel;
      for(int retry = 0; retry < C2G_STRESS_MAX_RETRIES; retry++)
      {
        const uint idx = (uint)(((ulong)k0 + (ulong)attempt) % C2G_STRESS_ANGLE_PRIME);
        const float u = c2g_unit(c2g_hash4(seed, key, 1, attempt));
        attempt++;
        const float rm = u * u * radius_px;
        const float o0 = rm * lut_cos[idx], o1 = rm * lut_sin[idx];
        const long sx = (long)floor(gx + o0) - ox, sy = (long)floor(gy + o1) - oy;
        if(sx >= 0 && sx < W && sy >= 0 && sy < H)
        {
          smp = encbuf + 3 * ((size_t)sy * W + sx);
          break;
        }
      }
      mn0 = fmin(mn0, smp[0]); mx0 = fmax(mx0, smp[0]);
      mn1 = fmin(mn1, smp[1]); mx1 = fmax(mx1, smp[1]);
      mn2 = fmin(mn2, smp[2]); mx2 = fmax(mx2, smp[2]);
    }
    const float r0 = mx0 - mn0, r1 = mx1 - mn1, r2 = mx2 - mn2;
    rb0 += r0 > 0.0f ? (p0 - mn0) / r0 : 0.5f;
    rb1 += r1 > 0.0f ? (p1 - mn1) / r1 : 0.5f;
    rb2 += r2 > 0.0f ? (p2 - mn2) / r2 : 0.5f;
    rs0 += r0;
    rs1 += r1;
    rs2 += r2;
  }
  const float p[3] = { p0, p1, p2 };
  const float rb[3] = { rb0, rb1, rb2 }, rs[3] = { rs0, rs1, rs2 };
  float nom = 0.0f, den = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    const float b = rb[c] / iterations, range = rs[c] / iterations;
    const float max_env = p[c] + (1.0f - b) * range;
    const float min_env = p[c] - b * range;
    const float a = enhance ? p[c] - min_env : p[c];
    nom += a * a;
    den += (p[c] - max_env) * (p[c] - max_env);
  }
  nom = sqrt(nom);
  den = sqrt(den);
  const float sum = nom + den;
  const float ratio = sum > 0.0f ? nom / sum : 0.5f;
  const float g = c2g_dec(enc, ratio);

  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  write_imagef(out, (int2)(io, jo), c2g_out(px, g, yrow, strength));
}
