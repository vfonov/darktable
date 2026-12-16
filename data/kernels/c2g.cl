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

/* ------------------------------------------------------------------------ */
/* Gradient method (Farup 2018): fields, implicit steps solved by PCG with   */
/* an aggregation multigrid preconditioner. Each kernel is the OpenCL form   */
/* of the function named in its comment in src/iop/c2g_core.h; the host side */
/* is src/iop/c2g_cl_gradient.h. Buffers are w x h float planes, row-major.  */
/* ------------------------------------------------------------------------ */

static inline float c2g_lab_f(const float t)
{
  const float eps = 216.0f / 24389.0f, kappa = 24389.0f / 27.0f;
  return t > eps ? cbrt(t) : (kappa * t + 16.0f) / 116.0f;
}

static inline float c2g_y_from_lstar(const float l)
{
  const float eps = 216.0f / 24389.0f, kappa = 24389.0f / 27.0f;
  const float f = (l + 16.0f) / 116.0f;
  const float f3 = f * f * f;
  return f3 > eps ? f3 : (116.0f * f - 16.0f) / kappa;
}

/* c2g_gradient_fields, first loop: m = metric channels / 100 (4 planes, the
 * last one L* / 100) and c0 = L* / 100. r0..r2: rows of RGB -> XYZ, iw: 1 /
 * XYZ of RGB (1,1,1) */
kernel void
c2g_grad_metric(read_only image2d_t in, global float *m, global float *c0, const int w, const int h,
                const float4 r0, const float4 r1, const float4 r2, const float4 iw, const int din99)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float fx = c2g_lab_f((r0.x * px.x + r0.y * px.y + r0.z * px.z) * iw.x);
  const float fy = c2g_lab_f((r1.x * px.x + r1.y * px.y + r1.z * px.z) * iw.y);
  const float fz = c2g_lab_f((r2.x * px.x + r2.y * px.y + r2.z * px.z) * iw.z);
  const float L = 116.0f * fy - 16.0f, A = 500.0f * (fx - fy), B = 200.0f * (fy - fz);
  float u0 = L, u1 = A, u2 = B;
  if(din99)
  {
    /* c2g_lab_to_din99 */
    const float c16 = 0.96126169593831886f, s16 = 0.27563735581699916f;
    const float e = A * c16 + B * s16;
    const float f = 0.7f * (-A * s16 + B * c16);
    const float C = sqrt(e * e + f * f);
    const float sc = C > 0.0f ? log(1.0f + 0.045f * C) / (0.045f * C) : 1.0f;
    u0 = 105.51f * log(1.0f + 0.0158f * L);
    u1 = e * sc;
    u2 = f * sc;
  }
  const size_t n = (size_t)w * h, k = (size_t)j * w + i;
  m[k] = u0 / 100.0f;
  m[n + k] = u1 / 100.0f;
  m[2 * n + k] = u2 / 100.0f;
  m[3 * n + k] = L / 100.0f;
  c0[k] = L / 100.0f;
}

/* c2g__gauss_blur, one pass: horizontal (vertical = 0) or vertical,
 * clamp-to-edge, weights kw[0 .. 2r]; reads plane pin of `in`, writes plane
 * pout of `out` (planes of w x h floats) */
kernel void
c2g_grad_blur(global const float *in, global float *out, const int w, const int h,
              global const float *kw, const int r, const int vertical, const int pin, const int pout)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= w || y >= h) return;
  const size_t n = (size_t)w * h;
  global const float *src = in + pin * n;
  float s = 0.0f;
  if(vertical)
    for(int i = -r; i <= r; i++)
    {
      const int yy = clamp(y + i, 0, h - 1);
      s += kw[i + r] * src[(size_t)yy * w + x];
    }
  else
    for(int i = -r; i <= r; i++)
    {
      const int xx = clamp(x + i, 0, w - 1);
      s += kw[i + r] * src[(size_t)y * w + xx];
    }
  out[pout * n + (size_t)y * w + x] = s;
}

/* c2g__tensor_eig: eigenvalues l1 >= l2 >= 0 and the principal eigenvector
 * (unaligned sign) of the structure tensor */
static inline void c2g_tensor_eig(const float s11, const float s12, const float s22, float *l1, float *l2,
                                  float *e1x, float *e1y)
{
  const float disc = sqrt((s11 - s22) * (s11 - s22) + 4.0f * s12 * s12);
  *l1 = fmax(0.5f * (s11 + s22 + disc), 0.0f);
  *l2 = fmax(0.5f * (s11 + s22 - disc), 0.0f);
  const float th = 0.5f * atan2(2.0f * s12, s11 - s22);
  *e1x = cos(th);
  *e1y = sin(th);
}

/* c2g__diffusion_tensor: D = E diag(d(l1 s2), d(l2 s2)) E^T, e2 = (-e1y, e1x) */
static inline void c2g_diffusion_tensor(const float l1, const float l2, const float e1x, const float e1y,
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
  const float a1 = fmax(l1 * s2, 0.0f), a2 = fmax(l2 * s2, 0.0f);
  const float da = 1.0f / (1.0f + kappa * (dform ? a1 * a1 : a1));
  const float db = 1.0f / (1.0f + kappa * (dform ? a2 * a2 : a2));
  *d11 = da * e1x * e1x + db * e1y * e1y;
  *d12 = (da - db) * e1x * e1y;
  *d22 = da * e1y * e1y + db * e1x * e1x;
}

/* c2g_gradient_fields, second loop: structure tensor, V and D */
kernel void
c2g_grad_fields(global const float *m, global const float *c0, global float *vx, global float *vy,
                global float *d11, global float *d12, global float *d22, const int w, const int h,
                const float s2, const float kappa, const float strength, const int eq3, const int iso,
                const int dform)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t n = (size_t)w * h, k = (size_t)j * w + i;
  const int mx = i + 1 < w, my = j + 1 < h;
  float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f, dl0 = 0.0f, dl1 = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    global const float *u = m + c * n;
    const float dx = mx ? u[k + 1] - u[k] : 0.0f, dy = my ? u[k + w] - u[k] : 0.0f;
    s11 += dx * dx;
    s12 += dx * dy;
    s22 += dy * dy;
    if(c == 0)
    {
      dl0 = dx;
      dl1 = dy;
    }
  }
  global const float *ls = m + 3 * n;
  const float glx = mx ? ls[k + 1] - ls[k] : 0.0f, gly = my ? ls[k + w] - ls[k] : 0.0f;
  float l1, l2, e1x, e1y;
  c2g_tensor_eig(s11, s12, s22, &l1, &l2, &e1x, &e1y);
  if(e1x * glx + e1y * gly < 0.0f)
  {
    e1x = -e1x;
    e1y = -e1y;
  }
  const float mag = sqrt(eq3 ? fmax(l1 - l2, 0.0f) : l1);
  const float lx = mx ? c0[k + 1] - c0[k] : 0.0f, ly = my ? c0[k + w] - c0[k] : 0.0f;
  vx[k] = lx + strength * (e1x * mag - dl0);
  vy[k] = ly + strength * (e1y * mag - dl1);
  /* eigenvalues per full-resolution pixel */
  float a11, a12, a22;
  c2g_diffusion_tensor(l1, l2, e1x, e1y, s2, kappa, dform, iso, &a11, &a12, &a22);
  d11[k] = a11;
  d12[k] = a12;
  d22[k] = a22;
}

/* (vx, vy) <- D (vx, vy), in place */
kernel void
c2g_grad_dv(global float *vx, global float *vy, global const float *d11, global const float *d12,
            global const float *d22, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  const float x = vx[k], y = vy[k];
  vx[k] = d11[k] * x + d12[k] * y;
  vy[k] = d12[k] * x + d22[k] * y;
}

/* c2g__grad_adj */
kernel void
c2g_grad_adj(global const float *qx, global const float *qy, global float *out, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  float s = 0.0f;
  if(i + 1 < w) s -= qx[k];
  if(i > 0) s += qx[k - 1];
  if(j + 1 < h) s -= qy[k];
  if(j > 0) s += qy[k - w];
  out[k] = s;
}

/* c2g__flux */
static inline float2 c2g_flux(global const float *x, global const float *d11, global const float *d12,
                              global const float *d22, const int w, const int h, const int i, const int j)
{
  const size_t k = (size_t)j * w + i;
  const int mx = i + 1 < w, my = j + 1 < h;
  const float gx = mx ? x[k + 1] - x[k] : 0.0f, gy = my ? x[k + w] - x[k] : 0.0f;
  return (float2)(mx ? d11[k] * gx + d12[k] * gy : 0.0f, my ? d12[k] * gx + d22[k] * gy : 0.0f);
}

/* c2g__op_point: (alpha I + tau G^T D G) x at (i, j) */
static inline float c2g_op_point(global const float *x, global const float *d11, global const float *d12,
                                 global const float *d22, const int w, const int h, const float alpha,
                                 const float tau, const int i, const int j)
{
  float2 q = c2g_flux(x, d11, d12, d22, w, h, i, j);
  float s = -q.x - q.y;
  if(i > 0)
  {
    q = c2g_flux(x, d11, d12, d22, w, h, i - 1, j);
    s += q.x;
  }
  if(j > 0)
  {
    q = c2g_flux(x, d11, d12, d22, w, h, i, j - 1);
    s += q.y;
  }
  return alpha * x[(size_t)j * w + i] + tau * s;
}

/* c2g__op_apply */
kernel void
c2g_grad_op(global const float *x, global float *y, global const float *d11, global const float *d12,
            global const float *d22, const int w, const int h, const float alpha, const float tau)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  y[(size_t)j * w + i] = c2g_op_point(x, d11, d12, d22, w, h, alpha, tau, i, j);
}

/* c2g__mg_build: level-0 diagonal */
kernel void
c2g_mg_diag0(global float *diag, global const float *d11, global const float *d12, global const float *d22,
             const int w, const int h, const float alpha, const float tau)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  const int mx = i + 1 < w, my = j + 1 < h;
  float s = (mx ? d11[k] : 0.0f) + (mx && my ? 2.0f * d12[k] : 0.0f) + (my ? d22[k] : 0.0f);
  if(i > 0) s += d11[k - 1];
  if(j > 0) s += d22[k - w];
  const float d = alpha + tau * s;
  diag[k] = d > 0.0f ? d : 1.0f;
}

/* c2g__mg_build, level 1 (c2g__assemble_cell): gathered per coarse node
 * (I, J) over the fine cells whose nodes aggregate into it, in the CPU's
 * order (rows, then columns, then element entries) */
kernel void
c2g_mg_assemble1(global float *st, global const float *d11, global const float *d12, global const float *d22,
                 const int w, const int h, const int cw, const int ch, const float alpha, const float tau)
{
  const int I = get_global_id(0);
  const int J = get_global_id(1);
  if(I >= cw || J >= ch) return;
  float acc[9] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for(int j = 2 * J - 1; j <= 2 * J + 1; j++)
  {
    if(j < 0 || j >= h) continue;
    for(int i = max(2 * I - 1, 0); i <= 2 * I + 1 && i < w; i++)
    {
      const size_t k = (size_t)j * w + i;
      const int mx = i + 1 < w, my = j + 1 < h;
      if(!mx && !my) continue;
      const float a = mx ? tau * d11[k] : 0.0f, b = (mx && my) ? tau * d12[k] : 0.0f,
                  c = my ? tau * d22[k] : 0.0f;
      const int ni[3] = { i, i + 1, i }, nj[3] = { j, j, j + 1 };
      const int valid[3] = { 1, mx, my };
      const float K[3][3] = { { a + 2.0f * b + c, -a - b, -c - b }, { -a - b, a, b }, { -c - b, b, c } };
      for(int p = 0; p < 3; p++)
      {
        if(!valid[p] || nj[p] / 2 != J || ni[p] / 2 != I) continue;
        for(int q = 0; q < 3; q++)
        {
          if(!valid[q] || K[p][q] == 0.0f) continue;
          const int dx = ni[q] / 2 - I, dy = nj[q] / 2 - J;
          acc[(dy + 1) * 3 + (dx + 1)] += K[p][q];
        }
      }
    }
  }
  const int nx = (2 * I + 1 < w) ? 2 : 1, ny = (2 * J + 1 < h) ? 2 : 1;
  acc[4] += alpha * nx * ny;
  global float *o = st + 9 * ((size_t)J * cw + I);
  for(int t = 0; t < 9; t++) o[t] = acc[t];
}

/* c2g__mg_build, deeper levels: Galerkin from the finer stencils */
kernel void
c2g_mg_coarsen(global const float *fst, global float *cst, const int fw, const int fh, const int cw,
               const int ch)
{
  const int I = get_global_id(0);
  const int J = get_global_id(1);
  if(I >= cw || J >= ch) return;
  float acc[9] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for(int cj = 2 * J; cj <= 2 * J + 1 && cj < fh; cj++)
    for(int ci = 2 * I; ci <= 2 * I + 1 && ci < fw; ci++)
    {
      global const float *fs = fst + 9 * ((size_t)cj * fw + ci);
      for(int dy = -1; dy <= 1; dy++)
        for(int dx = -1; dx <= 1; dx++)
        {
          const float v = fs[(dy + 1) * 3 + (dx + 1)];
          if(v == 0.0f) continue;
          const int ni = ci + dx, nj = cj + dy;
          if(ni < 0 || nj < 0 || ni >= fw || nj >= fh) continue;
          acc[(nj / 2 - J + 1) * 3 + (ni / 2 - I + 1)] += v;
        }
    }
  global float *o = cst + 9 * ((size_t)J * cw + I);
  for(int t = 0; t < 9; t++) o[t] = acc[t];
}

/* c2g__mg_smooth, level 0, one colour (pi, pj) of the 4-colour sweep */
kernel void
c2g_mg_smooth0(global float *x, global const float *b, global const float *diag, global const float *d11,
               global const float *d12, global const float *d22, const int w, const int h, const float alpha,
               const float tau, const int pi, const int pj)
{
  const int i = pi + 2 * (int)get_global_id(0);
  const int j = pj + 2 * (int)get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  x[k] += (b[k] - c2g_op_point(x, d11, d12, d22, w, h, alpha, tau, i, j)) / diag[k];
}

/* c2g__stencil_offdiag */
static inline float c2g_stencil_offdiag(global const float *st, global const float *x, const int w,
                                        const int i, const int j)
{
  global const float *s = st + 9 * ((size_t)j * w + i);
  float acc = 0.0f;
  for(int dy = -1; dy <= 1; dy++)
    for(int dx = -1; dx <= 1; dx++)
    {
      if(!dx && !dy) continue;
      const float v = s[(dy + 1) * 3 + (dx + 1)];
      if(v != 0.0f) acc += v * x[(size_t)(j + dy) * w + (i + dx)];
    }
  return acc;
}

/* c2g__mg_smooth, levels >= 1 */
kernel void
c2g_mg_smooth_st(global float *x, global const float *b, global const float *st, const int w, const int h,
                 const int pi, const int pj)
{
  const int i = pi + 2 * (int)get_global_id(0);
  const int j = pj + 2 * (int)get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  const float d = st[9 * k + 4];
  if(d > 0.0f) x[k] = (b[k] - c2g_stencil_offdiag(st, x, w, i, j)) / d;
}

/* c2g__mg_residual, level 0 */
kernel void
c2g_mg_resid0(global const float *x, global const float *b, global float *r, global const float *d11,
              global const float *d12, global const float *d22, const int w, const int h, const float alpha,
              const float tau)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  r[k] = b[k] - c2g_op_point(x, d11, d12, d22, w, h, alpha, tau, i, j);
}

/* c2g__mg_residual, levels >= 1 */
kernel void
c2g_mg_resid_st(global const float *x, global const float *b, global float *r, global const float *st,
                const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  r[k] = b[k] - (st[9 * k + 4] * x[k] + c2g_stencil_offdiag(st, x, w, i, j));
}

/* c2g__mg_vcycle: restriction (sum over the 2x2 aggregate) */
kernel void
c2g_mg_restrict(global const float *fr, global float *cb, const int fw, const int fh, const int cw,
                const int ch)
{
  const int I = get_global_id(0);
  const int J = get_global_id(1);
  if(I >= cw || J >= ch) return;
  float s = 0.0f;
  for(int j = 2 * J; j <= 2 * J + 1 && j < fh; j++)
    for(int i = 2 * I; i <= 2 * I + 1 && i < fw; i++) s += fr[(size_t)j * fw + i];
  cb[(size_t)J * cw + I] = s;
}

/* c2g__mg_vcycle: piecewise-constant prolongation, added */
kernel void
c2g_mg_prolong(global const float *cx, global float *fx, const int fw, const int fh, const int cw)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= fw || j >= fh) return;
  fx[(size_t)j * fw + i] += cx[(size_t)(j / 2) * cw + i / 2];
}

/* vector helpers on w x h planes */
kernel void
c2g_vfill(global float *x, const int w, const int h, const float v)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  x[(size_t)j * w + i] = v;
}

kernel void
c2g_vcopy(global const float *x, global float *y, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  y[(size_t)j * w + i] = x[(size_t)j * w + i];
}

/* r = b - q */
kernel void
c2g_vsub(global const float *b, global const float *q, global float *r, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  r[k] = b[k] - q[k];
}

/* x += alpha p, r -= alpha q */
kernel void
c2g_vaxpy2(global float *x, global float *r, global const float *p, global const float *q, const int w,
           const int h, const float alpha)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  x[k] += alpha * p[k];
  r[k] -= alpha * q[k];
}

/* p = z + beta p */
kernel void
c2g_vxpby(global float *p, global const float *z, const int w, const int h, const float beta)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  p[k] = z[k] + beta * p[k];
}

/* t = c + tau b */
kernel void
c2g_vstep(global const float *c, global const float *b, global float *t, const int w, const int h,
          const float tau)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  t[k] = c[k] + tau * b[k];
}

kernel void
c2g_vclip(global float *c, const int w, const int h)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  c[k] = clamp(c[k], 0.0f, 1.0f);
}

/* dot product partials: work group g sums elements g*L+l, g*L+l + G*L, ...
 * (L = local size, G = number of groups) and reduces them in a fixed tree;
 * the host adds the G partials in double. Deterministic for a given G, L. */
kernel void
c2g_vdot(global const float *a, global const float *b, global float *partial, const int n,
         local float *scratch)
{
  const int l = get_local_id(0), L = get_local_size(0);
  const int g = get_group_id(0), G = get_num_groups(0);
  float s = 0.0f;
  for(size_t k = (size_t)g * L + l; k < (size_t)n; k += (size_t)G * L) s += a[k] * b[k];
  scratch[l] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for(int o = L / 2; o > 0; o >>= 1)
  {
    if(l < o) scratch[l] += scratch[l + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(l == 0) partial[g] = scratch[0];
}

/* output: gray = Y(100 c), blended with the luminance, cropped to roi_out;
 * (dx, dy): output origin in the w-wide input buffer */
kernel void
c2g_grad_out(read_only image2d_t in, global const float *c, write_only image2d_t out, const int w,
             const int wo, const int ho, const int dx, const int dy, const float4 yrow, const float strength)
{
  const int io = get_global_id(0);
  const int jo = get_global_id(1);
  if(io >= wo || jo >= ho) return;
  const int i = io + dx, j = jo + dy;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float g = c2g_y_from_lstar(100.0f * c[(size_t)j * w + i]);
  write_imagef(out, (int2)(io, jo), c2g_out(px, g, yrow, strength));
}

/* ---- STRESS-AD (c2g_stread, implicit solver) ----------------------------- */

/* c2g__stread_project: constraint plus the [0,1] cut that never crosses u */
static inline float c2g_stread_proj(const float e, const float u, const int is_max)
{
  if(is_max)
  {
    const float hi = u > 1.0f ? u : 1.0f;
    return e < u ? u : e > hi ? hi : e;
  }
  const float lo = u < 0.0f ? u : 0.0f;
  return e > u ? u : e < lo ? lo : e;
}

/* encoded RGB planes u (3 w h floats) */
kernel void
c2g_stread_encode(read_only image2d_t in, global float *u, const int w, const int h, const int enc)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t n = (size_t)w * h, k = (size_t)j * w + i;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  u[k] = c2g_enc(enc, px.x);
  u[n + k] = c2g_enc(enc, px.y);
  u[2 * n + k] = c2g_enc(enc, px.z);
}

/* c2g__stread_tensor, forward differences: D from the 3 planes of u */
kernel void
c2g_stread_tensor(global const float *u, global float *d11, global float *d12, global float *d22, const int w,
                  const int h, const float s2, const float kappa, const int iso)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t n = (size_t)w * h, k = (size_t)j * w + i;
  const int mx = i + 1 < w, my = j + 1 < h;
  float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;
  for(int c = 0; c < 3; c++)
  {
    global const float *uc = u + c * n;
    const float dx = mx ? uc[k + 1] - uc[k] : 0.0f, dy = my ? uc[k + w] - uc[k] : 0.0f;
    s11 += dx * dx;
    s12 += dx * dy;
    s22 += dy * dy;
  }
  float l1, l2, e1x, e1y, a11, a12, a22;
  c2g_tensor_eig(s11, s12, s22, &l1, &l2, &e1x, &e1y);
  c2g_diffusion_tensor(l1, l2, e1x, e1y, s2, kappa, 1, iso, &a11, &a12, &a22);
  d11[k] = a11;
  d12[k] = a12;
  d22[k] = a22;
}

/* start: projected white/black, or u (from_image) */
kernel void
c2g_stread_init(global float *e, global const float *u, const int w, const int h, const int c, const int is_max,
                const int from_image)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  const float uc = u[c * (size_t)w * h + k];
  e[k] = from_image ? uc : c2g_stread_proj(is_max ? 1.0f : 0.0f, uc, is_max);
}

/* right-hand side t = e + a u */
kernel void
c2g_stread_rhs(global const float *e, global const float *u, global float *t, const int w, const int h,
               const int c, const float a)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  t[k] = e[k] + a * u[c * (size_t)w * h + k];
}

kernel void
c2g_stread_project(global float *e, global const float *u, const int w, const int h, const int c,
                   const int is_max)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  e[k] = c2g_stread_proj(e[k], u[c * (size_t)w * h + k], is_max);
}

/* squared terms of c2g__stress_gray, accumulated over the channels in order */
kernel void
c2g_stread_accum(global const float *e, global const float *u, global float *nom, global float *den,
                 const int w, const int h, const int c, const int is_max, const int enhance)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  const float uc = u[c * (size_t)w * h + k];
  if(is_max)
    den[k] += (uc - e[k]) * (uc - e[k]);
  else
  {
    const float a = enhance ? uc - e[k] : uc;
    nom[k] += a * a;
  }
}

/* gray = dec(|nom| / (|nom| + |den|)), blended with the luminance, cropped */
kernel void
c2g_stread_out(read_only image2d_t in, global const float *nom, global const float *den,
               write_only image2d_t out, const int w, const int wo, const int ho, const int dx, const int dy,
               const int enc, const float4 yrow, const float strength)
{
  const int io = get_global_id(0);
  const int jo = get_global_id(1);
  if(io >= wo || jo >= ho) return;
  const int i = io + dx, j = jo + dy;
  const size_t k = (size_t)j * w + i;
  const float4 px = read_imagef(in, sampleri, (int2)(i, j));
  const float nm = sqrt(nom[k]), dn = sqrt(den[k]);
  const float sum = nm + dn;
  const float g = c2g_dec(enc, sum > 0.0f ? nm / sum : 0.5f);
  write_imagef(out, (int2)(io, jo), c2g_out(px, g, yrow, strength));
}

/* tests: envelope e into plane `plane` of env */
kernel void
c2g_stread_store(global const float *e, global float *env, const int w, const int h, const int plane)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= w || j >= h) return;
  const size_t k = (size_t)j * w + i;
  env[plane * (size_t)w * h + k] = e[k];
}
