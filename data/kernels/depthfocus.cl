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

/* depthfocus renderer, the OpenCL side of src/iop/depthfocus_core.h (see
   the renderer description there). Host side: src/iop/depthfocus_cl.h.

   Buffers are plain float arrays: RGBA as float4, ellipses (xx, xy, yy) as
   float4 with an unused w. The scatter of _df_scatter_level() becomes a
   gather per output tile: a work-group owns DF_TW x DF_TH output pixels,
   visits every source within reach and adds its spans into per-row
   difference and direct-coverage buffers in local memory (the CPU's diff
   and direct arrays, restricted to the tile), then takes the prefix sums.
   The coverage of a span is cut at the tile edges, so the sum over tiles
   is the CPU's coverage. */

#include "common.h"

#define DF_LEVEL0_DIAMETER 32.0f
#define DF_MAX_LEVELS 8
#define DF_TW 64
#define DF_TH 8

// render parameters, P[] (host: _df_cl_params in depthfocus_cl.h)
#define DFP_FRAME_X0 0
#define DFP_FRAME_Y0 1
#define DFP_FRAME_STEP 2
#define DFP_FRAME_CX 3
#define DFP_FRAME_CY 4
#define DFP_HALF_DIAG 5
#define DFP_CAT_EYE 6
#define DFP_QH 7
#define DFP_NQ 8
#define DFP_Q 16   // nq (cos, sin) pairs

typedef struct df_kernel_t
{
  float a0, a1, b0, b1;   // unit-disc coordinates p = a dx + b dy
  float ry;
  int cat;
  float s0, s1;
} df_kernel_t;

static inline float df_major_diameter(const float4 E)
{
  const float tr = 0.5f * (E.x + E.z);
  const float dd = sqrt(fmax(0.0f, 0.25f * (E.x - E.z) * (E.x - E.z) + E.y * E.y));
  return 2.0f * sqrt(fmax(0.0f, tr + dd));
}

// _df_kernel_setup(); the polygon half-planes come from P
static inline df_kernel_t df_kernel_setup(const float4 E, constant const float *P, const float2 rho)
{
  df_kernel_t k;
  const float e0 = E.x + 0.0025f, e1 = E.y, e2 = E.z + 0.0025f;
  const float det = e0 * e2 - e1 * e1;
  const float sd = sqrt(fmax(det, 1e-30f));
  const float t = sqrt(e0 + e2 + 2.0f * sd);
  const float m0 = (e0 + sd) / t, m1 = e1 / t, m2 = (e2 + sd) / t;
  const float mdet = m0 * m2 - m1 * m1;
  const float i0 = m2 / mdet, i1 = -m1 / mdet, i2 = m0 / mdet;
  k.a0 = i0;
  k.a1 = i1;
  k.b0 = i1;
  k.b1 = i2;
  k.ry = sqrt(e2);
  k.cat = 0;
  k.s0 = k.s1 = 0.0f;
  const float rl = sqrt(rho.x * rho.x + rho.y * rho.y);
  if(P[DFP_CAT_EYE] > 0.0f && rl > 1e-6f)
  {
    const float ux = i0 * rho.x + i1 * rho.y, uy = i1 * rho.x + i2 * rho.y;
    const float ul = sqrt(ux * ux + uy * uy);
    const float amount = 2.0f * P[DFP_CAT_EYE] * fmin(1.0f, rl);
    k.s0 = -amount * ux / ul;
    k.s1 = -amount * uy / ul;
    k.cat = 1;
  }
  return k;
}

// _df_kernel_span(): x interval of the kernel at row offset dy
static inline int df_kernel_span(const df_kernel_t *k, constant const float *P, const float dy,
                                 float *xl, float *xr)
{
  const float bx = k->b0 * dy, by = k->b1 * dy;
  const float aa = k->a0 * k->a0 + k->a1 * k->a1;
  float lo, hi;
  const int nq = (int)P[DFP_NQ];
  if(nq == 0)
  {
    const float ab = k->a0 * bx + k->a1 * by;
    const float disc = ab * ab - aa * (bx * bx + by * by - 1.0f);
    if(disc <= 0.0f) return 0;
    const float r = sqrt(disc);
    lo = (-ab - r) / aa;
    hi = (-ab + r) / aa;
  }
  else
  {
    lo = -INFINITY;
    hi = INFINITY;
    for(int j = 0; j < nq; j++)
    {
      const float qx = P[DFP_Q + 2 * j], qy = P[DFP_Q + 2 * j + 1];
      const float qa = qx * k->a0 + qy * k->a1;
      const float rhs = P[DFP_QH] - (qx * bx + qy * by);
      if(fabs(qa) < 1e-12f)
      {
        if(rhs < 0.0f) return 0;
      }
      else if(qa > 0.0f) hi = fmin(hi, rhs / qa);
      else lo = fmax(lo, rhs / qa);
    }
    if(hi <= lo) return 0;
  }
  if(k->cat)
  {
    const float cx = bx - k->s0, cy = by - k->s1;
    const float ab = k->a0 * cx + k->a1 * cy;
    const float disc = ab * ab - aa * (cx * cx + cy * cy - 1.0f);
    if(disc <= 0.0f) return 0;
    const float r = sqrt(disc);
    lo = fmax(lo, (-ab - r) / aa);
    hi = fmin(hi, (-ab + r) / aa);
    if(hi <= lo) return 0;
  }
  *xl = lo;
  *xr = hi;
  return 1;
}

// sub-rows per pixel row: about 32 sample heights per kernel
static inline int df_nsub(const float4 E)
{
  const float dmaj = 2.0f * sqrt(fmax(E.x, E.z) + fabs(E.y));
  return dmaj >= 16.0f ? 1 : dmaj < 2.0f ? 8 : (int)ceil(16.0f / dmaj);
}

// one antialiased sub-row: span [x0, x1] relative to the kernel centre and
// its share of the kernel area (before normalisation); 0 if empty
static inline int df_subrow(const df_kernel_t *k, constant const float *P, const float rowdy,
                            const int s, const int nsub, float *x0, float *x1)
{
  float sl = 0.0f, sr = 0.0f;
  int inside = 0;
  for(int q = 0; q < 2; q++)
  {
    const float dy = rowdy + (s + (q + 0.5f) / 2.0f) / nsub;
    float xl, xr;
    if(!df_kernel_span(k, P, dy, &xl, &xr)) continue;
    sl += xl;
    sr += xr;
    inside++;
  }
  if(!inside) return 0;
  const float mid = 0.5f * (sl + sr) / inside;
  const float hw = 0.25f * (sr - sl);
  *x0 = mid - hw;
  *x1 = mid + hw;
  return 1;
}

static inline float2 df_rho(constant const float *P, const float cx, const float cy, const float level_step)
{
  const float fx = P[DFP_FRAME_X0] + cx * level_step * P[DFP_FRAME_STEP];
  const float fy = P[DFP_FRAME_Y0] + cy * level_step * P[DFP_FRAME_STEP];
  return (float2)((fx - P[DFP_FRAME_CX]) / P[DFP_HALF_DIAG], (fy - P[DFP_FRAME_CY]) / P[DFP_HALF_DIAG]);
}

static inline float df_level_u(const float4 E, const float alpha)
{
  const float d = alpha > 0.0f ? df_major_diameter(E) : 0.0f;
  return d > DF_LEVEL0_DIAMETER ? fmin(log2(d / DF_LEVEL0_DIAMETER), DF_MAX_LEVELS - 1.001f) : 0.0f;
}

kernel void
depthfocus_fill(global float4 *buf, const int n, const float4 value)
{
  const int i = get_global_id(0);
  if(i < n) buf[i] = value;
}

// highest pyramid level any pixel of the layer reaches
kernel void
depthfocus_maxlevel(global const float4 *src, global const float4 *ell, const int n, global int *maxlev)
{
  const int i = get_global_id(0);
  if(i >= n) return;
  const float a = src[i].w;
  if(!(a > 0.0f)) return;
  const float u = df_level_u(ell[i], a);
  const int l = (int)u;
  const int top = l + (u > (float)l ? 1 : 0);
  if(top > *maxlev) atomic_max(maxlev, top);
}

/* box-downsample the share of level `lev` (step = 2^lev); stats[0] |= any
   content, stats[1] = max major radius (float bits) of the content */
kernel void
depthfocus_downsample(global const float4 *src, global const float4 *ell, const int w, const int h,
                      const int lev, global float4 *lsrc, global float4 *lell, const int lw, const int lh,
                      global int *stats)
{
  const int lx = get_global_id(0), ly = get_global_id(1);
  if(lx >= lw || ly >= lh) return;
  const int step = 1 << lev;
  float4 acc = (float4)0.0f, eacc = (float4)0.0f;
  float ew = 0.0f;
  for(int y = ly * step; y < (ly + 1) * step && y < h; y++)
    for(int x = lx * step; x < (lx + 1) * step && x < w; x++)
    {
      const int i = y * w + x;
      const float4 v = src[i];
      if(!(v.w > 0.0f)) continue;
      const float4 E = ell[i];
      const float u = df_level_u(E, v.w);
      const int l = (int)u;
      const float f = u - l;
      const float share = l == lev ? 1.0f - f : l + 1 == lev ? f : 0.0f;
      if(share <= 0.0f) continue;
      acc += share * v;
      const float ww = share * v.w;
      eacc += ww * E;
      ew += ww;
    }
  const float inv_area = 1.0f / (float)(step * step);
  const float4 E = ew > 0.0f ? eacc / ew * inv_area : (float4)0.0f;
  const int li = ly * lw + lx;
  lsrc[li] = acc * inv_area;
  lell[li] = E;
  if(acc.w > 0.0f)
  {
    if(!stats[0]) atomic_or(stats, 1);
    const float r = 0.5f * df_major_diameter(E);
    const int bits = as_int(r);
    if(bits > stats[1]) atomic_max(stats + 1, bits);
  }
}

/* normalisation of every source's kernel at this level: wgt = 1 / (total
   area * nsub), as in _df_scatter_level(); -1 for a degenerate kernel that
   keeps its value in place */
kernel void
depthfocus_kernel_weight(global const float4 *lsrc, global const float4 *lell, const int lw, const int lh,
                         constant const float *P, const float level_step, global float *wgt)
{
  const int sx = get_global_id(0), sy = get_global_id(1);
  if(sx >= lw || sy >= lh) return;
  const int si = sy * lw + sx;
  if(!(lsrc[si].w > 0.0f))
  {
    wgt[si] = 0.0f;
    return;
  }
  const float4 E = lell[si];
  const float cx = sx + 0.5f, cy = sy + 0.5f;
  const df_kernel_t k = df_kernel_setup(E, P, df_rho(P, cx, cy, level_step));
  const int nsub = df_nsub(E);
  const int r0 = (int)floor(cy - k.ry - 1.0f), r1 = (int)ceil(cy + k.ry + 1.0f);
  float total = 0.0f;
  for(int r = r0; r <= r1; r++)
    for(int s = 0; s < nsub; s++)
    {
      float x0, x1;
      if(df_subrow(&k, P, r - cy, s, nsub, &x0, &x1)) total += (x1 - x0) / nsub;
    }
  wgt[si] = total > 0.0f ? 1.0f / (total * nsub) : -1.0f;
}

static inline void df_local_add(local float *p, const float v)
{
  local volatile unsigned int *ip = (local volatile unsigned int *)p;
  unsigned int old = *ip, assumed;
  do
  {
    assumed = old;
    old = atomic_cmpxchg(ip, assumed, as_uint(as_float(assumed) + v));
  } while(old != assumed);
}

static inline void df_local_add4(local float *p, const float4 v)
{
  df_local_add(p, v.x);
  df_local_add(p + 1, v.y);
  df_local_add(p + 2, v.z);
  df_local_add(p + 3, v.w);
}

/* gather for one DF_TW x DF_TH tile of the level: out = scatter of all
   sources (accumulate: out += ...). One work-group per tile, 1D. diff holds
   DF_TH rows of DF_TW + 1 float4, direct DF_TH rows of DF_TW float4. */
kernel void
depthfocus_scatter(global const float4 *lsrc, global const float4 *lell, global const float *wgt,
                   const int lw, const int lh, const int reach, constant const float *P,
                   const float level_step, global float4 *out, const int accumulate,
                   local float *diff, local float *direct)
{
  const int lid = get_local_id(0), nl = get_local_size(0);
  const int tiles_x = (lw + DF_TW - 1) / DF_TW;
  const int tile = get_group_id(0);
  const int tx0 = (tile % tiles_x) * DF_TW, ty0 = (tile / tiles_x) * DF_TH;
  const int tx1 = min(tx0 + DF_TW, lw), ty1 = min(ty0 + DF_TH, lh);
  const int tw = tx1 - tx0;

  for(int i = lid; i < DF_TH * (DF_TW + 1) * 4; i += nl) diff[i] = 0.0f;
  for(int i = lid; i < DF_TH * DF_TW * 4; i += nl) direct[i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  const int sx0 = max(tx0 - reach, 0), sx1 = min(tx1 + reach, lw);
  const int sy0 = max(ty0 - reach, 0), sy1 = min(ty1 + reach, lh);
  const int sw = sx1 - sx0, count = sw * (sy1 - sy0);
  for(int j = lid; j < count; j += nl)
  {
    const int sx = sx0 + j % sw, sy = sy0 + j / sw;
    const int si = sy * lw + sx;
    const float4 v = lsrc[si];
    if(!(v.w > 0.0f)) continue;
    const float4 E = lell[si];
    const float cx = sx + 0.5f, cy = sy + 0.5f;
    const float wk = wgt[si];
    if(wk < 0.0f)
    {
      // degenerate kernel: the value stays in its pixel
      if(sx >= tx0 && sx < tx1 && sy >= ty0 && sy < ty1)
        df_local_add4(direct + 4 * ((sy - ty0) * DF_TW + sx - tx0), v);
      continue;
    }
    // bounding box of the ellipse (the polygon and the cat's eye lie inside)
    const float ry = sqrt(fmax(0.0f, E.z + 0.0025f)), rx = sqrt(fmax(0.0f, E.x + 0.0025f));
    if(cy + ry + 1.0f < ty0 || cy - ry - 1.0f > ty1 || cx + rx + 1.0f < tx0 || cx - rx - 1.0f > tx1) continue;
    const df_kernel_t k = df_kernel_setup(E, P, df_rho(P, cx, cy, level_step));
    const int nsub = df_nsub(E);
    const float4 val = v * wk;
    const int r0 = max((int)floor(cy - k.ry - 1.0f), ty0), r1 = min((int)ceil(cy + k.ry + 1.0f), ty1 - 1);
    for(int r = r0; r <= r1; r++)
    {
      local float *drow = direct + 4 * (r - ty0) * DF_TW;
      local float *frow = diff + 4 * (r - ty0) * (DF_TW + 1);
      for(int s = 0; s < nsub; s++)
      {
        float x0, x1;
        if(!df_subrow(&k, P, r - cy, s, nsub, &x0, &x1)) continue;
        // tile coordinates, clipped to the image (as the CPU) and the tile.
        // The tile offset goes first: cx + x0 in float would lose the width
        // of sub-pixel spans far from the origin (1e-4 px at x = 2000)
        const float ccx = (float)(sx - tx0) + 0.5f;
        float X0 = fmax(ccx + x0, 0.0f), X1 = fmin(ccx + x1, (float)tw);
        if(X1 <= X0) continue;
        const int c0 = (int)floor(X0), c1 = (int)floor(X1);
        if(c0 == c1)
        {
          df_local_add4(drow + 4 * c0, (X1 - X0) * val);
          continue;
        }
        df_local_add4(drow + 4 * c0, (c0 + 1 - X0) * val);
        if(c1 < tw) df_local_add4(drow + 4 * c1, (X1 - c1) * val);
        if(c1 > c0 + 1)
        {
          df_local_add4(frow + 4 * (c0 + 1), val);
          df_local_add4(frow + 4 * c1, -val);
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // prefix sums along the rows: one work item per row and channel
  for(int rc = lid; rc < DF_TH * 4; rc += nl)
  {
    const int r = rc / 4, c = rc % 4;
    if(ty0 + r >= ty1) continue;
    float acc = 0.0f;
    local float *frow = diff + 4 * r * (DF_TW + 1);
    local float *drow = direct + 4 * r * DF_TW;
    global float *orow = (global float *)(out + (ty0 + r) * lw + tx0);
    for(int x = 0; x < tw; x++)
    {
      acc += frow[4 * x + c];
      const float o = acc + drow[4 * x + c];
      orow[4 * x + c] = accumulate ? orow[4 * x + c] + o : o;
    }
  }
}

// bilinear upsampling of a level (step = 2^lev) added to the buffer
kernel void
depthfocus_upsample_add(global const float4 *lout, const int lw, const int lh, const int step,
                        global float4 *out, const int w, const int h)
{
  const int x = get_global_id(0), y = get_global_id(1);
  if(x >= w || y >= h) return;
  const float fy = (y + 0.5f) / step - 0.5f, fx = (x + 0.5f) / step - 0.5f;
  const int y0 = (int)floor(fy), x0 = (int)floor(fx);
  const float wy = fy - y0, wx = fx - x0;
  const int ya = clamp(y0, 0, lh - 1), yb = clamp(y0 + 1, 0, lh - 1);
  const int xa = clamp(x0, 0, lw - 1), xb = clamp(x0 + 1, 0, lw - 1);
  out[y * w + x] += (1.0f - wy) * ((1.0f - wx) * lout[ya * lw + xa] + wx * lout[ya * lw + xb])
                    + wy * ((1.0f - wx) * lout[yb * lw + xa] + wx * lout[yb * lw + xb]);
}

/* ---- layers, hidden-background fill, compositing (dt_depthfocus_render) */

#define DF_MAX_LAYERS 64

/* per pixel: layer coordinate t, highlight-boosted colour, ellipse clamped
   to max_diameter (in place). counts[0..K] pixels per layer (as the CPU's
   count[]), counts[K+1 .. 2K] pixels whose floor(t) is that layer (for the
   holes test), counts[2K+1] the largest clamped major radius (float bits) */
kernel void
depthfocus_prepare(global const float4 *in, global const float *depth, global float4 *ell, const int n,
                   const int K, const float inv_far, const float span, const float max_diameter,
                   const float highlight_boost, const float highlight_threshold, global float *tl,
                   global float4 *col, global int *counts, local int *hist)
{
  const int i = get_global_id(0), lid = get_local_id(0), nl = get_local_size(0);
  for(int j = lid; j < 2 * K + 2; j += nl) hist[j] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  float rmaj = -1.0f;
  if(i < n)
  {
    const float inv = 1.0f / fmax(depth[i], 1e-6f);
    const float u = K > 1 && span > 0.0f ? (inv - inv_far) / span * (K - 1) : 0.0f;
    const float t = fmin(fmax(u, 0.0f), (float)(K - 1));
    tl[i] = t;
    const float maxd2 = 0.25f * max_diameter * max_diameter;
    float4 E = ell[i];
    if(!(E.x >= 0.0f) || !(E.z >= 0.0f) || !isfinite(E.x) || !isfinite(E.z)) E = (float4)(maxd2, 0.0f, maxd2, 0.0f);
    const float dmaj = df_major_diameter(E);
    if(dmaj > max_diameter)
    {
      const float s = (max_diameter * max_diameter) / (dmaj * dmaj);
      E.xyz *= s;
    }
    E.w = 0.0f;
    ell[i] = E;
    const float4 p = in[i];
    float boost = 1.0f;
    if(highlight_boost > 0.0f)
    {
      const float m = fmax(p.x, fmax(p.y, p.z));
      const float fade = fmin(fmax((fmin(dmaj, max_diameter) - 1.0f) / 3.0f, 0.0f), 1.0f);
      if(m > highlight_threshold)
        boost = 1.0f + fade * highlight_boost * (m - highlight_threshold) / fmax(highlight_threshold, 1e-6f);
    }
    col[i] = (float4)(p.x * boost, p.y * boost, p.z * boost, 1.0f);
    const int lo = (int)t;
    atomic_inc(hist + lo);
    if(t > lo) atomic_inc(hist + lo + 1);
    atomic_inc(hist + K + 1 + lo);
    rmaj = 0.5f * df_major_diameter(E);
  }
  // largest radius of the work-group in hist[2K + 1] (non-negative float bits)
  if(rmaj >= 0.0f) atomic_max(hist + 2 * K + 1, as_int(rmaj));
  barrier(CLK_LOCAL_MEM_FENCE);
  for(int j = lid; j < 2 * K + 1; j += nl)
    if(hist[j]) atomic_add(counts + j, hist[j]);
  if(lid == 0 && hist[2 * K + 1] > counts[2 * K + 1]) atomic_max(counts + 2 * K + 1, hist[2 * K + 1]);
}

/* fill sources of layer k: everything at or beyond it, weight 1; the
   nearer layers are holes (weight 0). f0 = (rgb, weight), f1 = ellipse */
kernel void
depthfocus_fill_sources(global const float *tl, global const float4 *col, global const float4 *ell, const int n,
                        const int k, global float4 *f0, global float4 *f1)
{
  const int i = get_global_id(0);
  if(i >= n) return;
  if((int)tl[i] <= k)
  {
    f0[i] = (float4)(col[i].xyz, 1.0f);
    f1[i] = ell[i];
  }
  else
  {
    f0[i] = (float4)0.0f;
    f1[i] = (float4)0.0f;
  }
}

// pull-push (_df_pull_push): 2x2 sums, weights capped at 1
kernel void
depthfocus_pull(global const float4 *f0, global const float4 *f1, const int w, const int h,
                global float4 *c0, global float4 *c1, const int cw, const int ch)
{
  const int x = get_global_id(0), y = get_global_id(1);
  if(x >= cw || y >= ch) return;
  float4 a0 = (float4)0.0f, a1 = (float4)0.0f;
  for(int j = 0; j < 2; j++)
    for(int i = 0; i < 2; i++)
    {
      const int xx = 2 * x + i, yy = 2 * y + j;
      if(xx >= w || yy >= h) continue;
      a0 += f0[yy * w + xx];
      a1 += f1[yy * w + xx];
    }
  const float s = a0.w > 1.0f ? 1.0f / a0.w : 1.0f;
  c0[y * cw + x] = a0 * s;
  c1[y * cw + x] = a1 * s;
}

// the 1x1 top of the pyramid: plain values, weight 1
kernel void
depthfocus_pull_top(global float4 *f0, global float4 *f1)
{
  if(get_global_id(0) != 0) return;
  const float wt = f0[0].w;
  f0[0] = wt > 0.0f ? (float4)(f0[0].xyz / wt, 1.0f) : (float4)(0.0f, 0.0f, 0.0f, 1.0f);
  f1[0] = wt > 0.0f ? (float4)(f1[0].xyz / wt, 0.0f) : (float4)0.0f;
}

// push: fill the missing weight with the bilinear upsampled coarse level
kernel void
depthfocus_push(global float4 *f0, global float4 *f1, const int w, const int h,
                global const float4 *c0, global const float4 *c1, const int cw, const int ch)
{
  const int x = get_global_id(0), y = get_global_id(1);
  if(x >= w || y >= h) return;
  const int i = y * w + x;
  const float4 p0 = f0[i], p1 = f1[i];
  const float sum = p0.w;
  const float wt = fmin(sum, 1.0f);
  const float fy = (y + 0.5f) * 0.5f - 0.5f, fx = (x + 0.5f) * 0.5f - 0.5f;
  const int y0 = (int)floor(fy), x0 = (int)floor(fx);
  const float wy = fy - y0, wx = fx - x0;
  float4 u0 = (float4)0.0f, u1 = (float4)0.0f;
  for(int j = 0; j < 2; j++)
    for(int ii = 0; ii < 2; ii++)
    {
      const int yy = clamp(y0 + j, 0, ch - 1), xx = clamp(x0 + ii, 0, cw - 1);
      const float kk = (j ? wy : 1.0f - wy) * (ii ? wx : 1.0f - wx);
      u0 += kk * c0[yy * cw + xx];
      u1 += kk * c1[yy * cw + xx];
    }
  const float4 own0 = sum > 0.0f ? p0 / sum : (float4)0.0f, own1 = sum > 0.0f ? p1 / sum : (float4)0.0f;
  f0[i] = (float4)(wt * own0.xyz + (1.0f - wt) * u0.xyz, 1.0f);
  f1[i] = (float4)(wt * own1.xyz + (1.0f - wt) * u1.xyz, 0.0f);
}

/* exact distance transform (_df_distance), phase 1: per column, distance to
   the nearest pixel at or beyond layer k */
kernel void
depthfocus_edt_columns(global const float *tl, const int w, const int h, const int k, global int *g)
{
  const int x = get_global_id(0);
  if(x >= w) return;
  const int inf = w + h;
  int prev = (int)tl[x] <= k ? 0 : inf;
  g[x] = prev;
  for(int y = 1; y < h; y++)
  {
    prev = (int)tl[y * w + x] <= k ? 0 : (prev >= inf ? inf : prev + 1);
    g[y * w + x] = prev;
  }
  for(int y = h - 2; y >= 0; y--)
    if(g[(y + 1) * w + x] < g[y * w + x]) g[y * w + x] = g[(y + 1) * w + x] + 1;
}

static inline int df_floordiv(const int a, const int b)
{
  const int q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

// phase 2: per row, lower envelope of parabolas (s, t: scratch, w per row)
kernel void
depthfocus_edt_rows(global const int *g_all, const int w, const int h, global int *s_all, global int *t_all,
                    global float *d_all)
{
  const int y = get_global_id(0);
  if(y >= h) return;
  global const int *g = g_all + y * w;
  global int *s = s_all + y * w, *t = t_all + y * w;
  global float *d = d_all + y * w;
  const int inf = w + h, m = w;
#define DF_F(x, i) (((x) - (i)) * ((x) - (i)) + g[i] * g[i])
  int q = 0;
  s[0] = 0;
  t[0] = 0;
  for(int u = 1; u < m; u++)
  {
    while(q >= 0 && DF_F(t[q], s[q]) > DF_F(t[q], u)) q--;
    if(q < 0)
    {
      q = 0;
      s[0] = u;
    }
    else
    {
      const int wv = 1 + df_floordiv(u * u - s[q] * s[q] + g[u] * g[u] - g[s[q]] * g[s[q]], 2 * (u - s[q]));
      if(wv < m)
      {
        q++;
        s[q] = u;
        t[q] = wv;
      }
    }
  }
  for(int u = m - 1; u >= 0; u--)
  {
    const int D = DF_F(u, s[q]);
    d[u] = D >= inf * inf ? 1e30f : sqrt((float)D);
    if(u == t[q]) q--;
  }
#undef DF_F
}

/* the sources of layer k (premultiplied) and their ellipses; holes: whether
   fill and dist are valid (there are nearer layers) */
kernel void
depthfocus_layer(global const float *tl, global const float4 *col, global const float4 *ell,
                 global const float4 *f0, global const float4 *f1, global const float *dist, const int n,
                 const int k, const float rmax, global float4 *src, global float4 *sell)
{
  const int i = get_global_id(0);
  if(i >= n) return;
  const float t = tl[i];
  const int lo = (int)t;
  const float fr = t - lo;
  float a;
  float4 c, e;
  if(lo == k) { a = 1.0f; c = col[i]; e = ell[i]; }
  else if(lo == k - 1 && fr > 0.0f) { a = fr; c = col[i]; e = ell[i]; }
  else if(lo > k)
  {
    e = f1[i];
    a = dist[i] <= rmax + 0.5f * df_major_diameter(e) + 2.0f ? 1.0f : 0.0f;
    c = f0[i];
  }
  else { a = 0.0f; c = col[i]; e = ell[i]; }
  src[i] = (float4)(a * c.xyz, a);
  sell[i] = (float4)(e.xyz, 0.0f);
}

// over: acc = blur + (1 - alpha_blur) acc
kernel void
depthfocus_over(global const float4 *blur, global float4 *acc, const int n)
{
  const int i = get_global_id(0);
  if(i >= n) return;
  const float4 b = blur[i];
  acc[i] = b + (1.0f - fmin(b.w, 1.0f)) * acc[i];
}

/* normalise by the composite alpha and crop: out (ow x oh) is acc from
   (ox, oy); the alpha comes from the input */
kernel void
depthfocus_finish(global const float4 *acc, global const float4 *in, const int w, global float4 *out,
                  const int ow, const int oh, const int ox, const int oy)
{
  const int x = get_global_id(0), y = get_global_id(1);
  if(x >= ow || y >= oh) return;
  const int i = (y + oy) * w + x + ox;
  const float4 a = acc[i];
  const float s = a.w > 1e-6f ? 1.0f / a.w : 0.0f;
  out[y * ow + x] = (float4)(a.xyz * s, in[i].w);
}
