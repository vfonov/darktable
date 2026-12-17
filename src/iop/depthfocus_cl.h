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

/* Host side of the OpenCL renderer (kernels: data/kernels/depthfocus.cl).
   It runs the kernels through a small backend, so that the module drives it
   with darktable's OpenCL layer and tools/depthfocus/test_cl.c with plain
   OpenCL, and both run this same code. Device buffers are opaque pointers
   (cl_mem); a kernel argument is a (size, pointer) pair as for
   clSetKernelArg, a NULL pointer giving local memory of that size.

   Needs depthfocus_core.h (dt_depthfocus_render_t). */

#pragma once

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct dt_depthfocus_cl_arg_t
{
  size_t size;
  const void *ptr;
} dt_depthfocus_cl_arg_t;

typedef enum dt_depthfocus_cl_kernel_t
{
  DT_DEPTHFOCUS_CL_FILL = 0,
  DT_DEPTHFOCUS_CL_MAXLEVEL,
  DT_DEPTHFOCUS_CL_DOWNSAMPLE,
  DT_DEPTHFOCUS_CL_WEIGHT,
  DT_DEPTHFOCUS_CL_SCATTER,
  DT_DEPTHFOCUS_CL_UPSAMPLE_ADD,
  DT_DEPTHFOCUS_CL_PREPARE,
  DT_DEPTHFOCUS_CL_FILL_SOURCES,
  DT_DEPTHFOCUS_CL_PULL,
  DT_DEPTHFOCUS_CL_PULL_TOP,
  DT_DEPTHFOCUS_CL_PUSH,
  DT_DEPTHFOCUS_CL_EDT_COLUMNS,
  DT_DEPTHFOCUS_CL_EDT_ROWS,
  DT_DEPTHFOCUS_CL_LAYER,
  DT_DEPTHFOCUS_CL_OVER,
  DT_DEPTHFOCUS_CL_FINISH,
  DT_DEPTHFOCUS_CL_COUNT
} dt_depthfocus_cl_kernel_t;

static const char *const dt_depthfocus_cl_kernel_names[DT_DEPTHFOCUS_CL_COUNT]
    = { "depthfocus_fill", "depthfocus_maxlevel", "depthfocus_downsample", "depthfocus_kernel_weight",
        "depthfocus_scatter", "depthfocus_upsample_add", "depthfocus_prepare", "depthfocus_fill_sources",
        "depthfocus_pull", "depthfocus_pull_top", "depthfocus_push", "depthfocus_edt_columns",
        "depthfocus_edt_rows", "depthfocus_layer", "depthfocus_over", "depthfocus_finish" };

typedef struct dt_depthfocus_cl_backend_t
{
  void *ctx;
  void *(*alloc)(void *ctx, size_t bytes);
  void (*release)(void *ctx, void *mem);
  int (*write)(void *ctx, void *mem, const void *host, size_t bytes);
  int (*read)(void *ctx, void *mem, void *host, size_t bytes);
  /* 2D launch of gx x gy work items; local NULL: the implementation's
     choice and the backend may round gx, gy up (kernels check bounds);
     with local, gx and gy are multiples of it */
  int (*run)(void *ctx, int kernel, size_t gx, size_t gy, const size_t *local, int nargs,
             const dt_depthfocus_cl_arg_t *args);
} dt_depthfocus_cl_backend_t;

#define DF_CL_ARG(x) { sizeof(x), &(x) }
#define DF_CL_LOCAL(bytes) { (bytes), NULL }
#define DF_CL_RUN(B, K, GX, GY, LOCAL, ...)                                                                     \
  do                                                                                                            \
  {                                                                                                             \
    const dt_depthfocus_cl_arg_t _args[] = { __VA_ARGS__ };                                                     \
    err = (B)->run((B)->ctx, (K), (GX), (GY), (LOCAL), (int)(sizeof(_args) / sizeof(_args[0])), _args);        \
    if(err) goto done;                                                                                          \
  } while(0)

// must match data/kernels/depthfocus.cl
#define DF_CL_TW 64
#define DF_CL_TH 8
#define DF_CL_GROUP 256
#define DF_CL_NPARAMS 48

/* render parameters for the kernels (P[] in depthfocus.cl) */
static inline void dt_depthfocus_cl_params(const dt_depthfocus_render_t *R, float P[DF_CL_NPARAMS])
{
  memset(P, 0, sizeof(float) * DF_CL_NPARAMS);
  P[0] = R->frame_x0;
  P[1] = R->frame_y0;
  P[2] = R->frame_step;
  P[3] = R->frame_cx;
  P[4] = R->frame_cy;
  P[5] = R->frame_half_diag;
  P[6] = R->cat_eye;
  if(R->blades >= 3)
  {
    const int nq = R->blades > 16 ? 16 : R->blades;
    P[8] = (float)nq;
    P[7] = (float)cos(M_PI / nq);
    for(int j = 0; j < nq; j++)
    {
      const double ang = R->blade_rotation + (j + 0.5) * 2.0 * M_PI / nq;
      P[16 + 2 * j] = (float)cos(ang);
      P[16 + 2 * j + 1] = (float)sin(ang);
    }
  }
}

/* scratch buffers of the layer blur for w x h, NULL members if allocation
   failed */
typedef struct dt_depthfocus_cl_blur_t
{
  void *lsrc, *lell, *lout;   // float4 x n
  void *wgt;                  // float x n
  void *stats;                // int x 2
} dt_depthfocus_cl_blur_t;

static inline void dt_depthfocus_cl_blur_free(const dt_depthfocus_cl_backend_t *B, dt_depthfocus_cl_blur_t *s)
{
  void **m[] = { &s->lsrc, &s->lell, &s->lout, &s->wgt, &s->stats };
  for(size_t k = 0; k < sizeof(m) / sizeof(m[0]); k++)
  {
    if(*m[k]) B->release(B->ctx, *m[k]);
    *m[k] = NULL;
  }
}

static inline int dt_depthfocus_cl_blur_alloc(const dt_depthfocus_cl_backend_t *B, const int w, const int h,
                                              dt_depthfocus_cl_blur_t *s)
{
  const size_t n = (size_t)w * h;
  memset(s, 0, sizeof(*s));
  s->lsrc = B->alloc(B->ctx, 4 * sizeof(float) * n);
  s->lell = B->alloc(B->ctx, 4 * sizeof(float) * n);
  s->lout = B->alloc(B->ctx, 4 * sizeof(float) * n);
  s->wgt = B->alloc(B->ctx, sizeof(float) * n);
  s->stats = B->alloc(B->ctx, 2 * sizeof(int));
  if(!s->lsrc || !s->lell || !s->lout || !s->wgt || !s->stats)
  {
    dt_depthfocus_cl_blur_free(B, s);
    return -1;
  }
  return 0;
}

/* _df_blur_layer() on the device: out += blur of the premultiplied RGBA
   `src` with the ellipses `ell` (float4 per pixel, px^2), w x h. P holds
   dt_depthfocus_cl_params(). Returns 0 or the backend's error. */
static inline int dt_depthfocus_cl_blur_layer(const dt_depthfocus_cl_backend_t *B, dt_depthfocus_cl_blur_t *s,
                                              void *src, void *ell, const int w, const int h, void *P,
                                              void *out)
{
  int err = 0;
  const int n = w * h;
  int stats[2] = { 0, 0 };
  err = B->write(B->ctx, s->stats, stats, sizeof(stats));
  if(err) goto done;
  DF_CL_RUN(B, DT_DEPTHFOCUS_CL_MAXLEVEL, n, 1, NULL, DF_CL_ARG(src), DF_CL_ARG(ell), DF_CL_ARG(n),
            DF_CL_ARG(s->stats));
  err = B->read(B->ctx, s->stats, stats, sizeof(stats));
  if(err) goto done;
  const int maxlev = stats[0];

  for(int lev = 0; lev <= maxlev; lev++)
  {
    const int step = 1 << lev;
    const int lw = (w + step - 1) / step, lh = (h + step - 1) / step;
    const float level_step = (float)step;
    stats[0] = stats[1] = 0;
    err = B->write(B->ctx, s->stats, stats, sizeof(stats));
    if(err) goto done;
    DF_CL_RUN(B, DT_DEPTHFOCUS_CL_DOWNSAMPLE, lw, lh, NULL, DF_CL_ARG(src), DF_CL_ARG(ell), DF_CL_ARG(w),
              DF_CL_ARG(h), DF_CL_ARG(lev), DF_CL_ARG(s->lsrc), DF_CL_ARG(s->lell), DF_CL_ARG(lw),
              DF_CL_ARG(lh), DF_CL_ARG(s->stats));
    err = B->read(B->ctx, s->stats, stats, sizeof(stats));
    if(err) goto done;
    if(!stats[0]) continue;
    float rmax;
    memcpy(&rmax, &stats[1], sizeof(rmax));
    const int reach = (int)ceilf(rmax) + 2;

    DF_CL_RUN(B, DT_DEPTHFOCUS_CL_WEIGHT, lw, lh, NULL, DF_CL_ARG(s->lsrc), DF_CL_ARG(s->lell), DF_CL_ARG(lw),
              DF_CL_ARG(lh), DF_CL_ARG(P), DF_CL_ARG(level_step), DF_CL_ARG(s->wgt));

    const int tiles = ((lw + DF_CL_TW - 1) / DF_CL_TW) * ((lh + DF_CL_TH - 1) / DF_CL_TH);
    const size_t local[2] = { DF_CL_GROUP, 1 };
    const int accumulate = lev == 0;
    void *target = lev == 0 ? out : s->lout;
    DF_CL_RUN(B, DT_DEPTHFOCUS_CL_SCATTER, (size_t)tiles * DF_CL_GROUP, 1, local, DF_CL_ARG(s->lsrc),
              DF_CL_ARG(s->lell), DF_CL_ARG(s->wgt), DF_CL_ARG(lw), DF_CL_ARG(lh), DF_CL_ARG(reach),
              DF_CL_ARG(P), DF_CL_ARG(level_step), DF_CL_ARG(target), DF_CL_ARG(accumulate),
              DF_CL_LOCAL(sizeof(float) * 4 * DF_CL_TH * (DF_CL_TW + 1)),
              DF_CL_LOCAL(sizeof(float) * 4 * DF_CL_TH * DF_CL_TW));
    if(lev > 0)
      DF_CL_RUN(B, DT_DEPTHFOCUS_CL_UPSAMPLE_ADD, w, h, NULL, DF_CL_ARG(s->lout), DF_CL_ARG(lw), DF_CL_ARG(lh),
                DF_CL_ARG(step), DF_CL_ARG(out), DF_CL_ARG(w), DF_CL_ARG(h));
  }
done:
  return err;
}

#define DF_CL_MAX_PYRAMID 32

/* dt_depthfocus_render() on the device. in: RGBA (float4), depth: z-depth
   (float), ell: ellipses (float4, px^2; clamped in place), all R->width x
   R->height. out receives ow x oh pixels of the result from (ox, oy).
   Returns 0, the backend's error, or -1 if a buffer could not be
   allocated. */
static inline int dt_depthfocus_cl_render(const dt_depthfocus_cl_backend_t *B, void *in, void *depth, void *ell,
                                          const dt_depthfocus_render_t *R, void *out, const int ow, const int oh,
                                          const int ox, const int oy)
{
  const int w = R->width, h = R->height, n = w * h;
  const int K = R->layers < 1 ? 1 : R->layers > 64 ? 64 : R->layers;
  const size_t f4 = 4 * sizeof(float) * (size_t)n;
  int err = -1;
  int *counts = calloc(2 * K + 2, sizeof(int));
  void *P = NULL, *tl = NULL, *col = NULL, *acc = NULL, *src = NULL, *sell = NULL, *blur = NULL, *dist = NULL;
  void *g = NULL, *es = NULL, *et = NULL, *dcounts = NULL;
  void *p0[DF_CL_MAX_PYRAMID] = { NULL }, *p1[DF_CL_MAX_PYRAMID] = { NULL };
  int pw[DF_CL_MAX_PYRAMID], ph[DF_CL_MAX_PYRAMID], np = 0;
  dt_depthfocus_cl_blur_t bs = { NULL };
  if(!counts) return -1;

  P = B->alloc(B->ctx, sizeof(float) * DF_CL_NPARAMS);
  tl = B->alloc(B->ctx, sizeof(float) * (size_t)n);
  col = B->alloc(B->ctx, f4);
  acc = B->alloc(B->ctx, f4);
  src = B->alloc(B->ctx, f4);
  sell = B->alloc(B->ctx, f4);
  blur = B->alloc(B->ctx, f4);
  dist = B->alloc(B->ctx, sizeof(float) * (size_t)n);
  g = B->alloc(B->ctx, sizeof(int) * (size_t)n);
  es = B->alloc(B->ctx, sizeof(int) * (size_t)n);
  et = B->alloc(B->ctx, sizeof(int) * (size_t)n);
  dcounts = B->alloc(B->ctx, sizeof(int) * (2 * K + 2));
  // pull-push pyramid: level 0 is the fill buffer itself
  for(int lw = w, lh = h; np < DF_CL_MAX_PYRAMID; np++)
  {
    pw[np] = lw;
    ph[np] = lh;
    p0[np] = B->alloc(B->ctx, 4 * sizeof(float) * (size_t)lw * lh);
    p1[np] = B->alloc(B->ctx, 4 * sizeof(float) * (size_t)lw * lh);
    if(!p0[np] || !p1[np])
    {
      np++;
      goto done;
    }
    if(lw <= 1 && lh <= 1)
    {
      np++;
      break;
    }
    lw = (lw + 1) / 2;
    lh = (lh + 1) / 2;
  }
  if(!P || !tl || !col || !acc || !src || !sell || !blur || !dist || !g || !es || !et || !dcounts
     || dt_depthfocus_cl_blur_alloc(B, w, h, &bs))
    goto done;

  float params[DF_CL_NPARAMS];
  dt_depthfocus_cl_params(R, params);
  err = B->write(B->ctx, P, params, sizeof(params));
  if(err) goto done;
  err = B->write(B->ctx, dcounts, counts, sizeof(int) * (2 * K + 2));
  if(err) goto done;

  const float span = R->inv_near - R->inv_far;
  const size_t group[2] = { DF_CL_GROUP, 1 };
  const size_t gn = ((size_t)n + DF_CL_GROUP - 1) / DF_CL_GROUP * DF_CL_GROUP;
  DF_CL_RUN(B, DT_DEPTHFOCUS_CL_PREPARE, gn, 1, group, DF_CL_ARG(in), DF_CL_ARG(depth), DF_CL_ARG(ell),
            DF_CL_ARG(n), DF_CL_ARG(K), DF_CL_ARG(R->inv_far), DF_CL_ARG(span), DF_CL_ARG(R->max_diameter),
            DF_CL_ARG(R->highlight_boost), DF_CL_ARG(R->highlight_threshold), DF_CL_ARG(tl), DF_CL_ARG(col),
            DF_CL_ARG(dcounts), DF_CL_LOCAL(sizeof(int) * (2 * K + 2)));
  err = B->read(B->ctx, dcounts, counts, sizeof(int) * (2 * K + 2));
  if(err) goto done;
  float rmax;
  memcpy(&rmax, &counts[2 * K + 1], sizeof(rmax));

  const float zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  DF_CL_RUN(B, DT_DEPTHFOCUS_CL_FILL, n, 1, NULL, DF_CL_ARG(acc), DF_CL_ARG(n), DF_CL_ARG(zero4));
  for(int k = 0; k < K; k++)
  {
    if(counts[k] == 0) continue;
    int holes = 0;
    for(int j = k + 1; j < K; j++) holes |= counts[K + 1 + j] > 0;
    if(holes)
    {
      DF_CL_RUN(B, DT_DEPTHFOCUS_CL_FILL_SOURCES, n, 1, NULL, DF_CL_ARG(tl), DF_CL_ARG(col), DF_CL_ARG(ell),
                DF_CL_ARG(n), DF_CL_ARG(k), DF_CL_ARG(p0[0]), DF_CL_ARG(p1[0]));
      for(int l = 0; l + 1 < np; l++)
        DF_CL_RUN(B, DT_DEPTHFOCUS_CL_PULL, pw[l + 1], ph[l + 1], NULL, DF_CL_ARG(p0[l]), DF_CL_ARG(p1[l]),
                  DF_CL_ARG(pw[l]), DF_CL_ARG(ph[l]), DF_CL_ARG(p0[l + 1]), DF_CL_ARG(p1[l + 1]),
                  DF_CL_ARG(pw[l + 1]), DF_CL_ARG(ph[l + 1]));
      DF_CL_RUN(B, DT_DEPTHFOCUS_CL_PULL_TOP, 1, 1, NULL, DF_CL_ARG(p0[np - 1]), DF_CL_ARG(p1[np - 1]));
      for(int l = np - 2; l >= 0; l--)
        DF_CL_RUN(B, DT_DEPTHFOCUS_CL_PUSH, pw[l], ph[l], NULL, DF_CL_ARG(p0[l]), DF_CL_ARG(p1[l]),
                  DF_CL_ARG(pw[l]), DF_CL_ARG(ph[l]), DF_CL_ARG(p0[l + 1]), DF_CL_ARG(p1[l + 1]),
                  DF_CL_ARG(pw[l + 1]), DF_CL_ARG(ph[l + 1]));
      DF_CL_RUN(B, DT_DEPTHFOCUS_CL_EDT_COLUMNS, w, 1, NULL, DF_CL_ARG(tl), DF_CL_ARG(w), DF_CL_ARG(h),
                DF_CL_ARG(k), DF_CL_ARG(g));
      DF_CL_RUN(B, DT_DEPTHFOCUS_CL_EDT_ROWS, h, 1, NULL, DF_CL_ARG(g), DF_CL_ARG(w), DF_CL_ARG(h),
                DF_CL_ARG(es), DF_CL_ARG(et), DF_CL_ARG(dist));
    }
    DF_CL_RUN(B, DT_DEPTHFOCUS_CL_LAYER, n, 1, NULL, DF_CL_ARG(tl), DF_CL_ARG(col), DF_CL_ARG(ell),
              DF_CL_ARG(p0[0]), DF_CL_ARG(p1[0]), DF_CL_ARG(dist), DF_CL_ARG(n), DF_CL_ARG(k), DF_CL_ARG(rmax),
              DF_CL_ARG(src), DF_CL_ARG(sell));
    DF_CL_RUN(B, DT_DEPTHFOCUS_CL_FILL, n, 1, NULL, DF_CL_ARG(blur), DF_CL_ARG(n), DF_CL_ARG(zero4));
    err = dt_depthfocus_cl_blur_layer(B, &bs, src, sell, w, h, P, blur);
    if(err) goto done;
    DF_CL_RUN(B, DT_DEPTHFOCUS_CL_OVER, n, 1, NULL, DF_CL_ARG(blur), DF_CL_ARG(acc), DF_CL_ARG(n));
  }
  DF_CL_RUN(B, DT_DEPTHFOCUS_CL_FINISH, ow, oh, NULL, DF_CL_ARG(acc), DF_CL_ARG(in), DF_CL_ARG(w),
            DF_CL_ARG(out), DF_CL_ARG(ow), DF_CL_ARG(oh), DF_CL_ARG(ox), DF_CL_ARG(oy));
  err = 0;

done:
  {
    void *bufs[] = { P, tl, col, acc, src, sell, blur, dist, g, es, et, dcounts };
    for(size_t j = 0; j < sizeof(bufs) / sizeof(bufs[0]); j++)
      if(bufs[j]) B->release(B->ctx, bufs[j]);
    for(int l = 0; l < np; l++)
    {
      if(p0[l]) B->release(B->ctx, p0[l]);
      if(p1[l]) B->release(B->ctx, p1[l]);
    }
    dt_depthfocus_cl_blur_free(B, &bs);
    free(counts);
  }
  return err;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs: on; indent-mode c; remove-trailing-spaces: modified;
// clang-format on
