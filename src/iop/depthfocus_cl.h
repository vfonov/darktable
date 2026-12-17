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
  DT_DEPTHFOCUS_CL_COUNT
} dt_depthfocus_cl_kernel_t;

static const char *const dt_depthfocus_cl_kernel_names[DT_DEPTHFOCUS_CL_COUNT]
    = { "depthfocus_fill", "depthfocus_maxlevel", "depthfocus_downsample", "depthfocus_kernel_weight",
        "depthfocus_scatter", "depthfocus_upsample_add" };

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

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs: on; indent-mode c; remove-trailing-spaces: modified;
// clang-format on
