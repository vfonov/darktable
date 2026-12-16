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

/* Host side of the OpenCL gradient (Farup) and STRESS-AD methods: the
 * sequences of kernels of data/kernels/c2g.cl that reproduce c2g_gradient()
 * and c2g_stread() (implicit solvers) of c2g_core.h step by step. It talks to OpenCL only through the backend
 * below, so the darktable module (src/iop/c2g.c, dt_opencl_*) and the test
 * tool (tools/c2g/cltest/c2g_clrun.c, plain OpenCL) run the same code.
 *
 * Buffers are opaque device handles (cl_mem). Kernel arguments are (size,
 * pointer) pairs as for clSetKernelArg; a NULL pointer is local memory. Every
 * call returns 0 on success, otherwise the OpenCL error (or -1 when a device
 * buffer cannot be allocated); all buffers are then released. */

#pragma once

#include "c2g_core.h"

enum
{
  C2G_K_METRIC,
  C2G_K_BLUR,
  C2G_K_FIELDS,
  C2G_K_DV,
  C2G_K_ADJ,
  C2G_K_OP,
  C2G_K_DIAG0,
  C2G_K_WEIGHTS,
  C2G_K_RAP,
  C2G_K_SMOOTH0,
  C2G_K_SMOOTH_ST,
  C2G_K_RESID0,
  C2G_K_RESID_ST,
  C2G_K_RESTRICT,
  C2G_K_PROLONG,
  C2G_K_FILL,
  C2G_K_COPY,
  C2G_K_SUB,
  C2G_K_AXPY2,
  C2G_K_XPBY,
  C2G_K_STEP,
  C2G_K_CLIP,
  C2G_K_DOT,
  C2G_K_OUT,
  C2G_K_SA_ENCODE,
  C2G_K_SA_TENSOR,
  C2G_K_SA_INIT,
  C2G_K_SA_RHS,
  C2G_K_SA_PROJECT,
  C2G_K_SA_ACCUM,
  C2G_K_SA_OUT,
  C2G_K_SA_STORE,
  C2G_K_COUNT
};

static const char *const c2g_cl_kernel_names[C2G_K_COUNT]
    = { "c2g_grad_metric", "c2g_grad_blur",   "c2g_grad_fields",  "c2g_grad_dv",    "c2g_grad_adj",
        "c2g_grad_op",     "c2g_mg_diag0",    "c2g_mg_weights",   "c2g_mg_rap", "c2g_mg_smooth0",
        "c2g_mg_smooth_st", "c2g_mg_resid0",  "c2g_mg_resid_st",  "c2g_mg_restrict", "c2g_mg_prolong",
        "c2g_vfill",       "c2g_vcopy",       "c2g_vsub",         "c2g_vaxpy2",     "c2g_vxpby",
        "c2g_vstep",       "c2g_vclip",       "c2g_vdot",         "c2g_grad_out",   "c2g_stread_encode",
        "c2g_stread_tensor", "c2g_stread_init", "c2g_stread_rhs", "c2g_stread_project", "c2g_stread_accum",
        "c2g_stread_out",  "c2g_stread_store" };

/* local size and maximum number of work groups of the dot product: fixed so
 * the summation order does not depend on the device */
#define C2G_CL_DOT_LOCAL 256
#define C2G_CL_DOT_GROUPS 1024

typedef struct c2g_cl_arg_t
{
  size_t size;
  const void *ptr;
} c2g_cl_arg_t;

typedef struct c2g_cl_backend_t
{
  void *ctx;
  void *(*alloc)(void *ctx, size_t bytes);
  void (*release)(void *ctx, void *mem);
  int (*write)(void *ctx, void *mem, const void *host, size_t bytes);
  int (*read)(void *ctx, void *mem, void *host, size_t bytes);
  /* 2D launch of gx x gy work items (the backend rounds up as it needs; the
   * kernels check bounds); local == NULL: implementation's choice */
  int (*run)(void *ctx, int kernel, size_t gx, size_t gy, const size_t *local, int nargs,
             const c2g_cl_arg_t *args);
} c2g_cl_backend_t;

#define C2G_ARG(x) { sizeof(x), &(x) }
#define C2G_LOCAL(bytes) { (bytes), NULL }
#define C2G_RUN(B, K, GX, GY, ...)                                                                              \
  do                                                                                                            \
  {                                                                                                             \
    const c2g_cl_arg_t _args[] = { __VA_ARGS__ };                                                               \
    err = (B)->run((B)->ctx, (K), (GX), (GY), NULL, (int)(sizeof(_args) / sizeof(_args[0])), _args);           \
    if(err) goto fail;                                                                                          \
  } while(0)

C2G_INLINE void c2g_cl_free(const c2g_cl_backend_t *B, void **mem)
{
  if(*mem) B->release(B->ctx, *mem);
  *mem = NULL;
}

C2G_INLINE int c2g_cl_alloc(const c2g_cl_backend_t *B, void **mem, const size_t nfloats)
{
  *mem = B->alloc(B->ctx, sizeof(float) * (nfloats ? nfloats : 1));
  return *mem ? 0 : -1;
}

/* ---- device fields ------------------------------------------------------ */

typedef struct c2g_cl_fields_t
{
  int w, h;
  void *c0, *d11, *d12, *d22, *b; /* b = G^T D V */
  void *vx, *vy;                  /* only kept with keep_v (tests) */
} c2g_cl_fields_t;

C2G_INLINE void c2g_cl_fields_free(const c2g_cl_backend_t *B, c2g_cl_fields_t *F)
{
  c2g_cl_free(B, &F->c0);
  c2g_cl_free(B, &F->d11);
  c2g_cl_free(B, &F->d12);
  c2g_cl_free(B, &F->d22);
  c2g_cl_free(B, &F->b);
  c2g_cl_free(B, &F->vx);
  c2g_cl_free(B, &F->vy);
}

/* upload host fields (tests: the OpenCL stages after the fields run on the
 * CPU's fields) */
C2G_INLINE int c2g_cl_fields_upload(const c2g_cl_backend_t *B, const int w, const int h, const float *c0,
                                    const float *d11, const float *d12, const float *d22, const float *b,
                                    c2g_cl_fields_t *F)
{
  const size_t n = (size_t)w * h;
  int err = 0;
  memset(F, 0, sizeof(*F));
  F->w = w;
  F->h = h;
  void **dst[5] = { &F->c0, &F->d11, &F->d12, &F->d22, &F->b };
  const float *src[5] = { c0, d11, d12, d22, b };
  for(int t = 0; t < 5; t++)
    if((err = c2g_cl_alloc(B, dst[t], n)) || (err = B->write(B->ctx, *dst[t], src[t], sizeof(float) * n)))
    {
      c2g_cl_fields_free(B, F);
      return err;
    }
  return 0;
}

/* c2g_gradient_fields + b = G^T D V, from the RGBA input image (w x h) */
C2G_INLINE int c2g_cl_fields(const c2g_cl_backend_t *B, void *dev_in, const int w, const int h, const float scale,
                             const c2g_gradient_params_t *p, c2g_cl_fields_t *F, const int keep_v)
{
  const size_t n = (size_t)w * h;
  void *m = NULL, *tmp = NULL, *kw = NULL;
  float *weights = NULL;
  int err = 0;
  memset(F, 0, sizeof(*F));
  F->w = w;
  F->h = h;
  if((err = c2g_cl_alloc(B, &m, 4 * n)) || (err = c2g_cl_alloc(B, &F->c0, n))) goto fail;

  {
    const float r0[4] = { p->cs.rgb_to_xyz[0][0], p->cs.rgb_to_xyz[0][1], p->cs.rgb_to_xyz[0][2], 0.0f };
    const float r1[4] = { p->cs.rgb_to_xyz[1][0], p->cs.rgb_to_xyz[1][1], p->cs.rgb_to_xyz[1][2], 0.0f };
    const float r2[4] = { p->cs.rgb_to_xyz[2][0], p->cs.rgb_to_xyz[2][1], p->cs.rgb_to_xyz[2][2], 0.0f };
    const float iw[4] = { p->cs.inv_white[0], p->cs.inv_white[1], p->cs.inv_white[2], 0.0f };
    const int din99 = p->metric == C2G_METRIC_DIN99;
    C2G_RUN(B, C2G_K_METRIC, w, h, C2G_ARG(dev_in), C2G_ARG(m), C2G_ARG(F->c0), C2G_ARG(w), C2G_ARG(h),
            C2G_ARG(r0), C2G_ARG(r1), C2G_ARG(r2), C2G_ARG(iw), C2G_ARG(din99));
  }

  /* c2g__gauss_blur of the 4 planes: horizontal into tmp, vertical back */
  const float sigma_px = p->sigma * scale;
  if(sigma_px > 0.1f)
  {
    int r = 0;
    weights = c2g__gauss_weights(sigma_px, &r);
    if(!weights)
    {
      err = -1;
      goto fail;
    }
    if((err = c2g_cl_alloc(B, &kw, 2 * r + 1)) || (err = c2g_cl_alloc(B, &tmp, n))
       || (err = B->write(B->ctx, kw, weights, sizeof(float) * (2 * r + 1))))
      goto fail;
    const int horiz = 0, vert = 1, zero = 0;
    for(int c = 0; c < 4; c++)
    {
      C2G_RUN(B, C2G_K_BLUR, w, h, C2G_ARG(m), C2G_ARG(tmp), C2G_ARG(w), C2G_ARG(h), C2G_ARG(kw), C2G_ARG(r),
              C2G_ARG(horiz), C2G_ARG(c), C2G_ARG(zero));
      C2G_RUN(B, C2G_K_BLUR, w, h, C2G_ARG(tmp), C2G_ARG(m), C2G_ARG(w), C2G_ARG(h), C2G_ARG(kw), C2G_ARG(r),
              C2G_ARG(vert), C2G_ARG(zero), C2G_ARG(c));
    }
    c2g_cl_free(B, &tmp);
    c2g_cl_free(B, &kw);
  }

  if((err = c2g_cl_alloc(B, &F->vx, n)) || (err = c2g_cl_alloc(B, &F->vy, n))
     || (err = c2g_cl_alloc(B, &F->d11, n)) || (err = c2g_cl_alloc(B, &F->d12, n))
     || (err = c2g_cl_alloc(B, &F->d22, n)))
    goto fail;
  {
    const float s2 = scale * scale, kappa = p->kappa, strength = p->strength;
    const int eq3 = p->magnitude, iso = p->diffusion, dform = p->dform;
    C2G_RUN(B, C2G_K_FIELDS, w, h, C2G_ARG(m), C2G_ARG(F->c0), C2G_ARG(F->vx), C2G_ARG(F->vy), C2G_ARG(F->d11),
            C2G_ARG(F->d12), C2G_ARG(F->d22), C2G_ARG(w), C2G_ARG(h), C2G_ARG(s2), C2G_ARG(kappa),
            C2G_ARG(strength), C2G_ARG(eq3), C2G_ARG(iso), C2G_ARG(dform));
  }
  c2g_cl_free(B, &m);

  /* b = G^T (D V); with keep_v the products go to scratch planes */
  {
    void *tx = F->vx, *ty = F->vy;
    if(keep_v)
    {
      if((err = c2g_cl_alloc(B, &tmp, n)) || (err = c2g_cl_alloc(B, &kw, n))) goto fail;
      C2G_RUN(B, C2G_K_COPY, w, h, C2G_ARG(F->vx), C2G_ARG(tmp), C2G_ARG(w), C2G_ARG(h));
      C2G_RUN(B, C2G_K_COPY, w, h, C2G_ARG(F->vy), C2G_ARG(kw), C2G_ARG(w), C2G_ARG(h));
      tx = tmp;
      ty = kw;
    }
    C2G_RUN(B, C2G_K_DV, w, h, C2G_ARG(tx), C2G_ARG(ty), C2G_ARG(F->d11), C2G_ARG(F->d12), C2G_ARG(F->d22),
            C2G_ARG(w), C2G_ARG(h));
    if((err = c2g_cl_alloc(B, &F->b, n))) goto fail;
    C2G_RUN(B, C2G_K_ADJ, w, h, C2G_ARG(tx), C2G_ARG(ty), C2G_ARG(F->b), C2G_ARG(w), C2G_ARG(h));
  }
  if(!keep_v)
  {
    c2g_cl_free(B, &F->vx);
    c2g_cl_free(B, &F->vy);
  }
  err = 0;
fail:
  free(weights);
  c2g_cl_free(B, &kw);
  c2g_cl_free(B, &tmp);
  c2g_cl_free(B, &m);
  if(err) c2g_cl_fields_free(B, F);
  return err;
}

/* ---- solver ------------------------------------------------------------- */

typedef struct c2g_cl_level_t
{
  int w, h;
  void *st; /* 9 coefficients per node (levels >= 1) */
  void *pw; /* 4 interpolation weights per node (all but the coarsest) */
  void *x, *b, *r;
} c2g_cl_level_t;

typedef struct c2g_cl_mg_t
{
  int nlev;
  c2g_cl_level_t lev[C2G_MG_MAX_LEVELS];
  const c2g_cl_fields_t *F;
  float alpha, tau;
  void *diag0;
  /* dot product partials */
  void *partial;
  float *host_partial;
  int groups;
  /* PCG vectors */
  void *r, *p, *q;
} c2g_cl_mg_t;

C2G_INLINE void c2g_cl_mg_free(const c2g_cl_backend_t *B, c2g_cl_mg_t *mg)
{
  for(int l = 0; l < mg->nlev; l++)
  {
    c2g_cl_free(B, &mg->lev[l].st);
    c2g_cl_free(B, &mg->lev[l].pw);
    c2g_cl_free(B, &mg->lev[l].x);
    c2g_cl_free(B, &mg->lev[l].b);
    c2g_cl_free(B, &mg->lev[l].r);
  }
  c2g_cl_free(B, &mg->diag0);
  c2g_cl_free(B, &mg->partial);
  c2g_cl_free(B, &mg->r);
  c2g_cl_free(B, &mg->p);
  c2g_cl_free(B, &mg->q);
  free(mg->host_partial);
  memset(mg, 0, sizeof(*mg));
}

/* c2g__mg_build (same level rule) plus the PCG work vectors */
C2G_INLINE int c2g_cl_mg_build(const c2g_cl_backend_t *B, c2g_cl_mg_t *mg, const c2g_cl_fields_t *F,
                               const float alpha, const float tau)
{
  const int w = F->w, h = F->h;
  const size_t n = (size_t)w * h;
  int err = 0;
  memset(mg, 0, sizeof(*mg));
  mg->F = F;
  mg->alpha = alpha;
  mg->tau = tau;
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
    c2g_cl_level_t *L = &mg->lev[l];
    L->w = lw;
    L->h = lh;
    const size_t ln = (size_t)lw * lh;
    /* level 0: x is the preconditioned residual z, b is the PCG residual */
    if((err = c2g_cl_alloc(B, &L->x, ln))) goto fail;
    if(l > 0 && ((err = c2g_cl_alloc(B, &L->b, ln)) || (err = c2g_cl_alloc(B, &L->st, 9 * ln)))) goto fail;
    if(l < nl - 1 && ((err = c2g_cl_alloc(B, &L->r, ln)) || (err = c2g_cl_alloc(B, &L->pw, 4 * ln)))) goto fail;
    lw = (lw + 1) / 2;
    lh = (lh + 1) / 2;
  }
  mg->groups = (int)((n + C2G_CL_DOT_LOCAL - 1) / C2G_CL_DOT_LOCAL);
  if(mg->groups > C2G_CL_DOT_GROUPS) mg->groups = C2G_CL_DOT_GROUPS;
  mg->host_partial = (float *)malloc(sizeof(float) * mg->groups);
  if(!mg->host_partial)
  {
    err = -1;
    goto fail;
  }
  if((err = c2g_cl_alloc(B, &mg->partial, mg->groups)) || (err = c2g_cl_alloc(B, &mg->diag0, n))
     || (err = c2g_cl_alloc(B, &mg->r, n)) || (err = c2g_cl_alloc(B, &mg->p, n))
     || (err = c2g_cl_alloc(B, &mg->q, n)))
    goto fail;

  C2G_RUN(B, C2G_K_DIAG0, w, h, C2G_ARG(mg->diag0), C2G_ARG(F->d11), C2G_ARG(F->d12), C2G_ARG(F->d22),
          C2G_ARG(w), C2G_ARG(h), C2G_ARG(mg->alpha), C2G_ARG(mg->tau));
  /* black-box hierarchy: weights of level l (two passes), then the
   * Galerkin stencils of level l + 1; level 0 reads D, the others their
   * stencils (the unused buffer argument is any valid buffer) */
  for(int l = 0; l + 1 < nl; l++)
  {
    const c2g_cl_level_t *L = &mg->lev[l], *C = &mg->lev[l + 1];
    const int l0 = l == 0;
    void *st = l0 ? F->d11 : L->st;
    for(int pass = 0; pass < 2; pass++)
      C2G_RUN(B, C2G_K_WEIGHTS, L->w, L->h, C2G_ARG(F->d11), C2G_ARG(F->d12), C2G_ARG(F->d22), C2G_ARG(st),
              C2G_ARG(L->pw), C2G_ARG(L->w), C2G_ARG(L->h), C2G_ARG(mg->alpha), C2G_ARG(mg->tau), C2G_ARG(l0),
              C2G_ARG(pass));
    C2G_RUN(B, C2G_K_RAP, C->w, C->h, C2G_ARG(F->d11), C2G_ARG(F->d12), C2G_ARG(F->d22), C2G_ARG(st),
            C2G_ARG(L->pw), C2G_ARG(C->st), C2G_ARG(L->w), C2G_ARG(L->h), C2G_ARG(C->w), C2G_ARG(C->h),
            C2G_ARG(mg->alpha), C2G_ARG(mg->tau), C2G_ARG(l0));
  }
  return 0;
fail:
  c2g_cl_mg_free(B, mg);
  return err;
}

/* deterministic dot product: fixed work-group partials summed in double */
C2G_INLINE int c2g_cl_dot(const c2g_cl_backend_t *B, c2g_cl_mg_t *mg, void *a, void *b, double *out)
{
  const int n = mg->F->w * mg->F->h;
  const size_t local[2] = { C2G_CL_DOT_LOCAL, 1 };
  const c2g_cl_arg_t args[] = { C2G_ARG(a), C2G_ARG(b), C2G_ARG(mg->partial), C2G_ARG(n),
                                C2G_LOCAL(sizeof(float) * C2G_CL_DOT_LOCAL) };
  int err = B->run(B->ctx, C2G_K_DOT, (size_t)mg->groups * C2G_CL_DOT_LOCAL, 1, local, 5, args);
  if(err) return err;
  if((err = B->read(B->ctx, mg->partial, mg->host_partial, sizeof(float) * mg->groups))) return err;
  double s = 0.0;
  for(int g = 0; g < mg->groups; g++) s += mg->host_partial[g];
  *out = s;
  return 0;
}

/* y = (alpha I + tau G^T D G) x */
C2G_INLINE int c2g_cl_op(const c2g_cl_backend_t *B, const c2g_cl_mg_t *mg, void *x, void *y)
{
  const c2g_cl_fields_t *F = mg->F;
  int err = 0;
  C2G_RUN(B, C2G_K_OP, F->w, F->h, C2G_ARG(x), C2G_ARG(y), C2G_ARG(F->d11), C2G_ARG(F->d12), C2G_ARG(F->d22),
          C2G_ARG(F->w), C2G_ARG(F->h), C2G_ARG(mg->alpha), C2G_ARG(mg->tau));
fail:
  return err;
}

/* c2g__mg_smooth: one 4-colour sweep on level l, forward or reverse */
C2G_INLINE int c2g_cl_smooth(const c2g_cl_backend_t *B, const c2g_cl_mg_t *mg, const int l, void *b,
                             const int reverse)
{
  const c2g_cl_level_t *L = &mg->lev[l];
  const c2g_cl_fields_t *F = mg->F;
  int err = 0;
  for(int cc = 0; cc < 4; cc++)
  {
    const int col = reverse ? 3 - cc : cc;
    const int pi = col & 1, pj = col >> 1;
    const size_t gx = (size_t)(L->w - pi + 1) / 2, gy = (size_t)(L->h - pj + 1) / 2;
    if(gx == 0 || gy == 0) continue;
    if(l == 0)
      C2G_RUN(B, C2G_K_SMOOTH0, gx, gy, C2G_ARG(L->x), C2G_ARG(b), C2G_ARG(mg->diag0), C2G_ARG(F->d11),
              C2G_ARG(F->d12), C2G_ARG(F->d22), C2G_ARG(L->w), C2G_ARG(L->h), C2G_ARG(mg->alpha),
              C2G_ARG(mg->tau), C2G_ARG(pi), C2G_ARG(pj));
    else
      C2G_RUN(B, C2G_K_SMOOTH_ST, gx, gy, C2G_ARG(L->x), C2G_ARG(b), C2G_ARG(L->st), C2G_ARG(L->w),
              C2G_ARG(L->h), C2G_ARG(pi), C2G_ARG(pj));
  }
fail:
  return err;
}

/* c2g__mg_vcycle: lev[l].x = M_l b; b is lev[l].b, or the given buffer on
 * level 0 */
C2G_INLINE int c2g_cl_vcycle(const c2g_cl_backend_t *B, c2g_cl_mg_t *mg, const int l, void *b0)
{
  c2g_cl_level_t *L = &mg->lev[l];
  void *b = l == 0 ? b0 : L->b;
  const float zero = 0.0f;
  int err = 0;
  C2G_RUN(B, C2G_K_FILL, L->w, L->h, C2G_ARG(L->x), C2G_ARG(L->w), C2G_ARG(L->h), C2G_ARG(zero));
  if(l == mg->nlev - 1)
  {
    for(int s = 0; s < 20; s++)
      if((err = c2g_cl_smooth(B, mg, l, b, 0)) || (err = c2g_cl_smooth(B, mg, l, b, 1))) goto fail;
    return 0;
  }
  for(int s = 0; s < 2; s++)
    if((err = c2g_cl_smooth(B, mg, l, b, 0))) goto fail;
  if(l == 0)
  {
    const c2g_cl_fields_t *F = mg->F;
    C2G_RUN(B, C2G_K_RESID0, L->w, L->h, C2G_ARG(L->x), C2G_ARG(b), C2G_ARG(L->r), C2G_ARG(F->d11),
            C2G_ARG(F->d12), C2G_ARG(F->d22), C2G_ARG(L->w), C2G_ARG(L->h), C2G_ARG(mg->alpha),
            C2G_ARG(mg->tau));
  }
  else
    C2G_RUN(B, C2G_K_RESID_ST, L->w, L->h, C2G_ARG(L->x), C2G_ARG(b), C2G_ARG(L->r), C2G_ARG(L->st),
            C2G_ARG(L->w), C2G_ARG(L->h));
  {
    c2g_cl_level_t *C = &mg->lev[l + 1];
    C2G_RUN(B, C2G_K_RESTRICT, C->w, C->h, C2G_ARG(L->r), C2G_ARG(L->pw), C2G_ARG(C->b), C2G_ARG(L->w),
            C2G_ARG(L->h), C2G_ARG(C->w), C2G_ARG(C->h));
    if((err = c2g_cl_vcycle(B, mg, l + 1, NULL))) goto fail;
    C2G_RUN(B, C2G_K_PROLONG, L->w, L->h, C2G_ARG(C->x), C2G_ARG(L->pw), C2G_ARG(L->x), C2G_ARG(L->w),
            C2G_ARG(L->h), C2G_ARG(C->w), C2G_ARG(C->h));
  }
  for(int s = 0; s < 2; s++)
    if((err = c2g_cl_smooth(B, mg, l, b, 1))) goto fail;
fail:
  return err;
}

/* c2g__pcg_run: x holds the initial guess and the result */
C2G_INLINE int c2g_cl_pcg_run(const c2g_cl_backend_t *B, c2g_cl_mg_t *mg, void *b, void *x, const int max_iter,
                              const double tol, int *iters, double *res)
{
  const int w = mg->F->w, h = mg->F->h;
  void *r = mg->r, *p = mg->p, *q = mg->q, *z = mg->lev[0].x;
  int err = 0, it = 0;
  double bn = 0.0, rn = 0.0;
  if((err = c2g_cl_op(B, mg, x, q))) goto fail;
  C2G_RUN(B, C2G_K_SUB, w, h, C2G_ARG(b), C2G_ARG(q), C2G_ARG(r), C2G_ARG(w), C2G_ARG(h));
  if((err = c2g_cl_dot(B, mg, b, b, &bn))) goto fail;
  bn = sqrt(bn);
  if(bn <= 0.0) bn = 1.0;
  if((err = c2g_cl_dot(B, mg, r, r, &rn))) goto fail;
  rn = sqrt(rn) / bn;
  if(rn > tol)
  {
    if((err = c2g_cl_vcycle(B, mg, 0, r))) goto fail;
    C2G_RUN(B, C2G_K_COPY, w, h, C2G_ARG(z), C2G_ARG(p), C2G_ARG(w), C2G_ARG(h));
    double rz = 0.0;
    if((err = c2g_cl_dot(B, mg, r, z, &rz))) goto fail;
    while(it < max_iter)
    {
      it++;
      if((err = c2g_cl_op(B, mg, p, q))) goto fail;
      double pq = 0.0;
      if((err = c2g_cl_dot(B, mg, p, q, &pq))) goto fail;
      if(pq <= 0.0) break;
      const float alpha = (float)(rz / pq);
      C2G_RUN(B, C2G_K_AXPY2, w, h, C2G_ARG(x), C2G_ARG(r), C2G_ARG(p), C2G_ARG(q), C2G_ARG(w), C2G_ARG(h),
              C2G_ARG(alpha));
      if((err = c2g_cl_dot(B, mg, r, r, &rn))) goto fail;
      rn = sqrt(rn) / bn;
      if(rn <= tol) break;
      if((err = c2g_cl_vcycle(B, mg, 0, r))) goto fail;
      double rz_new = 0.0;
      if((err = c2g_cl_dot(B, mg, r, z, &rz_new))) goto fail;
      const float beta = (float)(rz_new / rz);
      rz = rz_new;
      C2G_RUN(B, C2G_K_XPBY, w, h, C2G_ARG(p), C2G_ARG(z), C2G_ARG(w), C2G_ARG(h), C2G_ARG(beta));
    }
  }
  *iters = it;
  *res = rn;
fail:
  return err;
}

/* c2g_gradient, implicit solver, on the device: dev_in is the RGBA input
 * (w x h, the whole image at buffer scale), dev_out the RGBA output (wo x ho)
 * whose origin is (dx, dy) in the input; output = Y + strength (gray - Y),
 * Y = yrow . rgb. Sets p->iterations and p->residual. */
C2G_INLINE int c2g_cl_gradient(const c2g_cl_backend_t *B, void *dev_in, void *dev_out, const int w, const int h,
                               const int wo, const int ho, const int dx, const int dy, const float scale,
                               c2g_gradient_params_t *p, const float yrow[4], const float strength)
{
  c2g_cl_fields_t F;
  c2g_cl_mg_t mg;
  memset(&mg, 0, sizeof(mg));
  void *t = NULL;
  int err = c2g_cl_fields(B, dev_in, w, h, scale, p, &F, 0);
  if(err) return err;
  p->iterations = 0;
  p->residual = 0.0;
  const int steps = p->steps > 0 ? p->steps : 1;
  const double rb = (double)p->radius * (scale > 0.0f ? scale : 1.0f);
  const float tau = (float)(0.5 * rb * rb / steps);
  if((err = c2g_cl_mg_build(B, &mg, &F, 1.0f, tau)) || (err = c2g_cl_alloc(B, &t, (size_t)w * h))) goto fail;
  for(int s = 0; s < steps; s++)
  {
    C2G_RUN(B, C2G_K_STEP, w, h, C2G_ARG(F.c0), C2G_ARG(F.b), C2G_ARG(t), C2G_ARG(w), C2G_ARG(h), C2G_ARG(tau));
    int it = 0;
    double res = 0.0;
    if((err = c2g_cl_pcg_run(B, &mg, t, F.c0, p->max_iter, p->tol, &it, &res))) goto fail;
    p->iterations += it;
    if(res > p->residual) p->residual = res;
    C2G_RUN(B, C2G_K_CLIP, w, h, C2G_ARG(F.c0), C2G_ARG(w), C2G_ARG(h));
  }
  {
    const float yr[4] = { yrow[0], yrow[1], yrow[2], 0.0f };
    C2G_RUN(B, C2G_K_OUT, wo, ho, C2G_ARG(dev_in), C2G_ARG(F.c0), C2G_ARG(dev_out), C2G_ARG(w), C2G_ARG(wo),
            C2G_ARG(ho), C2G_ARG(dx), C2G_ARG(dy), C2G_ARG(yr), C2G_ARG(strength));
  }
fail:
  c2g_cl_free(B, &t);
  c2g_cl_mg_free(B, &mg);
  c2g_cl_fields_free(B, &F);
  return err;
}

/* ---- STRESS-AD ------------------------------------------------------------ */

/* c2g_stread's encoded planes (u, 3 w h floats) and D (in F) from the RGBA
 * input; F->c0 and F->b stay NULL */
C2G_INLINE int c2g_cl_stread_fields(const c2g_cl_backend_t *B, void *dev_in, const int w, const int h,
                                    const float scale, const c2g_stread_params_t *p, void **u, c2g_cl_fields_t *F)
{
  const size_t n = (size_t)w * h;
  void *sm = NULL, *tmp = NULL, *kw = NULL;
  float *weights = NULL;
  int err = 0;
  memset(F, 0, sizeof(*F));
  F->w = w;
  F->h = h;
  *u = NULL;
  if((err = c2g_cl_alloc(B, u, 3 * n))) goto fail;
  {
    const int enc = p->encoding;
    C2G_RUN(B, C2G_K_SA_ENCODE, w, h, C2G_ARG(dev_in), C2G_ARG(*u), C2G_ARG(w), C2G_ARG(h), C2G_ARG(enc));
  }
  /* tensor from u, or from its Gaussian blur (c2g__gauss_blur per plane) */
  void *src = *u;
  const float sigma_px = p->sigma * scale;
  if(sigma_px > 0.1f)
  {
    int r = 0;
    weights = c2g__gauss_weights(sigma_px, &r);
    if(!weights)
    {
      err = -1;
      goto fail;
    }
    if((err = c2g_cl_alloc(B, &kw, 2 * r + 1)) || (err = c2g_cl_alloc(B, &tmp, n))
       || (err = c2g_cl_alloc(B, &sm, 3 * n))
       || (err = B->write(B->ctx, kw, weights, sizeof(float) * (2 * r + 1))))
      goto fail;
    const int horiz = 0, vert = 1, zero = 0;
    for(int c = 0; c < 3; c++)
    {
      C2G_RUN(B, C2G_K_BLUR, w, h, C2G_ARG(*u), C2G_ARG(tmp), C2G_ARG(w), C2G_ARG(h), C2G_ARG(kw), C2G_ARG(r),
              C2G_ARG(horiz), C2G_ARG(c), C2G_ARG(zero));
      C2G_RUN(B, C2G_K_BLUR, w, h, C2G_ARG(tmp), C2G_ARG(sm), C2G_ARG(w), C2G_ARG(h), C2G_ARG(kw), C2G_ARG(r),
              C2G_ARG(vert), C2G_ARG(zero), C2G_ARG(c));
    }
    src = sm;
  }
  if((err = c2g_cl_alloc(B, &F->d11, n)) || (err = c2g_cl_alloc(B, &F->d12, n))
     || (err = c2g_cl_alloc(B, &F->d22, n)))
    goto fail;
  {
    const float s2 = scale * scale, kappa = p->kappa;
    const int iso = p->diffusion;
    C2G_RUN(B, C2G_K_SA_TENSOR, w, h, C2G_ARG(src), C2G_ARG(F->d11), C2G_ARG(F->d12), C2G_ARG(F->d22),
            C2G_ARG(w), C2G_ARG(h), C2G_ARG(s2), C2G_ARG(kappa), C2G_ARG(iso));
  }
fail:
  free(weights);
  c2g_cl_free(B, &kw);
  c2g_cl_free(B, &tmp);
  c2g_cl_free(B, &sm);
  if(err)
  {
    c2g_cl_free(B, u);
    c2g_cl_fields_free(B, F);
  }
  return err;
}

/* c2g_stread, implicit solver, on the device; arguments as c2g_cl_gradient.
 * env (tests, optional): device buffer of 6 w h floats receiving E_max R, G,
 * B then E_min R, G, B. Sets p->iterations and p->residual. */
C2G_INLINE int c2g_cl_stread(const c2g_cl_backend_t *B, void *dev_in, void *dev_out, const int w, const int h,
                             const int wo, const int ho, const int dx, const int dy, const float scale,
                             c2g_stread_params_t *p, const float yrow[4], const float strength, void *env)
{
  const size_t n = (size_t)w * h;
  c2g_cl_fields_t F;
  c2g_cl_mg_t mg;
  memset(&mg, 0, sizeof(mg));
  void *u = NULL, *e = NULL, *t = NULL, *nom = NULL, *den = NULL;
  int err = c2g_cl_stread_fields(B, dev_in, w, h, scale, p, &u, &F);
  if(err) return err;
  p->iterations = 0;
  p->residual = 0.0;
  const int steps = p->steps > 0 ? p->steps : 1;
  const double rb = (double)p->radius * (scale > 0.0f ? scale : 1.0f);
  const double T = 0.5 * rb * rb;
  const float tau = (float)(T / steps), a = T > 0.0 ? p->attachment / steps : 0.0f;
  if((err = c2g_cl_alloc(B, &e, n)) || (err = c2g_cl_alloc(B, &t, n)) || (err = c2g_cl_alloc(B, &nom, n))
     || (err = c2g_cl_alloc(B, &den, n)))
    goto fail;
  if(T > 0.0 && (err = c2g_cl_mg_build(B, &mg, &F, 1.0f + a, tau))) goto fail;
  {
    const float zero = 0.0f;
    C2G_RUN(B, C2G_K_FILL, w, h, C2G_ARG(nom), C2G_ARG(w), C2G_ARG(h), C2G_ARG(zero));
    C2G_RUN(B, C2G_K_FILL, w, h, C2G_ARG(den), C2G_ARG(w), C2G_ARG(h), C2G_ARG(zero));
  }
  const int from_image = p->init == C2G_STREAD_INIT_IMAGE, enhance = p->enhance_shadows;
  for(int is_max = 1; is_max >= 0; is_max--)
    for(int c = 0; c < 3; c++)
    {
      C2G_RUN(B, C2G_K_SA_INIT, w, h, C2G_ARG(e), C2G_ARG(u), C2G_ARG(w), C2G_ARG(h), C2G_ARG(c),
              C2G_ARG(is_max), C2G_ARG(from_image));
      for(int s = 0; T > 0.0 && s < steps; s++)
      {
        C2G_RUN(B, C2G_K_SA_RHS, w, h, C2G_ARG(e), C2G_ARG(u), C2G_ARG(t), C2G_ARG(w), C2G_ARG(h), C2G_ARG(c),
                C2G_ARG(a));
        int it = 0;
        double res = 0.0;
        if((err = c2g_cl_pcg_run(B, &mg, t, e, p->max_iter, p->tol, &it, &res))) goto fail;
        p->iterations += it;
        if(res > p->residual) p->residual = res;
        C2G_RUN(B, C2G_K_SA_PROJECT, w, h, C2G_ARG(e), C2G_ARG(u), C2G_ARG(w), C2G_ARG(h), C2G_ARG(c),
                C2G_ARG(is_max));
      }
      if(env)
      {
        const int plane = (is_max ? 0 : 3) + c;
        C2G_RUN(B, C2G_K_SA_STORE, w, h, C2G_ARG(e), C2G_ARG(env), C2G_ARG(w), C2G_ARG(h), C2G_ARG(plane));
      }
      C2G_RUN(B, C2G_K_SA_ACCUM, w, h, C2G_ARG(e), C2G_ARG(u), C2G_ARG(nom), C2G_ARG(den), C2G_ARG(w),
              C2G_ARG(h), C2G_ARG(c), C2G_ARG(is_max), C2G_ARG(enhance));
    }
  {
    const float yr[4] = { yrow[0], yrow[1], yrow[2], 0.0f };
    const int enc = p->encoding;
    C2G_RUN(B, C2G_K_SA_OUT, wo, ho, C2G_ARG(dev_in), C2G_ARG(nom), C2G_ARG(den), C2G_ARG(dev_out), C2G_ARG(w),
            C2G_ARG(wo), C2G_ARG(ho), C2G_ARG(dx), C2G_ARG(dy), C2G_ARG(enc), C2G_ARG(yr), C2G_ARG(strength));
  }
fail:
  c2g_cl_free(B, &den);
  c2g_cl_free(B, &nom);
  c2g_cl_free(B, &t);
  c2g_cl_free(B, &e);
  c2g_cl_free(B, &u);
  c2g_cl_mg_free(B, &mg);
  c2g_cl_fields_free(B, &F);
  return err;
}
