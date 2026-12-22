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
  pre- and post-processing follow tools/depthfocus/depth_infer.py, which
  was checked against the model references:
  - Depth Pro: the traced ONNX graph and preprocessor_config.json of
    onnx-community/DepthPro-ONNX. input any size (resized to 1536x1536 in
    the graph), normalized (v - 0.5) / 0.5; predicted_depth is z-depth in
    metres at the input size, focallength_px is in input pixels, and depth
    scales linearly with the focal length (depth = f_px / (w * C))
  - UniDepth V2: model_meta.json of the dynamic-shape exports, which
    copies upstream UniDepthV2.infer(): ImageNet normalization, pad to an
    aspect ratio in [0.5, 2.5], resize to 200k..600k pixels in multiples
    of 14 (bilinear, half-pixel, no antialiasing), and the inverse on the
    outputs. confidence is exp(log error), larger is worse
*/

#include "common/ai/depth.h"
#include "common/ai_models.h"
#include "ai/backend.h"
#include "common/database.h"
#include "common/darktable.h"
#include "common/file_location.h"
#include "common/grealpath.h"
#include "common/image.h"
#include <errno.h>
#include <glib/gstdio.h>
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <tiffio.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#define TASK_KEY "depth"

typedef enum _depth_arch_t
{
  _ARCH_DEPTHPRO,
  _ARCH_UNIDEPTH_V2
} _depth_arch_t;

struct dt_depth_context_t
{
  dt_ai_environment_t *env;
  dt_ai_context_t *ai;      // main graph
  dt_ai_context_t *ai_cam;  // UniDepth camera-conditioned graph, may be NULL
  char *model_id;
  char *camera_file;
  _depth_arch_t arch;
  // UniDepth preprocessing (model_meta.json "preprocessing")
  double ratio_lo, ratio_hi;
  double pixels_lo, pixels_hi;
  int multiple;
};

// peak memory of a model whose manifest has no "memory_mb", in MB: the
// largest export of the family, as tools/depthfocus/install_model.sh
// records it (default arena, else none)
#define DEPTHPRO_FALLBACK_MB 14400.0
#define DEPTHPRO_FALLBACK_OFF_MB 7900.0
#define UNIDEPTH_FALLBACK_MB 6250.0
#define UNIDEPTH_FALLBACK_OFF_MB 4650.0

static const float _imagenet_mean[3] = { 0.485f, 0.456f, 0.406f };
static const float _imagenet_std[3] = { 0.229f, 0.224f, 0.225f };

// UniDepth first, larger first: the default when nothing was chosen
static int _model_rank(const char *id)
{
  if(!strstr(id, "unidepth")) return 10;
  if(strstr(id, "large")) return 0;
  if(strstr(id, "base")) return 1;
  if(strstr(id, "small")) return 2;
  return 3;
}

static gint _model_cmp(gconstpointer a, gconstpointer b)
{
  return _model_rank(a) - _model_rank(b);
}

GList *dt_depth_models(void)
{
  GList *ids = NULL;
  const int count = dt_ai_models_get_count();
  for(int i = 0; i < count; i++)
  {
    dt_ai_model_t *m = dt_ai_models_get_by_index(i);
    if(m && m->task && !strcmp(m->task, TASK_KEY)
       && (m->status == DT_AI_MODEL_DOWNLOADED || m->status == DT_AI_MODEL_UPDATE_AVAILABLE))
      ids = g_list_prepend(ids, g_strdup(m->id));
    dt_ai_model_free(m);
  }
  // g_list_sort() is stable: registry order within a rank
  return g_list_sort(g_list_reverse(ids), _model_cmp);
}

dt_depth_context_t *dt_depth_load(dt_ai_environment_t *env,
                                  const char *model_id)
{
  if(!env) return NULL;
  if(!model_id || !model_id[0])
  {
    dt_print(DT_DEBUG_AI, "[depth] no depth model given");
    return NULL;
  }
  char *id = g_strdup(model_id);

  const dt_ai_model_info_t *info = dt_ai_get_model_info_by_id(env, id);
  if(!info)
  {
    dt_print(DT_DEBUG_AI, "[depth] model '%s' not found", id);
    g_free(id);
    return NULL;
  }

  dt_depth_context_t *ctx = g_new0(dt_depth_context_t, 1);
  ctx->env = env;
  ctx->model_id = id;
  if(info->arch && !strcmp(info->arch, "depthpro"))
    ctx->arch = _ARCH_DEPTHPRO;
  else if(info->arch && !strcmp(info->arch, "unidepth-v2"))
  {
    ctx->arch = _ARCH_UNIDEPTH_V2;
    ctx->ratio_lo = dt_ai_model_attribute_double(info, "ratio_min", 0.5);
    ctx->ratio_hi = dt_ai_model_attribute_double(info, "ratio_max", 2.5);
    ctx->pixels_lo = dt_ai_model_attribute_double(info, "pixels_min", 200000.0);
    ctx->pixels_hi = dt_ai_model_attribute_double(info, "pixels_max", 600000.0);
    ctx->multiple = dt_ai_model_attribute_int(info, "shape_multiple", 14);
    ctx->camera_file = dt_ai_model_attribute_string(info, "camera_model");
  }
  else
  {
    dt_print(DT_DEBUG_ALWAYS, "[depth] model '%s': unknown arch '%s'",
             id, info->arch ? info->arch : "");
    dt_depth_free(ctx);
    return NULL;
  }

  ctx->ai = dt_ai_load_model(env, id, NULL, DT_AI_PROVIDER_CONFIGURED);
  if(!ctx->ai)
  {
    dt_print(DT_DEBUG_ALWAYS, "[depth] failed to load model '%s'", id);
    dt_depth_free(ctx);
    return NULL;
  }
  dt_print(DT_DEBUG_AI, "[depth] loaded model '%s' (%s)", id, info->arch);
  return ctx;
}

gboolean dt_depth_plan_memory(dt_ai_environment_t *env,
                              const char *model_id,
                              double *need_mb,
                              double *free_mb)
{
  *need_mb = 0.0;
  *free_mb = dt_ai_free_memory_mb();
  const dt_ai_model_info_t *info = env && model_id ? dt_ai_get_model_info_by_id(env, model_id) : NULL;
  if(!info) return FALSE;
  // fixed input size: the estimate does not depend on the image
  const gboolean depthpro = info->arch && !strcmp(info->arch, "depthpro");
  gboolean fits = FALSE;
  dt_ai_cpu_arena_t arena = DT_AI_CPU_ARENA_DEFAULT;
  while(TRUE)
  {
    *need_mb = dt_ai_model_memory_mb(info, arena, 0.0);
    if(*need_mb < 0.0)
      *need_mb = arena == DT_AI_CPU_ARENA_OFF ? (depthpro ? DEPTHPRO_FALLBACK_OFF_MB : UNIDEPTH_FALLBACK_OFF_MB)
                                              : (depthpro ? DEPTHPRO_FALLBACK_MB : UNIDEPTH_FALLBACK_MB);
    fits = *free_mb <= 0.0 || *need_mb <= *free_mb - DT_AI_MEMORY_MARGIN_MB;
    if(fits || arena == DT_AI_CPU_ARENA_OFF) break;
    arena = DT_AI_CPU_ARENA_OFF;
  }
  if(fits) dt_ai_env_set_cpu_arena(env, arena);
  dt_print(DT_DEBUG_AI, "[depth] %s: %s %s arena, needs %.0f MB, %.0f MB free (margin %d MB)",
           model_id, fits ? "using" : "does not fit even with",
           arena == DT_AI_CPU_ARENA_OFF ? "no" : "the default", *need_mb, *free_mb, DT_AI_MEMORY_MARGIN_MB);
  return fits;
}

void dt_depth_free(dt_depth_context_t *ctx)
{
  if(!ctx) return;
  if(ctx->ai) dt_ai_unload_model(ctx->ai);
  if(ctx->ai_cam) dt_ai_unload_model(ctx->ai_cam);
  g_free(ctx->model_id);
  g_free(ctx->camera_file);
  g_free(ctx);
}

const char *dt_depth_model_id(const dt_depth_context_t *ctx)
{
  return ctx ? ctx->model_id : NULL;
}

void dt_depth_grid_size(const int full_w,
                        const int full_h,
                        int *grid_w,
                        int *grid_h)
{
  const double s = fmin(1.0, (double)DT_DEPTH_GRID_MAX / MAX(full_w, full_h));
  *grid_w = MAX(1, (int)round(full_w * s));
  *grid_h = MAX(1, (int)round(full_h * s));
}

void dt_depth_map_free(dt_depth_map_t *map)
{
  if(!map) return;
  dt_free_align(map->depth);
  dt_free_align(map->confidence);
  g_free(map);
}

static dt_depth_map_t *_map_new(const int w, const int h)
{
  dt_depth_map_t *map = g_new0(dt_depth_map_t, 1);
  map->width = w;
  map->height = h;
  map->depth = dt_alloc_align_float((size_t)w * h);
  map->confidence = dt_alloc_align_float((size_t)w * h);
  if(!map->depth || !map->confidence)
  {
    dt_depth_map_free(map);
    return NULL;
  }
  return map;
}

static int _output_index(dt_ai_context_t *ai, const char *name)
{
  const int n = dt_ai_get_output_count(ai);
  for(int i = 0; i < n; i++)
  {
    const char *o = dt_ai_get_output_name(ai, i);
    if(o && !strcmp(o, name)) return i;
  }
  return -1;
}

static inline gboolean _cancelled(const gint *cancel)
{
  return cancel && g_atomic_int_get(cancel);
}

// Depth Pro

static dt_depth_map_t *_run_depthpro(dt_depth_context_t *ctx,
                                     const float *rgb,
                                     const int w,
                                     const int h,
                                     const int ch,
                                     const float f_px_grid)
{
  const int i_depth = _output_index(ctx->ai, "predicted_depth");
  const int i_focal = _output_index(ctx->ai, "focallength_px");
  if(i_depth < 0 || i_focal < 0 || dt_ai_get_output_count(ctx->ai) != 2)
  {
    dt_print(DT_DEBUG_ALWAYS, "[depth] %s: unexpected Depth Pro outputs", ctx->model_id);
    return NULL;
  }

  const size_t npix = (size_t)w * h;
  float *x = dt_alloc_align_float(3 * npix);
  dt_depth_map_t *map = _map_new(w, h);
  if(!x || !map)
  {
    dt_free_align(x);
    dt_depth_map_free(map);
    return NULL;
  }
  // NCHW, (v - 0.5) / 0.5
  for(size_t i = 0; i < npix; i++)
    for(int c = 0; c < 3; c++)
      x[c * npix + i] = 2.0f * rgb[i * ch + c] - 1.0f;

  int64_t in_shape[4] = { 1, 3, h, w };
  dt_ai_tensor_t input = { .data = x, .type = DT_AI_FLOAT, .shape = in_shape, .ndim = 4 };
  float focal = 0.0f;
  int64_t depth_shape[3] = { 1, h, w };
  int64_t focal_shape[2] = { 1, 1 };
  dt_ai_tensor_t outputs[2];
  outputs[i_depth] = (dt_ai_tensor_t){ .data = map->depth, .type = DT_AI_FLOAT,
                                       .shape = depth_shape, .ndim = 3 };
  outputs[i_focal] = (dt_ai_tensor_t){ .data = &focal, .type = DT_AI_FLOAT,
                                       .shape = focal_shape, .ndim = 2 };
  const int err = dt_ai_run(ctx->ai, &input, 1, outputs, 2);
  dt_free_align(x);
  if(err || depth_shape[1] != h || depth_shape[2] != w || !(focal > 0.0f))
  {
    dt_print(DT_DEBUG_ALWAYS, "[depth] Depth Pro inference failed (%d)", err);
    dt_depth_map_free(map);
    return NULL;
  }

  map->f_px_model = focal;
  map->f_px = focal;
  if(f_px_grid > 0.0f)
  {
    // depth is f_px / (w C): exact for a different focal length
    const float s = f_px_grid / focal;
    for(size_t i = 0; i < npix; i++) map->depth[i] *= s;
    map->f_px = f_px_grid;
  }
  for(size_t i = 0; i < npix; i++) map->confidence[i] = 1.0f;
  return map;
}

// UniDepth V2

typedef struct _unidepth_fit_t
{
  int pad_l, pad_r, pad_t, pad_b;
  int hp, wp;  // padded size
  int h, w;    // network size
  double f;    // scale
} _unidepth_fit_t;

// upstream_fit() of infer_onnx.py
static _unidepth_fit_t _unidepth_fit(const dt_depth_context_t *ctx,
                                     const int H,
                                     const int W)
{
  _unidepth_fit_t r = { 0 };
  const double ar = (double)W / H;
  const double t = fmin(ctx->ratio_hi, fmax(ctx->ratio_lo, ar));
  if(ar > t)
  {
    r.hp = (int)(W / t);
    r.wp = W;
    r.pad_t = (r.hp - H) / 2;
    r.pad_b = r.hp - H - r.pad_t;
  }
  else
  {
    r.hp = H;
    r.wp = (int)(H * t);
    r.pad_l = (r.wp - W) / 2;
    r.pad_r = r.wp - W - r.pad_l;
  }
  const double n = (double)r.hp * r.wp;
  const double target = fmin(ctx->pixels_hi, fmax(ctx->pixels_lo, n));
  r.f = sqrt(target / n);
  const int m = ctx->multiple;
  r.h = (int)ceil((double)(int)(r.hp * r.f) / m) * m;
  r.w = (int)ceil((double)(int)(r.wp * r.f) / m) * m;
  return r;
}

// bilinear taps, half-pixel centers, no antialiasing (_bilinear_taps() of
// infer_onnx.py, float32 like the reference)
static void _taps(const int n_in, const int n_out, int *i0, int *i1, float *w1)
{
  const float scale = (float)n_in / (float)n_out;
  for(int o = 0; o < n_out; o++)
  {
    float src = (float)((double)scale * (o + 0.5) - 0.5);
    src = fmaxf(src, 0.0f);
    const int a = MIN((int)src, n_in - 1);
    i0[o] = a;
    i1[o] = MIN(a + 1, n_in - 1);
    w1[o] = src - (float)a;
  }
}

// resize planar c x h x w to c x oh x ow: width first, then height, as
// resize_bilinear() of infer_onnx.py
static float *_resize_planar(const float *in,
                             const int c,
                             const int h,
                             const int w,
                             const int oh,
                             const int ow)
{
  int *xi0 = g_new(int, ow), *xi1 = g_new(int, ow);
  int *yi0 = g_new(int, oh), *yi1 = g_new(int, oh);
  float *xw = g_new(float, ow), *yw = g_new(float, oh);
  _taps(w, ow, xi0, xi1, xw);
  _taps(h, oh, yi0, yi1, yw);
  float *tmp = dt_alloc_align_float((size_t)c * h * ow);
  float *out = dt_alloc_align_float((size_t)c * oh * ow);
  if(tmp && out)
  {
    DT_OMP_FOR(collapse(2))
    for(int k = 0; k < c; k++)
      for(int y = 0; y < h; y++)
      {
        const float *row = in + ((size_t)k * h + y) * w;
        float *t = tmp + ((size_t)k * h + y) * ow;
        for(int x = 0; x < ow; x++)
          t[x] = row[xi0[x]] * (1.0f - xw[x]) + row[xi1[x]] * xw[x];
      }
    DT_OMP_FOR(collapse(2))
    for(int k = 0; k < c; k++)
      for(int y = 0; y < oh; y++)
      {
        const float *r0 = tmp + ((size_t)k * h + yi0[y]) * ow;
        const float *r1 = tmp + ((size_t)k * h + yi1[y]) * ow;
        float *o = out + ((size_t)k * oh + y) * ow;
        const float b = yw[y], a = 1.0f - b;
        for(int x = 0; x < ow; x++) o[x] = r0[x] * a + r1[x] * b;
      }
  }
  else
  {
    dt_free_align(out);
    out = NULL;
  }
  dt_free_align(tmp);
  g_free(xi0); g_free(xi1); g_free(yi0); g_free(yi1); g_free(xw); g_free(yw);
  return out;
}

// network-size plane to the grid: resize to the padded size, then crop
// (restore() of infer_onnx.py)
static gboolean _unidepth_restore(const float *net,
                                  const _unidepth_fit_t *fit,
                                  const int W,
                                  const int H,
                                  float *out)
{
  float *full = _resize_planar(net, 1, fit->h, fit->w, fit->hp, fit->wp);
  if(!full) return FALSE;
  for(int y = 0; y < H; y++)
    memcpy(out + (size_t)y * W, full + (size_t)(y + fit->pad_t) * fit->wp + fit->pad_l,
           sizeof(float) * W);
  dt_free_align(full);
  return TRUE;
}

static int _cmp_float(const void *a, const void *b)
{
  const float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

static dt_depth_map_t *_run_unidepth(dt_depth_context_t *ctx,
                                     const float *rgb,
                                     const int W,
                                     const int H,
                                     const int ch,
                                     const float f_px_grid)
{
  // the camera-conditioned graph is loaded on first use
  dt_ai_context_t *ai = ctx->ai;
  if(f_px_grid > 0.0f && ctx->camera_file)
  {
    if(!ctx->ai_cam)
      ctx->ai_cam = dt_ai_load_model(ctx->env, ctx->model_id, ctx->camera_file,
                                     DT_AI_PROVIDER_CONFIGURED);
    if(ctx->ai_cam)
      ai = ctx->ai_cam;
    else
      dt_print(DT_DEBUG_ALWAYS, "[depth] %s: cannot load %s, using the image-only graph",
               ctx->model_id, ctx->camera_file);
  }
  const gboolean with_camera = ai == ctx->ai_cam;

  const char *names[5] = { "depth", "points", "confidence", "intrinsics", "rays" };
  const int n_out = dt_ai_get_output_count(ai);
  int idx[5];
  for(int k = 0; k < 5; k++) idx[k] = _output_index(ai, names[k]);
  if(n_out != 5 || idx[0] < 0 || idx[1] < 0 || idx[2] < 0 || idx[3] < 0 || idx[4] < 0
     || dt_ai_get_input_count(ai) != (with_camera ? 2 : 1))
  {
    dt_print(DT_DEBUG_ALWAYS, "[depth] %s: unexpected UniDepth inputs or outputs", ctx->model_id);
    return NULL;
  }

  const _unidepth_fit_t fit = _unidepth_fit(ctx, H, W);
  const size_t np = (size_t)fit.hp * fit.wp;
  const size_t nn = (size_t)fit.h * fit.w;

  // normalize, pad with 0 (the mean color), resize
  float *padded = dt_calloc_align_float(3 * np);
  if(!padded) return NULL;
  for(int c = 0; c < 3; c++)
    for(int y = 0; y < H; y++)
      for(int x = 0; x < W; x++)
        padded[(size_t)c * np + (size_t)(y + fit.pad_t) * fit.wp + x + fit.pad_l]
          = (rgb[((size_t)y * W + x) * ch + c] - _imagenet_mean[c]) / _imagenet_std[c];
  float *x = _resize_planar(padded, 3, fit.hp, fit.wp, fit.h, fit.w);
  dt_free_align(padded);
  if(!x) return NULL;

  // intrinsics in network pixels: principal point at the grid center,
  // shifted by the padding, then everything scaled by f (as upstream)
  float K[9] = { 0 };
  if(with_camera)
  {
    K[0] = (float)(f_px_grid * fit.f);
    K[2] = (float)((0.5 * W + fit.pad_l) * fit.f);
    K[4] = (float)(f_px_grid * fit.f);
    K[5] = (float)((0.5 * H + fit.pad_t) * fit.f);
    K[8] = 1.0f;
  }

  float *o_depth = dt_alloc_align_float(nn), *o_conf = dt_alloc_align_float(nn);
  float *o_points = dt_alloc_align_float(3 * nn), *o_rays = dt_alloc_align_float(3 * nn);
  float o_K[9] = { 0 };
  dt_depth_map_t *map = _map_new(W, H);
  int err = -1;
  if(o_depth && o_conf && o_points && o_rays && map)
  {
    int64_t in_shape[4] = { 1, 3, fit.h, fit.w };
    int64_t k_shape[3] = { 1, 3, 3 };
    dt_ai_tensor_t inputs[2] = {
      { .data = x, .type = DT_AI_FLOAT, .shape = in_shape, .ndim = 4 },
      { .data = K, .type = DT_AI_FLOAT, .shape = k_shape, .ndim = 3 } };
    int64_t s_depth[4] = { 1, 1, fit.h, fit.w }, s_conf[4] = { 1, 1, fit.h, fit.w };
    int64_t s_points[4] = { 1, 3, fit.h, fit.w }, s_rays[4] = { 1, 3, fit.h, fit.w };
    int64_t s_K[3] = { 1, 3, 3 };
    dt_ai_tensor_t outputs[5];
    outputs[idx[0]] = (dt_ai_tensor_t){ .data = o_depth, .type = DT_AI_FLOAT, .shape = s_depth, .ndim = 4 };
    outputs[idx[1]] = (dt_ai_tensor_t){ .data = o_points, .type = DT_AI_FLOAT, .shape = s_points, .ndim = 4 };
    outputs[idx[2]] = (dt_ai_tensor_t){ .data = o_conf, .type = DT_AI_FLOAT, .shape = s_conf, .ndim = 4 };
    outputs[idx[3]] = (dt_ai_tensor_t){ .data = o_K, .type = DT_AI_FLOAT, .shape = s_K, .ndim = 3 };
    outputs[idx[4]] = (dt_ai_tensor_t){ .data = o_rays, .type = DT_AI_FLOAT, .shape = s_rays, .ndim = 4 };
    err = dt_ai_run(ai, inputs, with_camera ? 2 : 1, outputs, 5);
    if(!err && (s_depth[2] != fit.h || s_depth[3] != fit.w)) err = -10;
  }
  dt_free_align(x);
  dt_free_align(o_points);
  dt_free_align(o_rays);

  if(!err && _unidepth_restore(o_depth, &fit, W, H, map->depth)
     && _unidepth_restore(o_conf, &fit, W, H, map->confidence))
  {
    map->has_confidence = TRUE;
    // confidence: exp(-max(0, log c - median(log c))), 1 where the error
    // is at most the median
    const size_t n = (size_t)W * H;
    float *lc = dt_alloc_align_float(n);
    if(lc)
    {
      for(size_t i = 0; i < n; i++) lc[i] = logf(fmaxf(map->confidence[i], 1e-30f));
      float *sorted = dt_alloc_align_float(n);
      if(sorted)
      {
        memcpy(sorted, lc, sizeof(float) * n);
        qsort(sorted, n, sizeof(float), _cmp_float);
        const float med = n % 2 ? sorted[n / 2] : 0.5f * (sorted[n / 2 - 1] + sorted[n / 2]);
        for(size_t i = 0; i < n; i++)
          map->confidence[i] = expf(-fmaxf(0.0f, lc[i] - med));
        dt_free_align(sorted);
      }
      else err = -11;
      dt_free_align(lc);
    }
    else err = -11;

    // estimated focal length back in grid pixels
    const double fx = o_K[0] / fit.f, fy = o_K[4] / fit.f;
    map->f_px_model = (float)(0.5 * (fx + fy));
    map->f_px = with_camera ? f_px_grid : map->f_px_model;
  }
  else if(!err)
    err = -12;

  dt_free_align(o_depth);
  dt_free_align(o_conf);
  if(err)
  {
    dt_print(DT_DEBUG_ALWAYS, "[depth] UniDepth inference failed (%d)", err);
    dt_depth_map_free(map);
    return NULL;
  }
  return map;
}

dt_depth_map_t *dt_depth_estimate(dt_depth_context_t *ctx,
                                  const float *rgb,
                                  const int grid_w,
                                  const int grid_h,
                                  const int channels,
                                  const float f_px_grid,
                                  const gint *cancel)
{
  if(!ctx || !rgb || grid_w < 1 || grid_h < 1 || (channels != 3 && channels != 4))
    return NULL;
  if(_cancelled(cancel)) return NULL;

  const double t0 = dt_get_wtime();
  dt_depth_map_t *map = ctx->arch == _ARCH_DEPTHPRO
    ? _run_depthpro(ctx, rgb, grid_w, grid_h, channels, f_px_grid)
    : _run_unidepth(ctx, rgb, grid_w, grid_h, channels, f_px_grid);
  if(!map) return NULL;
  if(_cancelled(cancel))
  {
    dt_depth_map_free(map);
    return NULL;
  }
  map->seconds = dt_get_wtime() - t0;
  g_strlcpy(map->model_id, ctx->model_id, sizeof(map->model_id));
  dt_print(DT_DEBUG_AI, "[depth] %s: %dx%d in %.2f s, f_px %.1f (model %.1f)",
           ctx->model_id, grid_w, grid_h, map->seconds, map->f_px, map->f_px_model);
  return map;
}

/* on disk: two TIFFs next to the image, named like its XMP sidecar
   (DSCF5299.RAF.depth.tif, a duplicate DSCF5299_01.RAF.depth.tif), so the
   depth stays with the photo:
     <name>.depth.tif             z-depth in metres, 32-bit float
     <name>.depth-confidence.tif  confidence, 0..1 as 0..65535, written
                                  only for models that give one
   the ImageDescription tag holds the metadata: a first line naming the
   format, then key=value lines. Where the image's folder is not writable
   both go to the cache directory as the object mask's (segmentation.c):
   one directory per library, files named by image id.
   FIXME: 16-bit floats would make the depth file about 9 times smaller
   (0.5 MB instead of 4.6 MB for a 1536x1024 grid): float32 does not
   compress, its low bits are noise. They round the depth by up to 0.05 %,
   which moved about 80 pixels of 2 million by more than 1/255 on object
   edges in a test render */

#define DEPTH_FILE_FORMAT "darktable depth map 1"
#define DEPTH_FILE_DEPTH ".depth.tif"
#define DEPTH_FILE_CONFIDENCE ".depth-confidence.tif"
#define DEPTH_CACHE_SUBDIR "depthfocus"

// the image path without extension for the depth files, or FALSE
static gboolean _sidecar_base(const dt_imgid_t imgid, char *out, const size_t size)
{
  gboolean from_cache = FALSE;
  char path[PATH_MAX] = { 0 };
  dt_image_full_path(imgid, path, sizeof(path), &from_cache);
  if(!path[0]) return FALSE;
  dt_image_path_append_version(imgid, path, sizeof(path));
  return g_strlcpy(out, path, size) < size;
}

static gboolean _cache_base(const dt_imgid_t imgid, char *out, const size_t size)
{
  const gchar *dbpath = darktable.db ? dt_database_get_path(darktable.db) : NULL;
  if(!dbpath || !strcmp(dbpath, ":memory:")) return FALSE;

  char cachedir[PATH_MAX] = { 0 };
  dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
  gchar *abspath = g_realpath(dbpath);
  if(!abspath) abspath = g_strdup(dbpath);
  gchar *hash = g_compute_checksum_for_string(G_CHECKSUM_SHA1, abspath, -1);
  const int n = snprintf(out, size, "%s/%s-%s.d/%d", cachedir, DEPTH_CACHE_SUBDIR, hash, imgid);
  g_free(hash);
  g_free(abspath);
  return n < (int)size;
}

static TIFF *_tiff_open(const char *path, const char *mode)
{
#ifdef _WIN32
  wchar_t *wpath = g_utf8_to_utf16(path, -1, NULL, NULL, NULL);
  TIFF *tif = TIFFOpenW(wpath, mode);
  g_free(wpath);
#else
  TIFF *tif = TIFFOpen(path, mode);
#endif
  return tif;
}

typedef struct _depth_meta_t
{
  gboolean confidence;
  char model_id[128];
  dt_hash_t hash;
  int full_width, full_height;
  float f_px, f_px_model;
  double seconds;
} _depth_meta_t;

static gchar *_meta_print(const dt_depth_map_t *map, const gboolean confidence)
{
  char f_px[G_ASCII_DTOSTR_BUF_SIZE], f_model[G_ASCII_DTOSTR_BUF_SIZE], sec[G_ASCII_DTOSTR_BUF_SIZE];
  g_ascii_formatd(f_px, sizeof(f_px), "%.9g", map->f_px);
  g_ascii_formatd(f_model, sizeof(f_model), "%.9g", map->f_px_model);
  g_ascii_formatd(sec, sizeof(sec), "%.3f", map->seconds);
  return g_strdup_printf(DEPTH_FILE_FORMAT "\n"
                         "content=%s\n"
                         "%s\n"
                         "model=%s\n"
                         "hash=%016" PRIx64 "\n"
                         "image_width=%d\n"
                         "image_height=%d\n"
                         "f_px=%s\n"
                         "f_px_model=%s\n"
                         "seconds=%s\n",
                         confidence ? "confidence" : "depth",
                         confidence ? "scale=65535" : "unit=m",
                         map->model_id, (uint64_t)map->hash,
                         map->full_width, map->full_height, f_px, f_model, sec);
}

static gboolean _meta_parse(const char *text, _depth_meta_t *m)
{
  memset(m, 0, sizeof(*m));
  gchar **lines = g_strsplit(text, "\n", -1);
  gboolean ok = lines[0] && !strcmp(lines[0], DEPTH_FILE_FORMAT);
  int content = -1;
  for(int i = 1; ok && lines[i]; i++)
  {
    const char *eq = strchr(lines[i], '=');
    if(!eq) continue;
    const char *v = eq + 1;
    const size_t k = eq - lines[i];
#define KEY(name) (k == strlen(name) && !strncmp(lines[i], name, k))
    if(KEY("content"))
      content = !strcmp(v, "confidence") ? 1 : !strcmp(v, "depth") ? 0 : -1;
    else if(KEY("model"))
      g_strlcpy(m->model_id, v, sizeof(m->model_id));
    else if(KEY("hash"))
      m->hash = g_ascii_strtoull(v, NULL, 16);
    else if(KEY("image_width"))
      m->full_width = atoi(v);
    else if(KEY("image_height"))
      m->full_height = atoi(v);
    else if(KEY("f_px"))
      m->f_px = g_ascii_strtod(v, NULL);
    else if(KEY("f_px_model"))
      m->f_px_model = g_ascii_strtod(v, NULL);
    else if(KEY("seconds"))
      m->seconds = g_ascii_strtod(v, NULL);
#undef KEY
  }
  g_strfreev(lines);
  m->confidence = content == 1;
  return ok && content >= 0 && m->full_width > 0 && m->full_height > 0;
}

static gboolean _write_tiff(const dt_depth_map_t *map, const char *path, const gboolean confidence)
{
  // write to a temporary file and rename, so a reader never sees half a file
  gchar *tmp = g_strdup_printf("%s.tmp", path);
  TIFF *tif = _tiff_open(tmp, "w");
  const int w = map->width, h = map->height;
  uint16_t *row = tif && confidence ? g_try_new(uint16_t, w) : NULL;
  gboolean ok = tif && (row || !confidence);
  if(ok)
  {
    gchar *desc = _meta_print(map, confidence);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, confidence ? 16 : 32);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, confidence ? SAMPLEFORMAT_UINT : SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    // no predictor: common readers decode deflate without one
    TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_NONE);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, TIFFDefaultStripSize(tif, 0));
    TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, desc);
    TIFFSetField(tif, TIFFTAG_SOFTWARE, darktable_package_string);
    g_free(desc);
    for(int y = 0; ok && y < h; y++)
    {
      const float *in = (confidence ? map->confidence : map->depth) + (size_t)y * w;
      if(confidence)
      {
        for(int x = 0; x < w; x++) row[x] = (uint16_t)lrintf(65535.0f * CLAMP(in[x], 0.0f, 1.0f));
        ok = TIFFWriteScanline(tif, row, y, 0) == 1;
      }
      else // libtiff changes the row only for a predictor or a foreign byte order
        ok = TIFFWriteScanline(tif, (void *)in, y, 0) == 1;
    }
    ok = ok && TIFFFlush(tif) == 1;
  }
  g_free(row);
  if(tif) TIFFClose(tif);
  if(ok) ok = g_rename(tmp, path) == 0;
  if(!ok) g_unlink(tmp);
  g_free(tmp);
  dt_print(DT_DEBUG_AI, "[depth] %s %s", ok ? "saved" : "write failed", path);
  return ok;
}

// open a depth file for reading and check its layout and metadata
static TIFF *_read_open(const char *path, const gboolean confidence, _depth_meta_t *m, int *w, int *h)
{
  if(!g_file_test(path, G_FILE_TEST_IS_REGULAR)) return NULL;
  TIFF *tif = _tiff_open(path, "r");
  if(!tif) return NULL;
  uint32_t width = 0, height = 0;
  uint16_t spp = 0, bps = 0, format = 0, planar = 0;
  const char *desc = NULL;
  const gboolean ok = TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &width)
    && TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &height)
    && TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp) && spp == 1
    && TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps) && bps == (confidence ? 16 : 32)
    && TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format)
    && format == (confidence ? SAMPLEFORMAT_UINT : SAMPLEFORMAT_IEEEFP)
    && TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar) && planar == PLANARCONFIG_CONTIG
    && TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &desc) && desc
    && _meta_parse(desc, m) && m->confidence == confidence
    && width > 0 && height > 0 && width <= 4 * DT_DEPTH_GRID_MAX && height <= 4 * DT_DEPTH_GRID_MAX;
  if(!ok)
  {
    dt_print(DT_DEBUG_AI, "[depth] unreadable %s", path);
    TIFFClose(tif);
    return NULL;
  }
  *w = width;
  *h = height;
  return tif;
}

static gboolean _read_rows(TIFF *tif, const gboolean confidence, float *out, const int w, const int h)
{
  uint16_t *row = confidence ? g_try_new(uint16_t, w) : NULL;
  gboolean ok = row || !confidence;
  for(int y = 0; ok && y < h; y++)
  {
    float *o = out + (size_t)y * w;
    if(confidence)
    {
      ok = TIFFReadScanline(tif, row, y, 0) == 1;
      for(int x = 0; ok && x < w; x++) o[x] = row[x] / 65535.0f;
    }
    else
      ok = TIFFReadScanline(tif, o, y, 0) == 1;
  }
  g_free(row);
  return ok;
}

static void _unlink(const char *base)
{
  gchar *depth = g_strconcat(base, DEPTH_FILE_DEPTH, NULL);
  gchar *conf = g_strconcat(base, DEPTH_FILE_CONFIDENCE, NULL);
  g_unlink(depth);
  g_unlink(conf);
  g_free(depth);
  g_free(conf);
}

static gboolean _save(const dt_depth_map_t *map, const char *base, const gboolean mkdir)
{
  if(mkdir)
  {
    gchar *dir = g_path_get_dirname(base);
    g_mkdir_with_parents(dir, 0755);
    g_free(dir);
  }
  gchar *depth = g_strconcat(base, DEPTH_FILE_DEPTH, NULL);
  gchar *conf = g_strconcat(base, DEPTH_FILE_CONFIDENCE, NULL);
  // the confidence first: a reader that finds the new depth with an older
  // confidence drops the confidence, its metadata does not match
  gboolean ok = map->has_confidence ? _write_tiff(map, conf, TRUE) : TRUE;
  if(ok) ok = _write_tiff(map, depth, FALSE);
  if(!ok || !map->has_confidence) g_unlink(conf);
  g_free(depth);
  g_free(conf);
  return ok;
}

gboolean dt_depth_cache_save(const dt_depth_map_t *map,
                             const dt_imgid_t imgid)
{
  if(!map) return FALSE;
  char side[PATH_MAX] = { 0 }, cache[PATH_MAX] = { 0 };
  const gboolean have_cache = _cache_base(imgid, cache, sizeof(cache));
  if(_sidecar_base(imgid, side, sizeof(side)) && _save(map, side, FALSE))
  {
    // an older copy in the cache would only be found if the sidecar went
    if(have_cache) _unlink(cache);
    return TRUE;
  }
  return have_cache && _save(map, cache, TRUE);
}

static dt_depth_map_t *_load(const char *base)
{
  gchar *path = g_strconcat(base, DEPTH_FILE_DEPTH, NULL);
  _depth_meta_t m;
  int w = 0, h = 0;
  TIFF *tif = _read_open(path, FALSE, &m, &w, &h);
  dt_depth_map_t *map = tif ? _map_new(w, h) : NULL;
  if(map && !_read_rows(tif, FALSE, map->depth, w, h))
  {
    dt_print(DT_DEBUG_AI, "[depth] unreadable %s", path);
    dt_depth_map_free(map);
    map = NULL;
  }
  if(tif) TIFFClose(tif);
  if(!map)
  {
    g_free(path);
    return NULL;
  }
  map->full_width = m.full_width;
  map->full_height = m.full_height;
  map->f_px = m.f_px;
  map->f_px_model = m.f_px_model;
  map->hash = m.hash;
  map->seconds = m.seconds;
  g_strlcpy(map->model_id, m.model_id, sizeof(map->model_id));
  dt_print(DT_DEBUG_AI, "[depth] loaded %s", path);
  g_free(path);

  // the confidence only if it belongs to this depth; 1 everywhere otherwise
  path = g_strconcat(base, DEPTH_FILE_CONFIDENCE, NULL);
  _depth_meta_t mc;
  int cw = 0, ch = 0;
  tif = _read_open(path, TRUE, &mc, &cw, &ch);
  if(tif && cw == w && ch == h && mc.hash == m.hash && !strcmp(mc.model_id, m.model_id))
    map->has_confidence = _read_rows(tif, TRUE, map->confidence, w, h);
  else if(tif)
    dt_print(DT_DEBUG_AI, "[depth] %s belongs to another depth, ignored", path);
  if(tif) TIFFClose(tif);
  if(!map->has_confidence)
    for(size_t i = 0; i < (size_t)w * h; i++) map->confidence[i] = 1.0f;
  else
    dt_print(DT_DEBUG_AI, "[depth] loaded %s", path);
  g_free(path);
  return map;
}

dt_depth_map_t *dt_depth_cache_load(const dt_imgid_t imgid)
{
  char base[PATH_MAX] = { 0 };
  dt_depth_map_t *map = NULL;
  if(_sidecar_base(imgid, base, sizeof(base))) map = _load(base);
  if(!map && _cache_base(imgid, base, sizeof(base))) map = _load(base);
  return map;
}

void dt_depth_cache_remove(const dt_imgid_t imgid)
{
  char base[PATH_MAX] = { 0 };
  if(_sidecar_base(imgid, base, sizeof(base))) _unlink(base);
  if(_cache_base(imgid, base, sizeof(base))) _unlink(base);
}

static gboolean _has_depth(const char *base)
{
  gchar *depth = g_strconcat(base, DEPTH_FILE_DEPTH, NULL);
  const gboolean found = g_file_test(depth, G_FILE_TEST_IS_REGULAR);
  g_free(depth);
  return found;
}

// give the files of one base a second name. they are never written in place
// (_write_tiff() renames a new file over the old one), so a later save for
// one image does not reach the other
static gboolean _link(const char *from, const char *to)
{
#ifdef _WIN32
  return FALSE;
#else
  gchar *from_depth = g_strconcat(from, DEPTH_FILE_DEPTH, NULL);
  gchar *from_conf = g_strconcat(from, DEPTH_FILE_CONFIDENCE, NULL);
  gchar *to_depth = g_strconcat(to, DEPTH_FILE_DEPTH, NULL);
  gchar *to_conf = g_strconcat(to, DEPTH_FILE_CONFIDENCE, NULL);
  const gboolean ok = (link(from_conf, to_conf) == 0 || errno == ENOENT)
    && link(from_depth, to_depth) == 0;
  if(!ok) _unlink(to);
  g_free(from_depth);
  g_free(from_conf);
  g_free(to_depth);
  g_free(to_conf);
  return ok;
#endif
}

gboolean dt_depth_cache_copy(const dt_imgid_t from,
                             const dt_imgid_t to)
{
  if(from == to) return FALSE;
  char src[PATH_MAX] = { 0 }, dst[PATH_MAX] = { 0 };
  const gboolean sidecar = _sidecar_base(from, src, sizeof(src)) && _has_depth(src);
  if(!sidecar && !(_cache_base(from, src, sizeof(src)) && _has_depth(src))) return FALSE;

  // files left behind by a removed image of the same name
  dt_depth_cache_remove(to);

  const gboolean have_dst = sidecar
    ? _sidecar_base(to, dst, sizeof(dst))
    : _cache_base(to, dst, sizeof(dst));
  gboolean ok = have_dst && _link(src, dst);
  if(!ok)
  {
    // no hard links on this file system, or the folder is read-only
    dt_depth_map_t *map = dt_depth_cache_load(from);
    ok = dt_depth_cache_save(map, to);
    dt_depth_map_free(map);
  }
  if(ok)
    dt_print(DT_DEBUG_AI, "[depth] image %d: depth copied from image %d", to, from);
  else
    dt_print(DT_DEBUG_ALWAYS, "[depth] image %d: cannot copy the depth of image %d", to, from);
  return ok;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
