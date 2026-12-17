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
#include <glib/gstdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

static const float _imagenet_mean[3] = { 0.485f, 0.456f, 0.406f };
static const float _imagenet_std[3] = { 0.229f, 0.224f, 0.225f };

char *dt_depth_active_model(void)
{
  char *id = dt_ai_models_get_active_for_task(TASK_KEY);
  if(id && id[0]) return id;
  g_free(id);
  // no depth model is in the download registry, so none is ever "default"
  // and the fallback above never applies: like a .dtmodel install
  // (_activate_if_unset in ai_models.c), activate the first installed one
  const int count = dt_ai_models_get_count();
  for(int i = 0; i < count && !id; i++)
  {
    dt_ai_model_t *m = dt_ai_models_get_by_index(i);
    if(m && m->task && !strcmp(m->task, TASK_KEY) && m->status == DT_AI_MODEL_DOWNLOADED)
      id = g_strdup(m->id);
    dt_ai_model_free(m);
  }
  if(id)
  {
    dt_print(DT_DEBUG_AI, "[depth] no active model for task '%s', activating '%s'", TASK_KEY, id);
    dt_ai_models_set_active_for_task(TASK_KEY, id);
  }
  return id;
}

dt_depth_context_t *dt_depth_load(dt_ai_environment_t *env,
                                  const char *model_id)
{
  if(!env) return NULL;
  char *id = model_id ? g_strdup(model_id) : dt_depth_active_model();
  if(!id || !id[0])
  {
    dt_print(DT_DEBUG_AI, "[depth] no active model for task '%s'", TASK_KEY);
    g_free(id);
    return NULL;
  }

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

/* on disk: next to the image, named like its XMP sidecar with .depth for
   .xmp (DSCF5299.RAF.depth, a duplicate DSCF5299_01.RAF.depth), so the
   depth stays with the photo. Where that folder is not writable it goes
   to the cache directory as the object mask's (segmentation.c): one
   directory per library, one file per image */

#define DEPTH_CACHE_MAGIC 0x50444644  // "DFDP"
#define DEPTH_CACHE_VERSION 1
#define DEPTH_CACHE_SUBDIR "depthfocus"

static gboolean _sidecar_path(const dt_imgid_t imgid, char *out, const size_t size)
{
  gboolean from_cache = FALSE;
  char path[PATH_MAX] = { 0 };
  dt_image_full_path(imgid, path, sizeof(path), &from_cache);
  if(!path[0]) return FALSE;
  dt_image_path_append_version(imgid, path, sizeof(path));
  return snprintf(out, size, "%s.depth", path) < (int)size;
}

static gboolean _cache_path(const dt_imgid_t imgid, char *out, const size_t size)
{
  const gchar *dbpath = darktable.db ? dt_database_get_path(darktable.db) : NULL;
  if(!dbpath || !strcmp(dbpath, ":memory:")) return FALSE;

  char cachedir[PATH_MAX] = { 0 };
  dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
  gchar *abspath = g_realpath(dbpath);
  if(!abspath) abspath = g_strdup(dbpath);
  gchar *hash = g_compute_checksum_for_string(G_CHECKSUM_SHA1, abspath, -1);
  snprintf(out, size, "%s/%s-%s.d/%d.depth", cachedir, DEPTH_CACHE_SUBDIR, hash, imgid);
  g_free(hash);
  g_free(abspath);
  return TRUE;
}

static gboolean _save(const dt_depth_map_t *map, const char *path, const gboolean mkdir)
{
  if(mkdir)
  {
    gchar *dir = g_path_get_dirname(path);
    g_mkdir_with_parents(dir, 0755);
    g_free(dir);
  }

  // write to a temporary file and rename, so a reader never sees half a file
  gchar *tmp = g_strdup_printf("%s.tmp", path);
  FILE *f = g_fopen(tmp, "wb");
  if(!f)
  {
    g_free(tmp);
    return FALSE;
  }
  const uint32_t magic = DEPTH_CACHE_MAGIC, version = DEPTH_CACHE_VERSION;
  const int32_t dims[4] = { map->width, map->height, map->full_width, map->full_height };
  const float focal[2] = { map->f_px, map->f_px_model };
  const size_t n = (size_t)map->width * map->height;
  gboolean ok = fwrite(&magic, 4, 1, f) == 1
    && fwrite(&version, 4, 1, f) == 1
    && fwrite(&map->hash, sizeof(dt_hash_t), 1, f) == 1
    && fwrite(map->model_id, sizeof(map->model_id), 1, f) == 1
    && fwrite(dims, sizeof(dims), 1, f) == 1
    && fwrite(focal, sizeof(focal), 1, f) == 1
    && fwrite(&map->seconds, sizeof(double), 1, f) == 1
    && fwrite(map->depth, sizeof(float), n, f) == n
    && fwrite(map->confidence, sizeof(float), n, f) == n;
  ok = (fclose(f) == 0) && ok;
  if(ok) ok = g_rename(tmp, path) == 0;
  if(!ok) g_unlink(tmp);
  g_free(tmp);
  dt_print(DT_DEBUG_AI, "[depth] %s %s", ok ? "saved" : "write failed", path);
  return ok;
}

gboolean dt_depth_cache_save(const dt_depth_map_t *map,
                             const dt_imgid_t imgid)
{
  if(!map) return FALSE;
  char side[PATH_MAX] = { 0 }, cache[PATH_MAX] = { 0 };
  const gboolean have_cache = _cache_path(imgid, cache, sizeof(cache));
  if(_sidecar_path(imgid, side, sizeof(side)) && _save(map, side, FALSE))
  {
    // an older copy in the cache would only be found if the sidecar went
    if(have_cache) g_unlink(cache);
    return TRUE;
  }
  return have_cache && _save(map, cache, TRUE);
}

static dt_depth_map_t *_load(const char *path)
{
  FILE *f = g_fopen(path, "rb");
  if(!f) return NULL;

  uint32_t magic = 0, version = 0;
  dt_hash_t hash = 0;
  char model_id[128] = { 0 };
  int32_t dims[4] = { 0 };
  float focal[2] = { 0 };
  double seconds = 0.0;
  gboolean ok = fread(&magic, 4, 1, f) == 1 && magic == DEPTH_CACHE_MAGIC
    && fread(&version, 4, 1, f) == 1 && version == DEPTH_CACHE_VERSION
    && fread(&hash, sizeof(dt_hash_t), 1, f) == 1
    && fread(model_id, sizeof(model_id), 1, f) == 1
    && fread(dims, sizeof(dims), 1, f) == 1
    && fread(focal, sizeof(focal), 1, f) == 1
    && fread(&seconds, sizeof(double), 1, f) == 1
    && dims[0] > 0 && dims[1] > 0 && dims[0] <= 4 * DT_DEPTH_GRID_MAX
    && dims[1] <= 4 * DT_DEPTH_GRID_MAX && dims[2] > 0 && dims[3] > 0;
  dt_depth_map_t *map = ok ? _map_new(dims[0], dims[1]) : NULL;
  if(map)
  {
    const size_t n = (size_t)dims[0] * dims[1];
    ok = fread(map->depth, sizeof(float), n, f) == n
      && fread(map->confidence, sizeof(float), n, f) == n;
    map->full_width = dims[2];
    map->full_height = dims[3];
    map->f_px = focal[0];
    map->f_px_model = focal[1];
    map->hash = hash;
    map->seconds = seconds;
    model_id[sizeof(model_id) - 1] = '\0';
    g_strlcpy(map->model_id, model_id, sizeof(map->model_id));
    if(!ok)
    {
      dt_depth_map_free(map);
      map = NULL;
    }
  }
  fclose(f);
  dt_print(DT_DEBUG_AI, "[depth] %s %s", map ? "loaded" : "unreadable", path);
  return map;
}

dt_depth_map_t *dt_depth_cache_load(const dt_imgid_t imgid)
{
  char path[PATH_MAX] = { 0 };
  dt_depth_map_t *map = NULL;
  if(_sidecar_path(imgid, path, sizeof(path))) map = _load(path);
  if(!map && _cache_path(imgid, path, sizeof(path))) map = _load(path);
  return map;
}

void dt_depth_cache_remove(const dt_imgid_t imgid)
{
  char path[PATH_MAX] = { 0 };
  if(_sidecar_path(imgid, path, sizeof(path))) g_unlink(path);
  if(_cache_path(imgid, path, sizeof(path))) g_unlink(path);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
