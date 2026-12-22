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

#pragma once

#include "ai/backend.h"
#include "common/darktable.h"
#include <glib.h>

/*
  metric depth estimation, AI task "depth".

  every depth model gives the same result (the "depth contract"):
  z-depth in metres (distance along the optical axis, not along the ray)
  on the depth grid, a confidence in (0, 1] on the same grid, and the
  pinhole focal length in grid pixels that the depth scale belongs to.

  the depth grid is the image downscaled so that its long side is at most
  DT_DEPTH_GRID_MAX. input is display-referred sRGB-encoded RGB in 0..1,
  as the models were trained on 8-bit JPEG-like images.

  supported model architectures (config.json "arch"):
    "depthpro"     Depth Pro (onnx-community/DepthPro-ONNX): pixel_values ->
                   predicted_depth, focallength_px
    "unidepth-v2"  UniDepth V2 dynamic-shape exports: image [, K] ->
                   depth, points, confidence, intrinsics, rays. a model
                   directory may hold the camera-conditioned graph as
                   attribute "camera_model" (file name), used when a focal
                   length is given
*/

#define DT_DEPTH_GRID_MAX 1536

typedef struct dt_depth_context_t dt_depth_context_t;

typedef struct dt_depth_map_t
{
  int width, height;          // depth grid size
  int full_width, full_height; // size of the image the grid covers
  float *depth;               // z-depth in metres, width x height
  float *confidence;          // (0, 1], width x height; 1 without has_confidence
  gboolean has_confidence;    // the model gave a confidence
  float f_px;                 // focal length (grid px) the depth scale belongs to
  float f_px_model;           // the model's own focal length estimate (grid px)
  dt_hash_t hash;             // caller's hash of the input at estimation time
  char model_id[128];
  double seconds;             // inference time
} dt_depth_map_t;

/* ids of the installed models of task "depth" (g_free them,
   g_list_free_full), UniDepth first and larger first: the head is the
   default model when the user chose none */
GList *dt_depth_models(void);

/* load the given model with the configured execution provider. NULL if
   no model id or loading failed */
dt_depth_context_t *dt_depth_load(dt_ai_environment_t *env,
                                  const char *model_id);
void dt_depth_free(dt_depth_context_t *ctx);
/* choose the CPU arena of model_id for the free system memory: ONNX
   Runtime's default arena, else none (slower), when the estimate
   (manifest "memory_mb") leaves DT_AI_MEMORY_MARGIN_MB free. sets it on
   env for the next dt_depth_load(). FALSE if neither fits; need_mb and
   free_mb (0 if unknown) are filled in either way */
gboolean dt_depth_plan_memory(dt_ai_environment_t *env,
                              const char *model_id,
                              double *need_mb,
                              double *free_mb);
const char *dt_depth_model_id(const dt_depth_context_t *ctx);

/* depth grid size for an image of full_w x full_h */
void dt_depth_grid_size(const int full_w,
                        const int full_h,
                        int *grid_w,
                        int *grid_h);

/* estimate depth of an sRGB-encoded image on the depth grid.
   rgb: grid_w x grid_h pixels with `channels` (3 or 4) floats each, 0..1.
   f_px_grid: known pinhole focal length in grid pixels (from EXIF), or 0
   to use the model's estimate. cancel: checked between stages, may be
   NULL. returns NULL on error or cancel */
dt_depth_map_t *dt_depth_estimate(dt_depth_context_t *ctx,
                                  const float *rgb,
                                  const int grid_w,
                                  const int grid_h,
                                  const int channels,
                                  const float f_px_grid,
                                  const gint *cancel);

void dt_depth_map_free(dt_depth_map_t *map);

/* on disk: next to the image as <image file>.depth.tif, a 32-bit float
   TIFF in metres, and <image file>.depth-confidence.tif when the model
   gave a confidence (named like the XMP sidecar, so duplicates get their
   own), or in the cache directory where the image's folder is not
   writable. Holds the last depth estimated for the image together with
   its hash: a stale depth is still returned, and the caller compares
   map->hash to decide */
gboolean dt_depth_cache_save(const dt_depth_map_t *map,
                             const dt_imgid_t imgid);
dt_depth_map_t *dt_depth_cache_load(const dt_imgid_t imgid);
void dt_depth_cache_remove(const dt_imgid_t imgid);
/* give the image `to` the stored depth of the image `from`, replacing its
   own. the files are shared through hard links where possible; a later save
   for either image leaves the other's depth alone. FALSE if `from` has no
   depth or it cannot be written */
gboolean dt_depth_cache_copy(const dt_imgid_t from,
                             const dt_imgid_t to);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
