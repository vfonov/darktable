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

#include "common/ai/depth.h"
#include "develop/imageop.h"

/* the depth map of an image for the modules that use one, and the controls
 * they share to choose a model and estimate it.
 *
 * the depth is estimated once per image, on request, from the input of the
 * module (the whole image, rendered display-referred as the models expect)
 * and stored next to the image (src/common/ai/depth.h) with a hash of the
 * geometry modules before the module. modules with the same geometry
 * modules before them share it. */

// radius of the edge refinement at full strength, relative to the long side
#define DT_DEV_DEPTH_REFINE 0.004f

// a depth map shared by all pipes of an image, with reference counting:
// estimating a new depth replaces it while pipes may still use the old one
typedef struct dt_dev_depth_t
{
  dt_imgid_t imgid;
  dt_depth_map_t *map;
  int refs;
  gboolean dead;            // replaced: free when the last user releases it
  gboolean override;        // loaded from DT_DEPTHFOCUS_DEPTH (tests)
  float range_scale;        // depth scale the layer range belongs to
  float inv_near, inv_far;
} dt_dev_depth_t;

// the depth of an image, from memory or disk; NULL if none.
// release it with dt_dev_depth_release()
dt_dev_depth_t *dt_dev_depth_acquire(const dt_imgid_t imgid);
void dt_dev_depth_release(dt_dev_depth_t *e);

// the depth to render with. an export estimates a missing one if the
// preference asks for it, and logs a missing or out-of-date one
dt_dev_depth_t *dt_dev_depth_for_pipe(dt_iop_module_t *self,
                                      dt_dev_pixelpipe_iop_t *piece);

// inverse depth range of the image for a depth scale, without outliers;
// cached in the entry
void dt_dev_depth_range(dt_dev_depth_t *e,
                        const float depth_scale,
                        float *inv_near,
                        float *inv_far);

// z-depth on the buffer `roi` of the module input, aligned with the edges of
// `in` (RGBA). the refinement reaches 2 * edge_refine * DT_DEV_DEPTH_REFINE of
// the long side. FALSE if out of memory
gboolean dt_dev_depth_sample(const dt_dev_pixelpipe_iop_t *piece,
                             const dt_depth_map_t *map,
                             const float *in,
                             const dt_iop_roi_t *roi,
                             const float edge_refine,
                             float *depth);

// depth at normalized module coordinates (u, v). FALSE if there is none
gboolean dt_dev_depth_at(const dt_depth_map_t *map,
                         const float u,
                         const float v,
                         float *z);

// pointer position of a darkroom event to normalized module coordinates.
// FALSE outside the module's input
gboolean dt_dev_depth_screen_to_module(dt_iop_module_t *self,
                                       const float x,
                                       const float y,
                                       float *u,
                                       float *v);

// false colors from far (0) to near (1), display-referred
static inline void dt_dev_depth_ramp_color(const float t,
                                           float rgb[3])
{
  static const float ramp[5][3] = { { 0.40f, 0.20f, 0.60f }, { 0.16f, 0.47f, 0.93f }, { 0.11f, 0.86f, 0.46f },
                                    { 0.98f, 0.73f, 0.20f }, { 0.80f, 0.10f, 0.05f } };
  const float u = fminf(fmaxf(t, 0.0f), 1.0f) * 4.0f;
  const int i = MIN((int)u, 3);
  const float a = u - i;
  for(int c = 0; c < 3; c++) rgb[c] = ramp[i][c] * (1.0f - a) + ramp[i + 1][c] * a;
}

// position on the false color ramp: log depth between the far (0) and
// near (1) ends of the depth range, which spreads distant depths more than
// inverse depth does
static inline void dt_dev_depth_ramp_range(const float inv_near,
                                           const float inv_far,
                                           float *z_near,
                                           float *log_span)
{
  *z_near = 1.0f / fmaxf(inv_near, 1e-6f);
  const float z_far = 1.0f / fmaxf(inv_far, 1e-3f);
  *log_span = fmaxf(logf(z_far / *z_near), 1e-6f);
}

// distance legend of the false colors, in the image's top left corner; for
// gui_post_expose()
void dt_dev_depth_draw_legend(cairo_t *cr,
                              const float inv_near,
                              const float inv_far,
                              const float zoom_scale);

// model choice, estimate button and status of the depth; lives in the
// module's gui data
typedef struct dt_dev_depth_gui_t
{
  dt_iop_module_t *module;
  GtkWidget *model, *estimate, *status;
} dt_dev_depth_gui_t;

// append the controls to self->widget. when an estimation ends, the module
// gets a gui_update()
void dt_dev_depth_gui_init(dt_iop_module_t *self,
                           dt_dev_depth_gui_t *g);

// refresh the status text and the button
void dt_dev_depth_gui_update(dt_dev_depth_gui_t *g);

// list the installed depth models; models can be installed or removed in
// preferences while the module is open
void dt_dev_depth_gui_list_models(dt_dev_depth_gui_t *g);

// a multi-line label that wraps to the panel width
GtkWidget *dt_dev_depth_wrapping_label(void);

// free the depth maps in memory; may be called more than once
void dt_dev_depth_cleanup(void);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
