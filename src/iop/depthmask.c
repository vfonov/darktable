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

/* depthmask: leaves the image unchanged and publishes a raster mask of a
 * distance range, from the depth map it shares with depthfocus
 * (src/develop/depth_map.h).
 *
 * a raster mask only reaches modules later in the pipe, and the depth map
 * needs the geometry modules before it, so the module sits right before
 * exposure. */

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/imagebuf.h"
#include "control/control.h"
#include "develop/depth_map.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/pixelpipe_hb.h"
#include "develop/tiling.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

#include <gtk/gtk.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

DT_MODULE_INTROSPECTION(1, dt_iop_depthmask_params_t)

#define FAR_MAX_M 1000.0f   // the maximum of "far" stands for infinity

typedef struct dt_iop_depthmask_params_t
{
  float near_m;        // $MIN: 0.0 $MAX: 1000.0 $DEFAULT: 0.0 $DESCRIPTION: "near distance"
  float near_fade;     // $MIN: 0.0 $MAX: 8.0 $DEFAULT: 1.0 $DESCRIPTION: "near fade"
  float far_m;         // $MIN: 0.0 $MAX: 1000.0 $DEFAULT: 3.0 $DESCRIPTION: "far distance"
  float far_fade;      // $MIN: 0.0 $MAX: 8.0 $DEFAULT: 1.0 $DESCRIPTION: "far fade"
  float edge_refine;   // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "edge refinement"
  float depth_scale;   // $MIN: 0.1 $MAX: 10.0 $DEFAULT: 1.0 $DESCRIPTION: "depth scale"
} dt_iop_depthmask_params_t;

typedef dt_iop_depthmask_params_t dt_iop_depthmask_data_t;

typedef struct dt_iop_depthmask_gui_data_t
{
  dt_dev_depth_gui_t depth;
} dt_iop_depthmask_gui_data_t;

const char *name()
{
  return _("depth mask");
}

const char *aliases()
{
  return _("distance|raster|foreground|background");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("make a raster mask of a distance range for other modules,\n"
                                  "using a depth map estimated by an AI model"),
                                _("corrective or creative"), _("linear, RGB, scene-referred"),
                                _("linear, RGB"), _("linear, RGB, scene-referred"));
}

int default_group()
{
  return IOP_GROUP_BASIC | IOP_GROUP_TECHNICAL;
}

int flags()
{
  // no tiling: a tile would store a mask of its own size
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_WRITE_RASTER;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

// 0 below, 1 above the distance `at`, over `fade` stops centered on it
static inline float _edge(const float z,
                          const float at,
                          const float fade)
{
  const float d = log2f(z / at);
  if(fade <= 0.0f) return d >= 0.0f ? 1.0f : 0.0f;
  const float t = CLAMPF(d / fade + 0.5f, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// opacity at z-depth z, in the units of near and far
static inline float _opacity(const dt_iop_depthmask_params_t *const p,
                             const float z)
{
  const float zp = fmaxf(z, 1e-6f);
  // not named near and far: windows headers define those as macros
  const float beyond = p->near_m > 0.0f ? _edge(zp, p->near_m, p->near_fade) : 1.0f;
  if(p->far_m >= FAR_MAX_M) return beyond;
  const float within = p->far_m > 0.0f ? 1.0f - _edge(zp, p->far_m, p->far_fade) : 0.0f;
  return beyond * within;
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *const roi_out,
                   dt_iop_roi_t *roi_in)
{
  // the edge refinement reads this far around a pixel
  const dt_iop_depthmask_data_t *const d = piece->data;
  const float longside = MAX(piece->buf_in.width, piece->buf_in.height) * roi_out->scale;
  const int m = d->edge_refine > 0.0f
    ? (int)ceilf(2.0f * d->edge_refine * DT_DEV_DEPTH_REFINE * longside) + 4
    : 0;
  const int fw = MAX(1, (int)(piece->buf_in.width * roi_out->scale + 0.5f));
  const int fh = MAX(1, (int)(piece->buf_in.height * roi_out->scale + 0.5f));
  const int x0 = MAX(roi_out->x - m, 0);
  const int y0 = MAX(roi_out->y - m, 0);

  *roi_in = *roi_out;
  roi_in->x = x0;
  roi_in->y = y0;
  roi_in->width = MAX(1, MIN(roi_out->x + roi_out->width + m, fw) - x0);
  roi_in->height = MAX(1, MIN(roi_out->y + roi_out->height + m, fh) - y0);
}

void distort_mask(dt_iop_module_t *self,
                  dt_dev_pixelpipe_iop_t *piece,
                  const float *const in,
                  float *const out,
                  const dt_iop_roi_t *const roi_in,
                  const dt_iop_roi_t *const roi_out)
{
  // modify_roi_in() only adds a margin
  dt_iop_copy_image_roi(out, in, 1, roi_in, roi_out);
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  // on the host, in 4-float buffers: input, output, depth and confidence, and
  // the 9 planes of the refinement; on the device only input and output
  tiling->factor = 5.0f;
  tiling->factor_cl = 2.0f;
  tiling->maxbuf = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
}

// the mask on roi_out, with the input as the guide of the edge refinement;
// NULL if the image has no depth map or memory runs out. free it with
// dt_free_align()
static float *_mask(dt_iop_module_t *self,
                    dt_dev_pixelpipe_iop_t *piece,
                    const float *const in,
                    const dt_iop_roi_t *const roi_in,
                    const dt_iop_roi_t *const roi_out)
{
  const dt_iop_depthmask_data_t *const d = piece->data;
  dt_dev_depth_t *e = dt_dev_depth_for_pipe(self, piece);
  if(!e) return NULL;

  const size_t n = (size_t)roi_in->width * roi_in->height;
  float *const depth = dt_alloc_align_float(n);
  float *mask = dt_alloc_align_float((size_t)roi_out->width * roi_out->height);
  if(depth && mask
     && dt_dev_depth_sample(piece, e->map, in, roi_in, d->edge_refine, depth))
  {
    const float scale = d->depth_scale;
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
      depth[k] = _opacity(d, depth[k] * scale);
    dt_iop_copy_image_roi(mask, depth, 1, roi_in, roi_out);
  }
  else
  {
    dt_print(DT_DEBUG_ALWAYS, "[depthmask] out of memory, no mask");
    dt_free_align(mask);
    mask = NULL;
  }
  dt_free_align(depth);
  dt_dev_depth_release(e);
  return mask;
}

static void _publish(dt_dev_pixelpipe_iop_t *piece,
                     float *mask,
                     const dt_iop_roi_t *const roi_in,
                     const dt_iop_roi_t *const roi_out)
{
  if(mask)
    dt_iop_piece_set_raster(piece, mask, roi_in, roi_out);
  else
    dt_iop_piece_clear_raster(piece, NULL);
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in, roi_out))
    return;

  dt_iop_copy_image_roi(ovoid, ivoid, 4, roi_in, roi_out);

  const gboolean stored = dt_iop_is_raster_mask_stored(piece, BLEND_RASTER_ID);
  _publish(piece, stored ? _mask(self, piece, ivoid, roi_in, roi_out) : NULL, roi_in, roi_out);
}

#ifdef HAVE_OPENCL
int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const int devid = piece->pipe->devid;
  const size_t origin[] = { roi_out->x - roi_in->x, roi_out->y - roi_in->y, 0 };
  const size_t region[] = { roi_out->width, roi_out->height, 1 };
  cl_int err = dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, origin, CLIMG_ORIGIN, region);
  if(err != CL_SUCCESS) return err;

  // masks live on the host, so the depth is sampled there too
  float *mask = NULL;
  if(dt_iop_is_raster_mask_stored(piece, BLEND_RASTER_ID))
  {
    float *const in = dt_alloc_align_float((size_t)4 * roi_in->width * roi_in->height);
    err = in ? dt_opencl_copy_image_to_host(devid, in, dev_in, roi_in->width, roi_in->height,
                                            sizeof(float) * 4)
             : DT_OPENCL_SYSMEM_ALLOCATION;
    if(err == CL_SUCCESS) mask = _mask(self, piece, in, roi_in, roi_out);
    dt_free_align(in);
  }
  _publish(piece, mask, roi_in, roi_out);
  return err;
}
#endif

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_dev_depth_cleanup();
}

/* ---- GUI ---------------------------------------------------------------- */

void gui_update(dt_iop_module_t *self)
{
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  dt_dev_depth_gui_list_models(&g->depth);
  dt_dev_depth_gui_update(&g->depth);
}

static void _history_changed(gpointer instance, dt_iop_module_t *self)
{
  // an upstream geometry change makes the depth out of date
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  if(g) dt_dev_depth_gui_update(&g->depth);
}

void gui_focus(dt_iop_module_t *self, gboolean in)
{
  if(in) gui_update(self);
}

static GtkWidget *_distance_slider(dt_iop_module_t *self,
                                   const char *param,
                                   const char *tooltip)
{
  GtkWidget *slider = dt_bauhaus_slider_from_params(self, param);
  dt_bauhaus_slider_set_log_curve(slider);
  dt_bauhaus_slider_set_digits(slider, 2);
  dt_bauhaus_slider_set_format(slider, " m");
  gtk_widget_set_tooltip_text(slider, tooltip);
  return slider;
}

static GtkWidget *_fade_slider(dt_iop_module_t *self,
                               const char *param)
{
  GtkWidget *slider = dt_bauhaus_slider_from_params(self, param);
  dt_bauhaus_slider_set_soft_range(slider, 0.0f, 4.0f);
  dt_bauhaus_slider_set_digits(slider, 2);
  dt_bauhaus_slider_set_format(slider, _(" EV"));
  gtk_widget_set_tooltip_text(slider, _("width of the transition, centered on the distance.\n"
                                        "1 EV is a factor of two in distance"));
  return slider;
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_depthmask_gui_data_t *g = IOP_GUI_ALLOC(depthmask);
  self->widget = dt_gui_vbox();

  dt_dev_depth_gui_init(self, &g->depth);

  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "distance range")));
  _distance_slider(self, "near_m", _("the mask starts at this distance;\n0: no near limit"));
  _fade_slider(self, "near_fade");
  _distance_slider(self, "far_m", _("the mask ends at this distance;\nthe maximum stands for infinity"));
  _fade_slider(self, "far_fade");

  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "depth")));
  GtkWidget *slider = dt_bauhaus_slider_from_params(self, "edge_refine");
  dt_bauhaus_slider_set_format(slider, "%");
  dt_bauhaus_slider_set_factor(slider, 100.0f);
  gtk_widget_set_tooltip_text(slider, _("align the depth with the image edges (guided filter);\n"
                                        "0: the model's depth as is"));
  slider = dt_bauhaus_slider_from_params(self, "depth_scale");
  dt_bauhaus_slider_set_log_curve(slider);
  dt_bauhaus_slider_set_soft_range(slider, 0.25f, 4.0f);
  dt_bauhaus_slider_set_digits(slider, 2);
  gtk_widget_set_tooltip_text(slider, _("multiply the estimated distances: corrects the model's scale"));

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_HISTORY_CHANGE, _history_changed);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
