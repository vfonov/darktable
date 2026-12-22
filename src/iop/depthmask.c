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

typedef enum _view_t
{
  _VIEW_IMAGE = 0,
  _VIEW_DEPTH = 1,
  _VIEW_MASK = 2
} _view_t;

typedef enum _pick_t
{
  _PICK_NONE = 0,
  _PICK_NEAR = 1,
  _PICK_FAR = 2
} _pick_t;

typedef struct dt_iop_depthmask_gui_data_t
{
  dt_dev_depth_gui_t depth;
  GtkWidget *near_m, *far_m;
  GtkWidget *pick_near, *pick_far;
  GtkWidget *view[3];       // one toggle button per _view_t
  _view_t view_mode;        // read by process() of the full pipe
  _pick_t pick;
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

// scaled z-depth on roi_in, with the input as the guide of the edge
// refinement, and the inverse depth range of the image; NULL if the image has
// no depth map or memory runs out. free it with dt_free_align()
static float *_depth(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const float *const in,
                     const dt_iop_roi_t *const roi_in,
                     float *inv_near,
                     float *inv_far)
{
  const dt_iop_depthmask_data_t *const d = piece->data;
  dt_dev_depth_t *e = dt_dev_depth_for_pipe(self, piece);
  if(!e) return NULL;

  const size_t n = (size_t)roi_in->width * roi_in->height;
  float *depth = dt_alloc_align_float(n);
  if(depth && dt_dev_depth_sample(piece, e->map, in, roi_in, d->edge_refine, depth))
  {
    const float scale = d->depth_scale;
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
      depth[k] *= scale;
    dt_dev_depth_range(e, scale, inv_near, inv_far);
  }
  else
  {
    dt_print(DT_DEBUG_ALWAYS, "[depthmask] out of memory, no mask");
    dt_free_align(depth);
    depth = NULL;
  }
  dt_dev_depth_release(e);
  return depth;
}

// the mask on roi_out from the depth on roi_in, which it overwrites
static float *_mask(const dt_iop_depthmask_data_t *const d,
                    float *const depth,
                    const dt_iop_roi_t *const roi_in,
                    const dt_iop_roi_t *const roi_out)
{
  float *const mask = dt_alloc_align_float((size_t)roi_out->width * roi_out->height);
  if(!mask)
  {
    dt_print(DT_DEBUG_ALWAYS, "[depthmask] out of memory, no mask");
    return NULL;
  }
  const size_t n = (size_t)roi_in->width * roi_in->height;
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
    depth[k] = _opacity(d, depth[k]);
  dt_iop_copy_image_roi(mask, depth, 1, roi_in, roi_out);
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

// the view chosen in the module, for the main darkroom image only
static _view_t _view(dt_iop_module_t *self,
                     const dt_dev_pixelpipe_t *pipe)
{
  _view_t view = _VIEW_IMAGE;
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  if(g && self->dev->gui_attached && dt_pipe_is_full(pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    view = g->view_mode;
    dt_iop_gui_leave_critical_section(self);
  }
  return view;
}

// the pass-through display skips the later modules and shows the values as
// they are, so the views paint display-referred colors
static void _paint_depth(const float *const restrict depth,
                         const float inv_near,
                         const float inv_far,
                         const dt_iop_roi_t *const roi_in,
                         const dt_iop_roi_t *const roi_out,
                         float *const restrict out)
{
  float z_near, log_span;
  dt_dev_depth_ramp_range(inv_near, inv_far, &z_near, &log_span);
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  DT_OMP_FOR(collapse(2))
  for(int y = 0; y < roi_out->height; y++)
    for(int x = 0; x < roi_out->width; x++)
    {
      const float z = depth[(size_t)(y + oy) * roi_in->width + x + ox];
      dt_dev_depth_ramp_color(1.0f - logf(fmaxf(z, 1e-6f) / z_near) / log_span,
                              out + 4 * ((size_t)y * roi_out->width + x));
    }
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

  const _view_t view = _view(self, piece->pipe);
  const gboolean stored = dt_iop_is_raster_mask_stored(piece, BLEND_RASTER_ID);
  float inv_near, inv_far;
  float *depth = stored || view != _VIEW_IMAGE
    ? _depth(self, piece, ivoid, roi_in, &inv_near, &inv_far)
    : NULL;
  if(depth && view == _VIEW_DEPTH)
  {
    _paint_depth(depth, inv_near, inv_far, roi_in, roi_out, ovoid);
    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;
  }

  float *mask = depth && (stored || view == _VIEW_MASK) ? _mask(piece->data, depth, roi_in, roi_out) : NULL;
  dt_free_align(depth);
  if(mask && view == _VIEW_MASK)
  {
    float *const out = ovoid;
    const size_t n = (size_t)roi_out->width * roi_out->height;
    DT_OMP_FOR()
    for(size_t k = 0; k < n; k++)
      for(int c = 0; c < 3; c++) out[4 * k + c] = mask[k];
    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;
  }
  if(!stored)
  {
    dt_free_align(mask);
    mask = NULL;
  }
  _publish(piece, mask, roi_in, roi_out);
}

#ifdef HAVE_OPENCL
int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  // the views are painted by process()
  if(_view(self, piece->pipe) != _VIEW_IMAGE) return DT_OPENCL_PROCESS_CL;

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
    float inv_near, inv_far;
    float *depth = err == CL_SUCCESS ? _depth(self, piece, in, roi_in, &inv_near, &inv_far) : NULL;
    if(depth) mask = _mask(piece->data, depth, roi_in, roi_out);
    dt_free_align(depth);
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

static void _set_pick(dt_iop_module_t *self,
                      const _pick_t pick)
{
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  g->pick = pick;
  ++darktable.gui->reset;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->pick_near), pick == _PICK_NEAR);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->pick_far), pick == _PICK_FAR);
  --darktable.gui->reset;
  if(pick != _PICK_NONE) dt_iop_request_focus(self);
  dt_control_change_cursor(pick != _PICK_NONE ? "crosshair" : "default");
}

static void _pick_toggled(GtkToggleButton *button, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  const _pick_t which = GTK_WIDGET(button) == g->pick_near ? _PICK_NEAR : _PICK_FAR;
  _set_pick(self, gtk_toggle_button_get_active(button) ? which : _PICK_NONE);
}

// the view buttons act as radio buttons: exactly one stays pressed
static void _view_toggled(GtkToggleButton *button, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  _view_t view = _VIEW_IMAGE;
  for(int k = 0; k < 3; k++)
    if(GTK_WIDGET(button) == g->view[k]) view = (_view_t)k;
  ++darktable.gui->reset;
  for(int k = 0; k < 3; k++)
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->view[k]), k == view);
  --darktable.gui->reset;
  if(view == g->view_mode) return;
  dt_iop_gui_enter_critical_section(self);
  g->view_mode = view;
  dt_iop_gui_leave_critical_section(self);
  dt_iop_refresh_center(self);
}

int button_pressed(dt_iop_module_t *self,
                   const float x,
                   const float y,
                   const double pressure,
                   const int which,
                   const int type,
                   const uint32_t state,
                   const float zoom_scale)
{
  dt_iop_depthmask_gui_data_t *g = self->gui_data;
  if(!g || g->pick == _PICK_NONE) return 0;
  if(which == GDK_BUTTON_SECONDARY)
  {
    _set_pick(self, _PICK_NONE);
    return 1;
  }
  float u, v;
  if(which != GDK_BUTTON_PRIMARY || type == GDK_2BUTTON_PRESS
     || !dt_dev_depth_screen_to_module(self, x, y, &u, &v))
    return 1;

  dt_dev_depth_t *e = dt_dev_depth_acquire(self->dev->image_storage.id);
  if(!e)
  {
    dt_control_log(_("depth mask: estimate the depth first"));
    _set_pick(self, _PICK_NONE);
    return 1;
  }
  float z;
  const gboolean ok = dt_dev_depth_at(e->map, u, v, &z);
  dt_dev_depth_release(e);
  if(!ok)
  {
    dt_control_log(_("depth mask: no depth at this point"));
    return 1;
  }

  // the slider callback stores the value and adds the history item
  const dt_iop_depthmask_params_t *p = self->params;
  dt_bauhaus_slider_set(g->pick == _PICK_NEAR ? g->near_m : g->far_m, z * p->depth_scale);
  return 1;   // stay in the mode for further clicks
}

void gui_post_expose(dt_iop_module_t *self,
                     cairo_t *cr,
                     const float wd,
                     const float ht,
                     const float pzx,
                     const float pzy,
                     const float zoom_scale)
{
  const dt_iop_depthmask_gui_data_t *g = self->gui_data;
  if(!g || g->view_mode != _VIEW_DEPTH) return;
  const dt_iop_depthmask_params_t *p = self->params;
  dt_dev_depth_t *e = dt_dev_depth_acquire(self->dev->image_storage.id);
  if(!e) return;
  float inv_near, inv_far;
  dt_dev_depth_range(e, p->depth_scale, &inv_near, &inv_far);
  dt_dev_depth_release(e);
  dt_dev_depth_draw_legend(cr, inv_near, inv_far, zoom_scale);
}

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
  const dt_iop_depthmask_gui_data_t *g = self->gui_data;
  if(!in && g->pick != _PICK_NONE) _set_pick(self, _PICK_NONE);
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

  static const char *view_labels[3] = { N_("image"), N_("depth map"), N_("mask") };
  static const char *view_tooltips[3]
      = { N_("the image, which this module leaves unchanged"),
          N_("the depth as false colors, with a distance legend on the image"),
          N_("the mask that other modules can use: white is full effect") };
  GtkWidget *views = dt_gui_hbox();
  for(int k = 0; k < 3; k++)
  {
    g->view[k] = gtk_toggle_button_new_with_label(_(view_labels[k]));
    gtk_widget_set_tooltip_text(g->view[k], _(view_tooltips[k]));
    gtk_widget_set_hexpand(g->view[k], TRUE);
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->view[k]), k == _VIEW_IMAGE);
    g_signal_connect(G_OBJECT(g->view[k]), "toggled", G_CALLBACK(_view_toggled), self);
    dt_gui_box_add(views, g->view[k]);
  }
  dt_gui_box_add(self->widget, views);

  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "distance range")));
  g->near_m = _distance_slider(self, "near_m", _("the mask starts at this distance;\n0: no near limit"));
  _fade_slider(self, "near_fade");
  g->far_m = _distance_slider(self, "far_m", _("the mask ends at this distance;\nthe maximum stands for infinity"));
  _fade_slider(self, "far_fade");

  GtkWidget *picks = dt_gui_hbox();
  g->pick_near = gtk_toggle_button_new_with_label(_("pick near"));
  gtk_widget_set_tooltip_text(g->pick_near, _("click on the image to start the mask at the distance there;\n"
                                              "right-click to stop"));
  g->pick_far = gtk_toggle_button_new_with_label(_("pick far"));
  gtk_widget_set_tooltip_text(g->pick_far, _("click on the image to end the mask at the distance there;\n"
                                             "right-click to stop"));
  gtk_widget_set_hexpand(g->pick_near, TRUE);
  gtk_widget_set_hexpand(g->pick_far, TRUE);
  g_signal_connect(G_OBJECT(g->pick_near), "toggled", G_CALLBACK(_pick_toggled), self);
  g_signal_connect(G_OBJECT(g->pick_far), "toggled", G_CALLBACK(_pick_toggled), self);
  dt_gui_box_add(picks, g->pick_near, g->pick_far);
  dt_gui_box_add(self->widget, picks);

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
