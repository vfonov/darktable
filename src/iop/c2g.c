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

/* c2g: color-to-gray conversion with three methods for comparison:
 *  - STRESS (Kolås, Farup, Rizzi 2011), a port of gegl:c2g
 *  - global linear mixing: Lu, Xu, Jia 2012 (rtcpd) or GcsDecolor2
 *  - gradient domain: Farup, Pedersen, Alsam 2018
 * The algorithms live in c2g_core.h, shared with tools/c2g/c2g_cli.
 * Output: gray in R, G and B, alpha untouched. strength blends the
 * luminance Y of the working profile (0) with the method's result (1). */

#include "bauhaus/bauhaus.h"
#include "common/gaussian.h"
#include "common/imagebuf.h"
#include "common/iop_profile.h"
#include "common/math.h"
#include "common/opencl.h"
#include "control/control.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

#include "iop/c2g_core.h"
#include "iop/c2g_cl_gradient.h"

#include <gtk/gtk.h>
#include <stdlib.h>
#include <string.h>

DT_MODULE_INTROSPECTION(3, dt_iop_c2g_params_t)

typedef enum dt_iop_c2g_method_t
{
  C2G_STRESS = 0,       // $DESCRIPTION: "STRESS (local)"
  C2G_GLOBAL_RTCPD = 1, // $DESCRIPTION: "global (Lu/Xu/Jia)"
  C2G_GLOBAL_GCS = 2,   // $DESCRIPTION: "global (GcsDecolor)"
  C2G_GRADIENT = 3,     // $DESCRIPTION: "gradient (Farup)"
  C2G_STRESS_AD = 4,    // $DESCRIPTION: "STRESS-AD (anisotropic diffusion)"
} dt_iop_c2g_method_t;

typedef enum dt_iop_c2g_encoding_t
{
  DT_C2G_ENCODING_LINEAR = 0,     // $DESCRIPTION: "linear"
  DT_C2G_ENCODING_PERCEPTUAL = 1, // $DESCRIPTION: "perceptual"
} dt_iop_c2g_encoding_t;

typedef enum dt_iop_c2g_metric_t
{
  DT_C2G_METRIC_LAB = 0,   // $DESCRIPTION: "CIELAB"
  DT_C2G_METRIC_DIN99 = 1, // $DESCRIPTION: "DIN99"
} dt_iop_c2g_metric_t;

typedef enum dt_iop_c2g_magnitude_t
{
  DT_C2G_MAGNITUDE_LAMBDA1 = 0, // $DESCRIPTION: "sqrt(λ+)"
  DT_C2G_MAGNITUDE_DIFF = 1,    // $DESCRIPTION: "sqrt(λ+ - λ-)"
} dt_iop_c2g_magnitude_t;

typedef enum dt_iop_c2g_diffusion_t
{
  DT_C2G_DIFFUSION_ANISOTROPIC = 0, // $DESCRIPTION: "anisotropic"
  DT_C2G_DIFFUSION_ISOTROPIC = 1,   // $DESCRIPTION: "isotropic"
} dt_iop_c2g_diffusion_t;

/* Packed: every field is 4 bytes, no padding. tools/c2g/xmp.py writes this
 * layout into XMP history entries; keep both in the same order. */
typedef struct dt_iop_c2g_params_t
{
  dt_iop_c2g_method_t method;     // $DEFAULT: C2G_GLOBAL_RTCPD $DESCRIPTION: "method"
  float strength;                 // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "strength"
  dt_iop_c2g_encoding_t encoding; // $DEFAULT: DT_C2G_ENCODING_PERCEPTUAL $DESCRIPTION: "encoding"
  float radius;                   // $MIN: 2.0 $MAX: 3000.0 $DEFAULT: 300.0 $DESCRIPTION: "radius"
  int samples;                    // $MIN: 1 $MAX: 20 $DEFAULT: 4 $DESCRIPTION: "samples"
  int iterations;                 // $MIN: 1 $MAX: 50 $DEFAULT: 10 $DESCRIPTION: "iterations"
  gboolean enhance_shadows;       // $DEFAULT: FALSE $DESCRIPTION: "enhance shadows"
  float weights[3];               // $MIN: -1.0 $MAX: 2.0 $DEFAULT: 0.333333 $DESCRIPTION: "weight"
  float grad_strength;            // $MIN: 0.0 $MAX: 2.0 $DEFAULT: 1.0 $DESCRIPTION: "gradient strength"
  float grad_sigma;               // $MIN: 0.0 $MAX: 20.0 $DEFAULT: 2.0 $DESCRIPTION: "smoothing"
  int grad_iterations;            // $MIN: 1 $MAX: 20 $DEFAULT: 4 $DESCRIPTION: "time steps"
  float grad_radius;              // $MIN: 0.0 $MAX: 2000.0 $DEFAULT: 100.0 $DESCRIPTION: "diffusion radius"
  dt_iop_c2g_metric_t grad_metric;       // $DEFAULT: DT_C2G_METRIC_DIN99 $DESCRIPTION: "color metric"
  dt_iop_c2g_magnitude_t grad_magnitude; // $DEFAULT: DT_C2G_MAGNITUDE_LAMBDA1 $DESCRIPTION: "gradient magnitude"
  dt_iop_c2g_diffusion_t grad_diffusion; // $DEFAULT: DT_C2G_DIFFUSION_ANISOTROPIC $DESCRIPTION: "diffusion"
  // version 2: STRESS-AD; radius, enhance_shadows and encoding are shared with STRESS
  float stread_attachment;        // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 2.0 $DESCRIPTION: "attachment"
  int stread_steps;               // $MIN: 1 $MAX: 20 $DEFAULT: 4 $DESCRIPTION: "time steps"
  float stread_sigma;             // $MIN: 0.0 $MAX: 20.0 $DEFAULT: 0.0 $DESCRIPTION: "smoothing"
  // version 3: STRESS and STRESS-AD
  gboolean preserve_brightness;   // $DEFAULT: FALSE $DESCRIPTION: "preserve brightness"
  float brightness_radius;        // $MIN: 1.0 $MAX: 3000.0 $DEFAULT: 150.0 $DESCRIPTION: "brightness radius"
} dt_iop_c2g_params_t;

typedef dt_iop_c2g_params_t dt_iop_c2g_data_t;

// floor of the low-passed gray in the brightness ratio; matches data/kernels/c2g.cl
#define C2G_BRIGHTNESS_EPS 1e-6f

typedef struct dt_iop_c2g_global_data_t
{
  int kernel_global, kernel_encode, kernel_stress, kernel_bright_pairs, kernel_bright_out;
  int kernel_grad[C2G_K_COUNT]; // gradient method, see c2g_cl_gradient.h
  float *lut_cos, *lut_sin; // STRESS golden-angle tables (host copy)
} dt_iop_c2g_global_data_t;

typedef enum dt_iop_c2g_estimate_state_t
{
  C2G_ESTIMATE_IDLE = 0,
  C2G_ESTIMATE_REQUESTED = 1, // button pressed, wait for the preview pipe
  C2G_ESTIMATE_DONE = 2,      // preview pipe has written est_weights
  C2G_ESTIMATE_RUNNING = -1,
} dt_iop_c2g_estimate_state_t;

typedef struct dt_iop_c2g_gui_data_t
{
  GtkWidget *method, *encoding;
  GtkWidget *preserve_brightness, *brightness_radius;
  GtkWidget *box_envelope, *box_stress, *box_stread, *box_global, *box_gradient;
  GtkWidget *weights[3];
  GtkWidget *estimate;
  dt_iop_c2g_estimate_state_t estimate_state; // under gui lock
  float est_weights[3];                       // under gui lock
} dt_iop_c2g_gui_data_t;

const char *name()
{
  return _("color to gray");
}

const char *aliases()
{
  return _("c2g|decolorize|black and white|grayscale|monochrome");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("convert color to gray while keeping color contrast\n"
                                  "STRESS, STRESS-AD, global mixing (Lu/Xu/Jia,\n"
                                  "GcsDecolor) or gradient-domain diffusion (Farup 2018)"),
                                _("creative"), _("linear, RGB, scene-referred"),
                                _("non-linear, RGB"), _("linear, RGB, gray"));
}

int default_group()
{
  return IOP_GROUP_COLOR | IOP_GROUP_EFFECTS;
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_ALLOW_TILING;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

static inline gboolean _is_global(const dt_iop_c2g_method_t m)
{
  return m == C2G_GLOBAL_RTCPD || m == C2G_GLOBAL_GCS;
}

/* methods that solve a diffusion over the whole image (not tiled) */
static inline gboolean _is_whole_image(const dt_iop_c2g_method_t m)
{
  return m == C2G_GRADIENT || m == C2G_STRESS_AD;
}

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  typedef struct dt_iop_c2g_params_v3_t
  {
    int method;
    float strength;
    int encoding;
    float radius;
    int samples, iterations;
    int enhance_shadows;
    float weights[3];
    float grad_strength, grad_sigma;
    int grad_iterations;
    float grad_radius;
    int grad_metric, grad_magnitude, grad_diffusion;
    float stread_attachment;
    int stread_steps;
    float stread_sigma;
    int preserve_brightness;
    float brightness_radius;
  } dt_iop_c2g_params_v3_t;

  // version 1 is version 3 without the STRESS-AD and brightness fields,
  // version 2 is version 3 without the brightness fields
  if(old_version == 1 || old_version == 2)
  {
    const size_t old_size = old_version == 1 ? offsetof(dt_iop_c2g_params_v3_t, stread_attachment)
                                             : offsetof(dt_iop_c2g_params_v3_t, preserve_brightness);
    dt_iop_c2g_params_v3_t *n = calloc(1, sizeof(dt_iop_c2g_params_v3_t));
    if(!n) return 1;
    memcpy(n, old_params, old_size);
    if(old_version == 1)
    {
      n->stread_attachment = 2.0f;
      n->stread_steps = 4;
      n->stread_sigma = 0.0f;
    }
    n->preserve_brightness = FALSE;
    n->brightness_radius = 150.0f;
    *new_params = n;
    *new_params_size = sizeof(dt_iop_c2g_params_v3_t);
    *new_version = 3;
    return 0;
  }
  return 1;
}

/* buffer pixels per full-resolution pixel of the module input */
static inline float _buffer_scale(const dt_dev_pixelpipe_iop_t *piece, const dt_iop_roi_t *roi)
{
  return roi->scale / piece->iscale;
}

static void _work_matrix(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, float m[3][3])
{
  const dt_iop_order_iccprofile_info_t *const wp = dt_ioppr_get_pipe_current_profile_info(self, pipe);
  if(wp)
  {
    for(int i = 0; i < 3; i++)
      for(int j = 0; j < 3; j++) m[i][j] = wp->matrix_in[i][j];
  }
  else
    memcpy(m, c2g_srgb_to_xyz_d65, sizeof(float) * 9);
}

static inline gboolean _preserve_brightness(const dt_iop_c2g_data_t *d)
{
  return d->preserve_brightness && (d->method == C2G_STRESS || d->method == C2G_STRESS_AD);
}

/* sigma of the brightness low-pass in buffer pixels */
static inline float _brightness_sigma(const dt_iop_c2g_data_t *d, const float scale)
{
  return MAX(d->brightness_radius * scale, 0.5f);
}

static int _stress_margin(const dt_iop_c2g_data_t *d, const float scale)
{
  c2g_stress_params_t sp;
  c2g_stress_params_init(&sp);
  sp.radius = d->radius;
  // the brightness low-pass reads beyond the samples. The recursive
  // gaussian has a longer tail than a true one: with 4 sigma, tiled and
  // untiled exports differ by at most about 1e-3
  const int extra = _preserve_brightness(d) ? (int)ceilf(4.0f * _brightness_sigma(d, scale)) : 0;
  return c2g_stress_margin(&sp, scale) + extra;
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  memcpy(piece->data, p1, sizeof(dt_iop_c2g_params_t));
  const dt_iop_c2g_data_t *d = piece->data;
  if(_is_whole_image(d->method))
  {
    // the diffusion solvers need the whole image: they cannot be tiled.
    // When the image does not fit the device the pipe falls back to process().
    piece->process_tiling_ready = FALSE;
  }
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *const roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const dt_iop_c2g_data_t *d = piece->data;
  if(_is_global(d->method)) return;

  const float scwidth = piece->buf_in.width * roi_in->scale;
  const float scheight = piece->buf_in.height * roi_in->scale;
  const int fw = MAX(1, (int)(scwidth + 0.5f));
  const int fh = MAX(1, (int)(scheight + 0.5f));

  if(_is_whole_image(d->method))
  {
    roi_in->x = 0;
    roi_in->y = 0;
    roi_in->width = fw;
    roi_in->height = fh;
    return;
  }

  // STRESS: samples reach radius * scale buffer pixels
  const int m = _stress_margin(d, _buffer_scale(piece, roi_in));
  const int x0 = MAX(roi_out->x - m, 0);
  const int y0 = MAX(roi_out->y - m, 0);
  const int x1 = MIN(roi_out->x + roi_out->width + m, fw);
  const int y1 = MIN(roi_out->y + roi_out->height + m, fh);
  roi_in->x = x0;
  roi_in->y = y0;
  roi_in->width = MAX(1, x1 - x0);
  roi_in->height = MAX(1, y1 - y0);
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  const dt_iop_c2g_data_t *d = piece->data;
  // in + out (4 floats each) + gray and Y (1 float each)
  tiling->factor = 2.5f;
  tiling->factor_cl = 2.5f;
  tiling->maxbuf = 1.0f;
  tiling->maxbuf_cl = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
  if(d->method == C2G_STRESS)
  {
    // encoded copy (3 floats) and the golden-angle tables
    tiling->factor += 0.75f;
    tiling->overhead = 2 * C2G_STRESS_ANGLE_PRIME * sizeof(float);
    tiling->overlap = _stress_margin(d, _buffer_scale(piece, roi_in));
  }
  else if(d->method == C2G_GRADIENT)
  {
    // CPU: about 30 floats per pixel at the peak (fields, solver,
    // multigrid). OpenCL (c2g_cl_gradient.h): input and output 8, fields 10
    // while the metric planes are alive, solver 16 (c, D, b, t, PCG r p q,
    // multigrid diagonal, x and r, coarse levels 4): 24 floats per pixel.
    // Not tiled, see commit_params.
    tiling->factor = 7.5f;
    tiling->factor_cl = 6.5f;
  }
  else if(d->method == C2G_STRESS_AD)
  {
    // CPU (c2g_stread): in + out 8, encoded RGB 3, D 3, envelope, RHS 2,
    // gray terms 2, PCG r p q 3, multigrid 8: 30 floats per pixel.
    // OpenCL (c2g_cl_stread): in + out 8, u 3, D 3, e t nom den 4, PCG 3,
    // multigrid diagonal, x, r and coarse levels 7: 28 floats per pixel.
    tiling->factor = 7.5f;
    tiling->factor_cl = 7.0f;
  }
  if(_preserve_brightness(d))
  {
    // CPU: Y and gray pairs plus the blur buffer (4 floats per pixel).
    // OpenCL: full-size gray image 4, pairs 2, blur temporaries 4.
    tiling->factor += 1.0f;
    tiling->factor_cl += 2.5f;
  }
}

static void _stread_params(const dt_iop_c2g_data_t *d, c2g_stread_params_t *tp)
{
  c2g_stread_params_init(tp);
  tp->radius = d->radius;
  tp->attachment = d->stread_attachment;
  tp->steps = d->stread_steps;
  tp->sigma = d->stread_sigma;
  tp->enhance_shadows = d->enhance_shadows ? 1 : 0;
  tp->encoding = d->encoding;
  tp->stride = 4;
}

static void _gradient_params(const dt_iop_c2g_data_t *d, const float m[3][3], c2g_gradient_params_t *gp)
{
  c2g_gradient_params_init(gp, m);
  gp->strength = d->grad_strength;
  gp->sigma = d->grad_sigma;
  gp->steps = d->grad_iterations;
  gp->radius = d->grad_radius;
  gp->metric = d->grad_metric == DT_C2G_METRIC_LAB ? C2G_METRIC_LAB : C2G_METRIC_DIN99;
  gp->magnitude = d->grad_magnitude;
  gp->diffusion = d->grad_diffusion;
  gp->stride = 4;
}

/* the local white normalization of STRESS lifts dark areas: keep the local
 * contrast of gray but take its low frequencies from Y, as a ratio so that
 * the result keeps the sign of Y */
static gboolean _apply_brightness(float *const gray, const float *const Y, const int w, const int h,
                                  const float sigma)
{
  const size_t n = (size_t)w * h;
  float *const lp = dt_alloc_align_float(2 * n);
  if(!lp) return FALSE;
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
  {
    lp[2 * k + 0] = Y[k];
    lp[2 * k + 1] = gray[k];
  }
  dt_gaussian_mean_blur(lp, w, h, 2, sigma);
  DT_OMP_FOR()
  for(size_t k = 0; k < n; k++)
    gray[k] *= lp[2 * k + 0] / MAX(lp[2 * k + 1], C2G_BRIGHTNESS_EPS);
  dt_free_align(lp);
  return TRUE;
}

static void _estimate_on_preview(dt_iop_module_t *self,
                                 dt_dev_pixelpipe_iop_t *piece,
                                 const float *in,
                                 const dt_iop_roi_t *roi_in,
                                 const float m[3][3])
{
  dt_iop_c2g_gui_data_t *g = self->gui_data;
  const dt_iop_c2g_data_t *d = piece->data;
  if(!g || !dt_pipe_is_preview(piece->pipe) || !_is_global(d->method)) return;

  dt_iop_gui_enter_critical_section(self);
  const gboolean run = g->estimate_state == C2G_ESTIMATE_REQUESTED && !DT_IN_GUI_UPDATE();
  if(run) g->estimate_state = C2G_ESTIMATE_RUNNING;
  dt_iop_gui_leave_critical_section(self);
  if(!run) return;

  // the preview pipe holds the whole image, downscaled
  c2g_global_params_t gp;
  c2g_global_params_init(&gp, d->method == C2G_GLOBAL_GCS ? C2G_VARIANT_GCS : C2G_VARIANT_RTCPD,
                         d->encoding, m);
  gp.stride = 4;
  c2g_global_estimate(in, roi_in->width, roi_in->height, &gp);

  dt_iop_gui_enter_critical_section(self);
  for(int c = 0; c < 3; c++) g->est_weights[c] = gp.weights[c];
  g->estimate_state = C2G_ESTIMATE_DONE;
  dt_iop_gui_leave_critical_section(self);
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

  const dt_iop_c2g_data_t *d = piece->data;
  const float *const in = (const float *)ivoid;
  float *const out = (float *)ovoid;
  const int wi = roi_in->width, hi = roi_in->height;
  const size_t nin = (size_t)wi * hi;

  float m[3][3];
  _work_matrix(self, piece->pipe, m);
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, m);

  _estimate_on_preview(self, piece, in, roi_in, m);

  float *const gray = dt_alloc_align_float(nin);
  float *const Y = dt_alloc_align_float(nin);
  if(!gray || !Y)
  {
    dt_free_align(gray);
    dt_free_align(Y);
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
    dt_control_log(_("color to gray: out of memory"));
    return;
  }

  const float scale = _buffer_scale(piece, roi_in);
  const c2g_roi_t roi = { wi, hi, roi_in->x / scale, roi_in->y / scale, scale };
  c2g_luminance_buf(&cs, in, 4, nin, Y);

  if(_is_global(d->method))
  {
    c2g_global_params_t gp;
    c2g_global_params_init(&gp, d->method == C2G_GLOBAL_GCS ? C2G_VARIANT_GCS : C2G_VARIANT_RTCPD,
                           d->encoding, m);
    gp.stride = 4;
    for(int c = 0; c < 3; c++) gp.weights[c] = d->weights[c];
    c2g_global_apply(in, gray, nin, &gp);
  }
  else if(d->method == C2G_STRESS)
  {
    c2g_stress_params_t sp;
    c2g_stress_params_init(&sp);
    sp.radius = d->radius;
    sp.samples = d->samples;
    sp.iterations = d->iterations;
    sp.enhance_shadows = d->enhance_shadows ? 1 : 0;
    sp.encoding = d->encoding;
    sp.stride = 4;
    c2g_stress(in, gray, roi, &sp);
  }
  else if(d->method == C2G_STRESS_AD)
  {
    c2g_stread_params_t tp;
    _stread_params(d, &tp);
    if(c2g_stread(in, gray, roi, &tp, NULL))
    {
      dt_control_log(_("color to gray: out of memory"));
      memcpy(gray, Y, sizeof(float) * nin);
    }
    dt_print(DT_DEBUG_PERF, "[c2g] STRESS-AD %dx%d scale %.4f: %d PCG iterations, residual %.2e",
             wi, hi, scale, tp.iterations, tp.residual);
  }
  else
  {
    c2g_gradient_params_t gp;
    _gradient_params(d, m, &gp);
    if(c2g_gradient(in, gray, roi, &gp))
    {
      dt_control_log(_("color to gray: out of memory"));
      memcpy(gray, Y, sizeof(float) * nin);
    }
    dt_print(DT_DEBUG_PERF, "[c2g] gradient %dx%d scale %.4f: %d PCG iterations, residual %.2e",
             wi, hi, scale, gp.iterations, gp.residual);
  }

  if(_preserve_brightness(d) && !_apply_brightness(gray, Y, wi, hi, _brightness_sigma(d, scale)))
    dt_control_log(_("color to gray: out of memory"));

  // blend with Y, crop roi_out out of roi_in, keep alpha
  const float strength = d->strength;
  const int dx = roi_out->x - roi_in->x, dy = roi_out->y - roi_in->y;
  const int wo = roi_out->width, ho = roi_out->height;
  DT_OMP_FOR()
  for(int j = 0; j < ho; j++)
    for(int i = 0; i < wo; i++)
    {
      const size_t ki = (size_t)(j + dy) * wi + (i + dx);
      const size_t ko = (size_t)j * wo + i;
      const float v = Y[ki] + strength * (gray[ki] - Y[ki]);
      out[4 * ko + 0] = out[4 * ko + 1] = out[4 * ko + 2] = v;
      out[4 * ko + 3] = in[4 * ki + 3];
    }

  dt_free_align(gray);
  dt_free_align(Y);
}

#ifdef HAVE_OPENCL
/* backend of c2g_cl_gradient.h on darktable's OpenCL wrappers */
typedef struct _c2g_dtcl_t
{
  int devid;
  const int *kernels;
} _c2g_dtcl_t;

static void *_dtcl_alloc(void *c, const size_t bytes)
{
  return dt_opencl_alloc_device_buffer(((_c2g_dtcl_t *)c)->devid, bytes);
}

static void _dtcl_release(void *c, void *mem)
{
  dt_opencl_release_mem_object(mem);
}

static int _dtcl_write(void *c, void *mem, const void *host, const size_t bytes)
{
  return dt_opencl_write_buffer_to_device(((_c2g_dtcl_t *)c)->devid, (void *)host, mem, 0, bytes, TRUE);
}

static int _dtcl_read(void *c, void *mem, void *host, const size_t bytes)
{
  return dt_opencl_read_buffer_from_device(((_c2g_dtcl_t *)c)->devid, host, mem, 0, bytes, TRUE);
}

static int _dtcl_run(void *c, const int kernel, const size_t gx, const size_t gy, const size_t *local,
                     const int nargs, const c2g_cl_arg_t *args)
{
  const _c2g_dtcl_t *b = c;
  const int devid = b->devid, k = b->kernels[kernel];
  for(int i = 0; i < nargs; i++)
  {
    const cl_int err = dt_opencl_set_kernel_args(devid, k, i, CLWRAP(args[i].size, args[i].ptr));
    if(err != CL_SUCCESS) return err;
  }
  if(local)
  {
    const size_t sizes[2] = { (gx + local[0] - 1) / local[0] * local[0],
                              (gy + local[1] - 1) / local[1] * local[1] };
    return dt_opencl_enqueue_kernel_2d_with_local(devid, k, sizes, local);
  }
  const size_t sizes[2] = { ROUNDUPDWD(gx, devid), ROUNDUPDHT(gy, devid) };
  return dt_opencl_enqueue_kernel_2d(devid, k, sizes);
}

/* OpenCL form of _apply_brightness: dev_gray is the W x H method output
 * (strength 1), dev_out gets the cropped and blended result */
static cl_int _brightness_cl(const dt_iop_c2g_global_data_t *gd, const int devid, cl_mem dev_in,
                             cl_mem dev_gray, cl_mem dev_out, const int W, const int H, const int wo,
                             const int ho, const int dx, const int dy, const float sigma,
                             const dt_aligned_pixel_t yrow_in, const float strength)
{
  // a local array: CLARG takes sizeof, and the parameter is a pointer
  dt_aligned_pixel_t yrow = { yrow_in[0], yrow_in[1], yrow_in[2], 0.0f };
  cl_mem dev_lp = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 2 * W * H);
  if(!dev_lp) return CL_MEM_OBJECT_ALLOCATION_FAILURE;
  cl_int err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_bright_pairs, W, H, CLARG(dev_in),
                                                CLARG(dev_gray), CLARG(dev_lp), CLARG(W), CLARG(H),
                                                CLARG(yrow));
  if(err == CL_SUCCESS) err = dt_gaussian_mean_blur_cl(devid, dev_lp, W, H, 2, sigma);
  if(err == CL_SUCCESS)
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_bright_out, wo, ho, CLARG(dev_in), CLARG(dev_gray),
                                           CLARG(dev_lp), CLARG(dev_out), CLARG(W), CLARG(wo), CLARG(ho),
                                           CLARG(dx), CLARG(dy), CLARG(yrow), CLARG(strength));
  dt_opencl_release_mem_object(dev_lp);
  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_c2g_data_t *d = piece->data;
  const dt_iop_c2g_global_data_t *gd = self->global_data;
  const int devid = piece->pipe->devid;
  const int W = roi_in->width, H = roi_in->height;
  const int wo = roi_out->width, ho = roi_out->height;
  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;

  float m[3][3];
  _work_matrix(self, piece->pipe, m);
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, m);
  dt_aligned_pixel_t yrow = { cs.rgb_to_xyz[1][0] * cs.inv_white[1], cs.rgb_to_xyz[1][1] * cs.inv_white[1],
                              cs.rgb_to_xyz[1][2] * cs.inv_white[1], 0.0f };
  const float strength = d->strength;
  const int enc = d->encoding;

  if(_is_global(d->method))
  {
    dt_iop_c2g_gui_data_t *g = self->gui_data;
    if(g && dt_pipe_is_preview(piece->pipe))
    {
      dt_iop_gui_enter_critical_section(self);
      const gboolean requested = g->estimate_state == C2G_ESTIMATE_REQUESTED;
      dt_iop_gui_leave_critical_section(self);
      if(requested)
      {
        // the estimate is CPU code: read the preview buffer back
        float *host = dt_alloc_align_float((size_t)4 * W * H);
        if(!host) return DT_OPENCL_SYSMEM_ALLOCATION;
        err = dt_opencl_copy_image_to_host(devid, host, dev_in, W, H, 4 * sizeof(float));
        if(err == CL_SUCCESS) _estimate_on_preview(self, piece, host, roi_in, m);
        dt_free_align(host);
        if(err != CL_SUCCESS) return err;
      }
    }
    dt_aligned_pixel_t w = { d->weights[0], d->weights[1], d->weights[2], 0.0f };
    return dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_global, wo, ho, CLARG(dev_in), CLARG(dev_out),
                                            CLARG(wo), CLARG(ho), CLARG(w), CLARG(enc), CLARG(yrow),
                                            CLARG(strength));
  }

  if(d->method == C2G_GRADIENT)
  {
    // roi_in is the whole image at buffer scale (modify_roi_in)
    c2g_gradient_params_t gp;
    _gradient_params(d, m, &gp);
    const _c2g_dtcl_t ctx = { devid, gd->kernel_grad };
    const c2g_cl_backend_t B = { (void *)&ctx, _dtcl_alloc, _dtcl_release, _dtcl_write, _dtcl_read, _dtcl_run };
    const float scale = _buffer_scale(piece, roi_in);
    const int dx = roi_out->x - roi_in->x, dy = roi_out->y - roi_in->y;
    err = c2g_cl_gradient(&B, dev_in, dev_out, W, H, wo, ho, dx, dy, scale, &gp, yrow, strength);
    dt_print(DT_DEBUG_PERF, "[c2g] gradient (OpenCL) %dx%d scale %.4f: %d PCG iterations, residual %.2e",
             W, H, scale, gp.iterations, gp.residual);
    // -1: a device buffer could not be allocated
    return err == -1 ? CL_MEM_OBJECT_ALLOCATION_FAILURE : err;
  }

  // STRESS and STRESS-AD. With preserve brightness the method writes the
  // whole W x H gray at strength 1 into dev_gray, _brightness_cl finishes.
  const float scale = _buffer_scale(piece, roi_in);
  const int dx = roi_out->x - roi_in->x, dy = roi_out->y - roi_in->y;
  const gboolean bright = _preserve_brightness(d);
  cl_mem dev_gray = bright ? dt_opencl_alloc_device(devid, W, H, sizeof(float) * 4) : NULL;
  if(bright && !dev_gray) return CL_MEM_OBJECT_ALLOCATION_FAILURE;
  cl_mem dev_dst = bright ? dev_gray : dev_out;
  const int mwo = bright ? W : wo, mho = bright ? H : ho;
  const int mdx = bright ? 0 : dx, mdy = bright ? 0 : dy;
  const float mstrength = bright ? 1.0f : strength;
  cl_mem dev_enc = NULL, dev_cos = NULL, dev_sin = NULL;

  if(d->method == C2G_STRESS_AD)
  {
    c2g_stread_params_t tp;
    _stread_params(d, &tp);
    const _c2g_dtcl_t ctx = { devid, gd->kernel_grad };
    const c2g_cl_backend_t B = { (void *)&ctx, _dtcl_alloc, _dtcl_release, _dtcl_write, _dtcl_read, _dtcl_run };
    err = c2g_cl_stread(&B, dev_in, dev_dst, W, H, mwo, mho, mdx, mdy, scale, &tp, yrow, mstrength, NULL);
    dt_print(DT_DEBUG_PERF, "[c2g] STRESS-AD (OpenCL) %dx%d scale %.4f: %d PCG iterations, residual %.2e",
             W, H, scale, tp.iterations, tp.residual);
    if(err == -1) err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    goto finish;
  }

  // STRESS
  err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  dev_enc = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 3 * W * H);
  dev_cos = dt_opencl_alloc_device_buffer(devid, sizeof(float) * C2G_STRESS_ANGLE_PRIME);
  dev_sin = dt_opencl_alloc_device_buffer(devid, sizeof(float) * C2G_STRESS_ANGLE_PRIME);
  if(!dev_enc || !dev_cos || !dev_sin) goto finish;
  err = dt_opencl_write_buffer_to_device(devid, gd->lut_cos, dev_cos, 0,
                                         sizeof(float) * C2G_STRESS_ANGLE_PRIME, TRUE);
  if(err != CL_SUCCESS) goto finish;
  err = dt_opencl_write_buffer_to_device(devid, gd->lut_sin, dev_sin, 0,
                                         sizeof(float) * C2G_STRESS_ANGLE_PRIME, TRUE);
  if(err != CL_SUCCESS) goto finish;
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_encode, W, H, CLARG(dev_in), CLARG(dev_enc),
                                         CLARG(W), CLARG(H), CLARG(enc));
  if(err != CL_SUCCESS) goto finish;
  {
    c2g_stress_params_t sp;
    c2g_stress_params_init(&sp);
    const float x0 = roi_in->x / scale, y0 = roi_in->y / scale;
    const int ox = roi_in->x, oy = roi_in->y; // = lrintf(x0 * scale)
    const float radius_px = d->radius * scale;
    const int samples = d->samples, iterations = d->iterations, enhance = d->enhance_shadows ? 1 : 0;
    const uint64_t seed = sp.seed;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_stress, mwo, mho, CLARG(dev_in), CLARG(dev_enc),
                                           CLARG(dev_dst), CLARG(W), CLARG(H), CLARG(mwo), CLARG(mho),
                                           CLARG(mdx), CLARG(mdy), CLARG(ox), CLARG(oy), CLARG(x0), CLARG(y0),
                                           CLARG(scale), CLARG(radius_px), CLARG(samples), CLARG(iterations),
                                           CLARG(enhance), CLARG(enc), CLARG(seed), CLARG(dev_cos),
                                           CLARG(dev_sin), CLARG(yrow), CLARG(mstrength));
  }

finish:
  dt_opencl_release_mem_object(dev_enc);
  dt_opencl_release_mem_object(dev_cos);
  dt_opencl_release_mem_object(dev_sin);
  if(bright && err == CL_SUCCESS)
    err = _brightness_cl(gd, devid, dev_in, dev_gray, dev_out, W, H, wo, ho, dx, dy,
                         _brightness_sigma(d, scale), yrow, strength);
  dt_opencl_release_mem_object(dev_gray);
  return err;
}
#endif

void init_global(dt_iop_module_so_t *self)
{
  const int program = 54; // c2g.cl, from programs.conf
  dt_iop_c2g_global_data_t *gd = malloc(sizeof(dt_iop_c2g_global_data_t));
  self->data = gd;
  gd->kernel_global = dt_opencl_create_kernel(program, "c2g_global");
  gd->kernel_encode = dt_opencl_create_kernel(program, "c2g_encode");
  gd->kernel_stress = dt_opencl_create_kernel(program, "c2g_stress");
  gd->kernel_bright_pairs = dt_opencl_create_kernel(program, "c2g_bright_pairs");
  gd->kernel_bright_out = dt_opencl_create_kernel(program, "c2g_bright_out");
  for(int k = 0; k < C2G_K_COUNT; k++)
    gd->kernel_grad[k] = dt_opencl_create_kernel(program, c2g_cl_kernel_names[k]);
  gd->lut_cos = dt_alloc_align_float(C2G_STRESS_ANGLE_PRIME);
  gd->lut_sin = dt_alloc_align_float(C2G_STRESS_ANGLE_PRIME);
  if(gd->lut_cos && gd->lut_sin) c2g_stress_luts(gd->lut_cos, gd->lut_sin);
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_c2g_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_global);
  dt_opencl_free_kernel(gd->kernel_encode);
  dt_opencl_free_kernel(gd->kernel_stress);
  dt_opencl_free_kernel(gd->kernel_bright_pairs);
  dt_opencl_free_kernel(gd->kernel_bright_out);
  for(int k = 0; k < C2G_K_COUNT; k++) dt_opencl_free_kernel(gd->kernel_grad[k]);
  dt_free_align(gd->lut_cos);
  dt_free_align(gd->lut_sin);
  free(self->data);
  self->data = NULL;
}

/* ---- GUI ---------------------------------------------------------------- */

static void _estimate_clicked(GtkButton *button, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_c2g_gui_data_t *g = self->gui_data;

  dt_iop_request_focus(self);
  if(!self->enabled)
  {
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), TRUE);
    dt_dev_add_history_item(darktable.develop, self, TRUE);
  }

  dt_iop_gui_enter_critical_section(self);
  g->estimate_state = C2G_ESTIMATE_REQUESTED;
  dt_iop_gui_leave_critical_section(self);

  dt_dev_reprocess_preview(self->dev, self->iop_order);
}

static void _preview_pipe_finished(gpointer instance, dt_iop_module_t *self)
{
  dt_iop_c2g_gui_data_t *g = self->gui_data;
  dt_iop_c2g_params_t *p = self->params;
  if(!g) return;

  dt_iop_gui_enter_critical_section(self);
  const gboolean done = g->estimate_state == C2G_ESTIMATE_DONE;
  float w[3] = { 0.0f };
  if(done)
  {
    memcpy(w, g->est_weights, sizeof(w));
    g->estimate_state = C2G_ESTIMATE_IDLE;
  }
  dt_iop_gui_leave_critical_section(self);
  if(!done) return;

  memcpy(p->weights, w, sizeof(w));
  dt_print(DT_DEBUG_PARAMS, "[c2g] estimated weights (method %d): %.4f %.4f %.4f",
           p->method, w[0], w[1], w[2]);
  DT_ENTER_GUI_UPDATE();
  for(int c = 0; c < 3; c++) dt_bauhaus_slider_set(g->weights[c], p->weights[c]);
  DT_LEAVE_GUI_UPDATE();
  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  const dt_iop_c2g_gui_data_t *g = self->gui_data;
  const dt_iop_c2g_params_t *p = self->params;

  if(!w || w == g->method)
  {
    gtk_widget_set_visible(g->box_envelope, p->method == C2G_STRESS || p->method == C2G_STRESS_AD);
    gtk_widget_set_visible(g->box_stress, p->method == C2G_STRESS);
    gtk_widget_set_visible(g->box_stread, p->method == C2G_STRESS_AD);
    gtk_widget_set_visible(g->box_global, _is_global(p->method));
    gtk_widget_set_visible(g->box_gradient, p->method == C2G_GRADIENT);
    // the gradient method integrates L*: the RGB encoding does not apply
    gtk_widget_set_sensitive(g->encoding, p->method != C2G_GRADIENT);
  }
  if(!w || w == g->preserve_brightness)
    gtk_widget_set_visible(g->brightness_radius, p->preserve_brightness);
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_c2g_gui_data_t *g = self->gui_data;
  dt_iop_gui_enter_critical_section(self);
  g->estimate_state = C2G_ESTIMATE_IDLE;
  dt_iop_gui_leave_critical_section(self);
  gui_changed(self, NULL, NULL);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_c2g_gui_data_t *g = IOP_GUI_ALLOC(c2g);
  g->estimate_state = C2G_ESTIMATE_IDLE;

  g->method = dt_bauhaus_combobox_from_params(self, "method");
  gtk_widget_set_tooltip_text(g->method, _("conversion method"));

  GtkWidget *slider = dt_bauhaus_slider_from_params(self, "strength");
  dt_bauhaus_slider_set_format(slider, "%");
  dt_bauhaus_slider_set_digits(slider, 0);
  dt_bauhaus_slider_set_factor(slider, 100.0f);
  gtk_widget_set_tooltip_text(slider, _("blend between the luminance of the working profile (0%)\n"
                                        "and the result of the method (100%)"));

  g->encoding = dt_bauhaus_combobox_from_params(self, "encoding");
  gtk_widget_set_tooltip_text(g->encoding, _("mix RGB as linear values or after an sRGB-like transfer\n"
                                             "function (the papers assume gamma-encoded data)"));

  GtkWidget *main_box = self->widget;

  // STRESS and STRESS-AD: envelopes
  g->box_envelope = self->widget = dt_gui_vbox();
  slider = dt_bauhaus_slider_from_params(self, "radius");
  dt_bauhaus_slider_set_soft_range(slider, 10.0f, 1000.0f);
  dt_bauhaus_slider_set_format(slider, " px");
  gtk_widget_set_tooltip_text(slider, _("extent of the envelopes in full-resolution pixels:\n"
                                        "STRESS sampling radius, STRESS-AD diffusion length\n"
                                        "(total time radius²/2)"));
  dt_bauhaus_toggle_from_params(self, "enhance_shadows");
  g->preserve_brightness = dt_bauhaus_toggle_from_params(self, "preserve_brightness");
  gtk_widget_set_tooltip_text(g->preserve_brightness,
                              _("keep the local contrast of the method but take the overall\n"
                                "brightness from the luminance of the working profile"));
  g->brightness_radius = dt_bauhaus_slider_from_params(self, "brightness_radius");
  dt_bauhaus_slider_set_soft_range(g->brightness_radius, 10.0f, 1000.0f);
  dt_bauhaus_slider_set_format(g->brightness_radius, " px");
  gtk_widget_set_tooltip_text(g->brightness_radius,
                              _("size of the areas whose mean brightness is kept,\n"
                                "in full-resolution pixels: smaller values follow the\n"
                                "luminance more closely and leave less local contrast"));

  // STRESS: sampling
  g->box_stress = self->widget = dt_gui_vbox();
  dt_bauhaus_slider_from_params(self, "samples");
  dt_bauhaus_slider_from_params(self, "iterations");

  // STRESS-AD
  g->box_stread = self->widget = dt_gui_vbox();
  slider = dt_bauhaus_slider_from_params(self, "stread_attachment");
  // above about 3 the envelopes collapse onto the image and the gray step
  // degenerates (white, or black and white with enhance shadows)
  dt_bauhaus_slider_set_soft_range(slider, 0.0f, 4.0f);
  dt_bauhaus_slider_set_digits(slider, 2);
  gtk_widget_set_tooltip_text(slider, _("pull of the envelopes towards the image over the diffusion time:\n"
                                        "low values keep them near white and black (close to a global tone curve),\n"
                                        "higher values give stronger local contrast;\n"
                                        "above about 3 the envelopes collapse onto the image and the result\n"
                                        "turns white, or black and white with enhance shadows"));
  slider = dt_bauhaus_slider_from_params(self, "stread_steps");
  gtk_widget_set_tooltip_text(slider, _("implicit time steps over the diffusion time"));
  slider = dt_bauhaus_slider_from_params(self, "stread_sigma");
  dt_bauhaus_slider_set_format(slider, " px");
  gtk_widget_set_tooltip_text(slider, _("smoothing of the structure tensor, full-resolution pixels"));

  // global
  g->box_global = self->widget = dt_gui_vbox();
  static const char *const wnames[3] = { "weights[0]", "weights[1]", "weights[2]" };
  static const char *const wlabels[3] = { N_("red weight"), N_("green weight"), N_("blue weight") };
  for(int c = 0; c < 3; c++)
  {
    g->weights[c] = dt_bauhaus_slider_from_params(self, wnames[c]);
    dt_bauhaus_slider_set_soft_range(g->weights[c], 0.0f, 1.0f);
    dt_bauhaus_slider_set_digits(g->weights[c], 3);
    dt_bauhaus_widget_set_label(g->weights[c], NULL, wlabels[c]);
  }
  g->estimate = dt_iop_button_new(self, N_("estimate from image"), G_CALLBACK(_estimate_clicked), FALSE,
                                  0, 0, NULL, 0, self->widget);
  gtk_widget_set_tooltip_text(g->estimate, _("estimate the weights on the whole image (preview)\n"
                                             "and store them in the history"));

  // gradient
  g->box_gradient = self->widget = dt_gui_vbox();
  slider = dt_bauhaus_slider_from_params(self, "grad_strength");
  gtk_widget_set_tooltip_text(slider, _("0: plain L*, 1: gradient of the color metric"));
  slider = dt_bauhaus_slider_from_params(self, "grad_sigma");
  dt_bauhaus_slider_set_format(slider, " px");
  gtk_widget_set_tooltip_text(slider, _("smoothing of the structure tensor, full-resolution pixels"));
  slider = dt_bauhaus_slider_from_params(self, "grad_radius");
  dt_bauhaus_slider_set_soft_range(slider, 0.0f, 500.0f);
  dt_bauhaus_slider_set_format(slider, " px");
  gtk_widget_set_tooltip_text(slider, _("diffusion length in full-resolution pixels\n"
                                        "(total time radius²/2)"));
  slider = dt_bauhaus_slider_from_params(self, "grad_iterations");
  gtk_widget_set_tooltip_text(slider, _("implicit time steps over the diffusion time"));
  dt_bauhaus_combobox_from_params(self, "grad_metric");
  dt_bauhaus_combobox_from_params(self, "grad_magnitude");
  dt_bauhaus_combobox_from_params(self, "grad_diffusion");

  self->widget = main_box;
  dt_gui_box_add(self->widget, g->box_envelope, g->box_stress, g->box_stread, g->box_global, g->box_gradient);

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_PREVIEW_PIPE_FINISHED, _preview_pipe_finished);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs: on; indent-mode c; remove-trailing-spaces: modified;
// clang-format on
