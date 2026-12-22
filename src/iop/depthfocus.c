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

/* depthfocus: refocus the image with a thin lens that can be tilted and
 * swung (Scheimpflug), using a metric depth map from the AI task "depth"
 * (src/common/ai/depth.h). Optics and renderer are in depthfocus_core.h,
 * shared with tools/depthfocus/depthfocus_cli.
 *
 * The depth map is estimated once, on request, from the module's input
 * (the whole image, rendered display-referred as the models expect) and
 * stored next to the image (DSCF5299.RAF.depth, see src/common/ai/depth.c)
 * with a hash of the geometry modules before this one. The darkroom and
 * exports keep using a stale depth until the user recomputes it; an export
 * with no depth leaves the image unchanged (or estimates the depth first,
 * by preference).
 *
 * Coordinates: "full" pixels are those of the module input at full
 * resolution, W = buf_in.width * iscale. A buffer pixel (x, y) of a pipe
 * at roi scale s sits at ((roi.x + x + 0.5) * step, ...) with
 * step = iscale / s, so every zoom and the export see the same depth. */

#include "bauhaus/bauhaus.h"
#include "common/ai/depth.h"
#include "common/ai_models.h"
#include "common/darktable.h"
#include "common/imagebuf.h"
#include "common/mipmap_cache.h"
#include "common/iop_order.h"
#include "control/conf.h"
#include "control/control.h"
#include "control/jobs.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/pixelpipe_hb.h"
#include "develop/tiling.h"
#include "gui/draw.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

#define DF_ALLOC(bytes) dt_alloc_aligned(bytes)
#define DF_FREE(ptr) dt_free_align(ptr)
#include "iop/depthfocus_core.h"
#include "iop/depthfocus_cl.h"

#include <gtk/gtk.h>
#include <glib/gstdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

DT_MODULE_INTROSPECTION(1, dt_iop_depthfocus_params_t)

#define CONF_ESTIMATE_ON_EXPORT "plugins/darkroom/depthfocus/estimate_on_export"
#define CONF_MODEL "plugins/darkroom/depthfocus/model"
#define FOCUS_MIN_M 0.1f      // slider range of the focus distance
#define FOCUS_MAX_M 1000.0f   // the slider's maximum stands for infinity
#define MAX_TILT_DEG 15.0     // limit of the 3-point solve
#define COC_DIAGONAL 1500.0   // circle of confusion for the info: diagonal / 1500

typedef enum dt_iop_depthfocus_mask_mode_t
{
  DT_DEPTHFOCUS_MASK_OFF = 0,     // $DESCRIPTION: "off"
  DT_DEPTHFOCUS_MASK_RANGE = 1,   // $DESCRIPTION: "depth range"
  DT_DEPTHFOCUS_MASK_PLANE = 2,   // $DESCRIPTION: "distance from focus plane"
} dt_iop_depthfocus_mask_mode_t;

typedef struct dt_iop_depthfocus_params_t
{
  // the focus distance is stored inverted: 0 is infinity, and a 3-point
  // solve may put the focus plane's axis crossing behind the camera
  float focus_inv;          // $MIN: -1.0 $MAX: 10.0 $DEFAULT: 0.333333 $DESCRIPTION: "inverse focus distance"
  float tilt;               // $MIN: -15.0 $MAX: 15.0 $DEFAULT: 0.0 $DESCRIPTION: "tilt"
  float swing;              // $MIN: -15.0 $MAX: 15.0 $DEFAULT: 0.0 $DESCRIPTION: "swing"
  float f_number;           // $MIN: 0.1 $MAX: 64.0 $DEFAULT: 2.8 $DESCRIPTION: "f-number"
  float focal_length_mm;    // $MIN: 0.0 $MAX: 2000.0 $DEFAULT: 0.0 $DESCRIPTION: "focal length"
  float sensor_width_mm;    // $MIN: 0.0 $MAX: 300.0 $DEFAULT: 0.0 $DESCRIPTION: "sensor width"
  float depth_scale;        // $MIN: 0.1 $MAX: 10.0 $DEFAULT: 1.0 $DESCRIPTION: "depth scale"
  int blades;               // $MIN: 0 $MAX: 16 $DEFAULT: 0 $DESCRIPTION: "aperture blades"
  float blade_rotation;     // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $DESCRIPTION: "blade rotation"
  float cat_eye;            // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "cat's eye"
  float highlight_boost;    // $MIN: 0.0 $MAX: 20.0 $DEFAULT: 0.0 $DESCRIPTION: "highlight boost"
  float highlight_threshold; // $MIN: 0.05 $MAX: 16.0 $DEFAULT: 1.0 $DESCRIPTION: "highlight threshold"
  float edge_refine;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "edge refinement"
  int quality;              // $MIN: 2 $MAX: 64 $DEFAULT: 12 $DESCRIPTION: "depth layers"
  float max_blur;           // $MIN: 0.005 $MAX: 0.25 $DEFAULT: 0.08 $DESCRIPTION: "maximum blur"
  dt_iop_depthfocus_mask_mode_t mask_mode; // $DEFAULT: DT_DEPTHFOCUS_MASK_OFF $DESCRIPTION: "mask"
  float mask_near;          // $MIN: -1000.0 $MAX: 10000.0 $DEFAULT: 0.0 $DESCRIPTION: "mask near"
  float mask_far;           // $MIN: -1000.0 $MAX: 10000.0 $DEFAULT: 3.0 $DESCRIPTION: "mask far"
  float mask_feather;       // $MIN: 0.0 $MAX: 1000.0 $DEFAULT: 0.5 $DESCRIPTION: "mask feather"
} dt_iop_depthfocus_params_t;

typedef dt_iop_depthfocus_params_t dt_iop_depthfocus_data_t;

typedef enum _view_t
{
  _VIEW_IMAGE = 0,
  _VIEW_DEPTH = 1,
  _VIEW_FOCUS = 2
} _view_t;

typedef enum _pick_t
{
  _PICK_NONE = 0,
  _PICK_FOCUS = 1,
  _PICK_PLANE = 2
} _pick_t;

// a depth map shared by all pipes of an image, with reference counting:
// estimating a new depth replaces it while pipes may still use the old one
typedef struct _depth_entry_t
{
  dt_imgid_t imgid;
  dt_depth_map_t *map;
  int refs;
  gboolean dead;            // replaced: free when the last user releases it
  gboolean override;        // loaded from DT_DEPTHFOCUS_DEPTH (tests)
  float range_scale;        // depth scale the layer range belongs to
  float inv_near, inv_far;
} _depth_entry_t;

typedef struct dt_iop_depthfocus_global_data_t
{
  GMutex lock;
  GList *entries;           // most recently used first
  GHashTable *running;      // image ids with an estimation job
  int kernels[DT_DEPTHFOCUS_CL_COUNT];   // see depthfocus_cl.h
} dt_iop_depthfocus_global_data_t;

typedef struct dt_iop_depthfocus_gui_data_t
{
  GtkWidget *model, *estimate, *status;
  GtkWidget *focus, *f_number, *tilt, *swing, *depth_scale;
  GtkWidget *pick_focus, *pick_plane;
  GtkWidget *view[3], *info;   // view: one toggle button per _view_t
  GtkWidget *mask_near, *mask_far, *mask_feather;
  _view_t view_mode;        // read by process() of the full pipe
  _pick_t pick;
  int npoints;
  float points[3][2];       // normalized module coordinates
} dt_iop_depthfocus_gui_data_t;

static const dt_mask_id_t _mask_id = NO_MASKID + 1;   // key 0 is the blend mask

const char *name()
{
  return _("depth focus");
}

const char *aliases()
{
  return _("depth of field|bokeh|tilt-shift|scheimpflug|refocus|lens blur");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("refocus the image with a thin lens that can be tilted and swung,\n"
                                  "using a depth map estimated by an AI model"),
                                _("creative"), _("linear, RGB, scene-referred"),
                                _("linear, RGB"), _("linear, RGB, scene-referred"));
}

int default_group()
{
  return IOP_GROUP_EFFECT | IOP_GROUP_EFFECTS;
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_ALLOW_TILING
    | IOP_FLAGS_WRITE_RASTER;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

/* ---- depth maps -------------------------------------------------------- */

// geometry of the module input: the enabled distortion modules before this
// one (also hashed by the object mask, src/develop/masks/object.c).
// Exposure or color changes do not invalidate the depth.
static dt_hash_t _geometry_hash(const dt_develop_t *dev, const double order)
{
  // from the history, not the modules: an export dev applies the history
  // to the pipe only, its modules keep their defaults (no
  // dt_dev_pop_history_items on that path). No image id: the depth file
  // next to the image stays valid after a re-import or in another library
  dt_hash_t h = DT_INITHASH;
  for(const GList *l = dev->iop; l; l = g_list_next(l))
  {
    const dt_iop_module_t *m = l->data;
    if(m->iop_order >= order || !(m->operation_tags() & IOP_TAG_DISTORT)) continue;
    const dt_dev_history_item_t *last = NULL;
    int k = 0;
    for(const GList *hl = dev->history; hl && k < dev->history_end; hl = g_list_next(hl), k++)
      if(((dt_dev_history_item_t *)hl->data)->module == m) last = hl->data;
    if(last && last->enabled)
    {
      h = dt_hash(h, m->op, strlen(m->op));
      h = dt_hash(h, &m->multi_priority, sizeof(m->multi_priority));
      h = dt_hash(h, last->params, m->params_size);
    }
  }
  return h;
}

// DT_DEPTHFOCUS_DEPTH=grid.pfm (z-depth, single channel) replaces the
// estimated depth, for tests with known depth; DT_DEPTHFOCUS_FPX is the
// focal length in full-image pixels (default: 1.2 x the long side, or the
// EXIF focal length)
static dt_depth_map_t *_load_override(const char *path)
{
  FILE *f = g_fopen(path, "rb");
  if(!f) return NULL;
  char type[3] = { 0 };
  int w = 0, h = 0;
  float scale = 0.0f;
  dt_depth_map_t *map = NULL;
  if(fscanf(f, "%2s %d %d %f", type, &w, &h, &scale) == 4 && !strcmp(type, "Pf") && w > 0 && h > 0
     && fgetc(f) != EOF)
  {
    map = g_new0(dt_depth_map_t, 1);
    map->width = w;
    map->height = h;
    map->depth = dt_alloc_align_float((size_t)w * h);
    map->confidence = dt_alloc_align_float((size_t)w * h);
    gboolean ok = map->depth && map->confidence;
    // PFM rows are stored bottom to top
    for(int y = h - 1; ok && y >= 0; y--)
      ok = fread(map->depth + (size_t)y * w, sizeof(float), w, f) == (size_t)w;
    if(ok)
    {
      for(size_t i = 0; i < (size_t)w * h; i++) map->confidence[i] = 1.0f;
      g_strlcpy(map->model_id, "file", sizeof(map->model_id));
    }
    else
    {
      dt_depth_map_free(map);
      map = NULL;
    }
  }
  fclose(f);
  return map;
}

static void _entry_free(_depth_entry_t *e)
{
  dt_depth_map_free(e->map);
  g_free(e);
}

// the depth of an image, from memory or disk; NULL if none.
// Release with _depth_release().
static _depth_entry_t *_depth_acquire(dt_iop_depthfocus_global_data_t *gd, const dt_imgid_t imgid)
{
  g_mutex_lock(&gd->lock);
  _depth_entry_t *e = NULL;
  for(GList *l = gd->entries; l; l = g_list_next(l))
  {
    _depth_entry_t *c = l->data;
    if(c->imgid == imgid)
    {
      e = c;
      gd->entries = g_list_remove_link(gd->entries, l);
      gd->entries = g_list_concat(l, gd->entries);
      break;
    }
  }
  if(!e)
  {
    const char *override = g_getenv("DT_DEPTHFOCUS_DEPTH");
    dt_depth_map_t *map = override && override[0] ? _load_override(override) : dt_depth_cache_load(imgid);
    if(map)
    {
      e = g_new0(_depth_entry_t, 1);
      e->imgid = imgid;
      e->map = map;
      e->override = override && override[0];
      e->range_scale = -1.0f;
      gd->entries = g_list_prepend(gd->entries, e);
      // keep a few images: the darkroom one and concurrent exports
      while(g_list_length(gd->entries) > 4)
      {
        GList *last = g_list_last(gd->entries);
        _depth_entry_t *old = last->data;
        if(old->refs > 0) break;
        gd->entries = g_list_delete_link(gd->entries, last);
        _entry_free(old);
      }
    }
  }
  if(e) e->refs++;
  g_mutex_unlock(&gd->lock);
  return e;
}

static void _depth_release(dt_iop_depthfocus_global_data_t *gd, _depth_entry_t *e)
{
  if(!e) return;
  g_mutex_lock(&gd->lock);
  e->refs--;
  const gboolean free_it = e->dead && e->refs == 0;
  g_mutex_unlock(&gd->lock);
  if(free_it) _entry_free(e);
}

// replace the depth of an image (new estimate); takes ownership of map
static void _depth_replace(dt_iop_depthfocus_global_data_t *gd, const dt_imgid_t imgid, dt_depth_map_t *map)
{
  g_mutex_lock(&gd->lock);
  for(GList *l = gd->entries; l; l = g_list_next(l))
  {
    _depth_entry_t *c = l->data;
    if(c->imgid == imgid)
    {
      gd->entries = g_list_delete_link(gd->entries, l);
      if(c->refs > 0)
        c->dead = TRUE;
      else
        _entry_free(c);
      break;
    }
  }
  _depth_entry_t *e = g_new0(_depth_entry_t, 1);
  e->imgid = imgid;
  e->map = map;
  e->range_scale = -1.0f;
  gd->entries = g_list_prepend(gd->entries, e);
  g_mutex_unlock(&gd->lock);
}

// layer range for the current depth scale, cached in the entry
static void _layer_range(dt_iop_depthfocus_global_data_t *gd, _depth_entry_t *e, const float depth_scale,
                         float *inv_near, float *inv_far)
{
  g_mutex_lock(&gd->lock);
  if(e->range_scale != depth_scale)
  {
    dt_depthfocus_layer_range(e->map->depth, (size_t)e->map->width * e->map->height, depth_scale,
                              &e->inv_near, &e->inv_far);
    e->range_scale = depth_scale;
  }
  *inv_near = e->inv_near;
  *inv_far = e->inv_far;
  g_mutex_unlock(&gd->lock);
}

/* ---- lens --------------------------------------------------------------- */

// pinhole focal length in full pixels: the depth map's (the geometry the
// depth was computed with), else DT_DEPTHFOCUS_FPX, else EXIF, else a
// normal lens
static double _f_px(const dt_depth_map_t *map, const dt_image_t *img, const double W, const double H)
{
  if(map->f_px > 0.0f) return map->f_px * W / map->width;
  const char *env = g_getenv("DT_DEPTHFOCUS_FPX");
  if(env && g_ascii_strtod(env, NULL) > 0.0) return g_ascii_strtod(env, NULL);
  if(img->exif_focal_length > 0.0f && img->exif_crop > 0.0f)
    return img->exif_focal_length * img->exif_crop * hypot(W, H) / hypot(36.0, 24.0);
  return 1.2 * fmax(W, H);
}

/* sensor size (mm) along the long side of a W x H image from the EXIF
   crop factor (full frame diagonal / crop); 0 without one */
static double _exif_sensor_width(const dt_image_t *img, const double W, const double H)
{
  if(!(img->exif_crop > 0.0f) || W <= 0.0 || H <= 0.0) return 0.0;
  return hypot(36.0, 24.0) / img->exif_crop * fmax(W, H) / hypot(W, H);
}

/* lens for the full image W x H. Focal length and sensor width (along the
   long side) from the parameters, else from EXIF; a missing one follows
   from the other and the field of view (pinhole focal length f_px) */
static gboolean _lens(const dt_iop_depthfocus_params_t *p,
                      const dt_image_t *img,
                      const dt_depth_map_t *map,
                      const double W,
                      const double H,
                      dt_depthfocus_lens_t *L)
{
  memset(L, 0, sizeof(*L));
  const double longside = fmax(W, H);
  const double f_px = _f_px(map, img, W, H);
  double f_mm = p->focal_length_mm, sensor_mm = p->sensor_width_mm;
  if(f_mm <= 0.0 && sensor_mm <= 0.0)
  {
    f_mm = img->exif_focal_length;
    sensor_mm = _exif_sensor_width(img, W, H);
  }
  if(sensor_mm <= 0.0) sensor_mm = f_mm > 0.0 ? f_mm * longside / f_px : 36.0;
  if(f_mm <= 0.0) f_mm = f_px * sensor_mm / longside;

  L->f = f_mm * 1e-3;
  L->N = p->f_number;
  L->sensor_w = sensor_mm * 1e-3;
  L->width_px = W;
  L->height_px = H;
  L->f_px = f_px;
  L->focus_inv = p->focus_inv;
  L->tilt = p->tilt * M_PI / 180.0;
  L->swing = p->swing * M_PI / 180.0;
  return dt_depthfocus_lens_setup(L) == DT_DEPTHFOCUS_OK;
}

/* ---- pipe --------------------------------------------------------------- */

typedef struct _job_t
{
  dt_iop_depthfocus_global_data_t *gd;
  dt_imgid_t imgid;
  int32_t history_end;
  double iop_order;
  dt_hash_t hash;
  char *model_id;           // NULL: no depth model installed
} _job_t;

static void _job_free(void *data)
{
  _job_t *j = data;
  g_free(j->model_id);
  g_free(j);
}

// the depth model the user chose in the module, or the default (UniDepth
// first, see dt_depth_models()) when that one is not installed; NULL if
// none is. g_free it
static char *_model_choice(void)
{
  GList *ids = dt_depth_models();
  const char *chosen = dt_conf_get_string_const(CONF_MODEL);
  GList *l = g_list_find_custom(ids, chosen, (GCompareFunc)g_strcmp0);
  if(!l) l = ids;
  char *id = l ? g_strdup(l->data) : NULL;
  g_list_free_full(ids, g_free);
  return id;
}

static dt_depth_map_t *_estimate(const _job_t *j, dt_job_t *job, const gint *cancel);

static inline float _step(const dt_dev_pixelpipe_iop_t *piece, const dt_iop_roi_t *roi)
{
  return piece->iscale / roi->scale;
}

// blur and refinement reach in buffer pixels
static int _margin(const dt_iop_depthfocus_data_t *d, const dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi)
{
  const float step = _step(piece, roi);
  const float longside = fmaxf(piece->buf_in.width, piece->buf_in.height) * piece->iscale;
  const float blur = 0.5f * d->max_blur * longside / step;
  const float refine = 2.0f * d->edge_refine * 0.004f * longside / step;
  return (int)ceilf(blur + refine) + 4;
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  memcpy(piece->data, p1, sizeof(dt_iop_depthfocus_params_t));
  const dt_iop_depthfocus_params_t *p = (dt_iop_depthfocus_params_t *)p1;
  GHashTable *masks = self->raster_mask.source.masks;
  // IOP_FLAGS_WRITE_RASTER makes dt_iop_advertise_rastermask() offer the blend
  // mask even when blending is off and there is none
  const uint32_t blend_mode = ((dt_develop_blend_params_t *)piece->blendop_data)->mask_mode;
  if(!(blend_mode & DEVELOP_MASK_ENABLED) || (blend_mode & DEVELOP_MASK_RASTER))
    g_hash_table_remove(masks, GINT_TO_POINTER(BLEND_RASTER_ID));
  g_hash_table_remove(masks, GINT_TO_POINTER(_mask_id));
  if(p->mask_mode != DT_DEPTHFOCUS_MASK_OFF)
  {
    g_hash_table_insert(masks, GINT_TO_POINTER(_mask_id),
                        g_strdup(p->mask_mode == DT_DEPTHFOCUS_MASK_RANGE ? _("depth range")
                                                                           : _("distance from focus plane")));
    // a tile would store a mask of its own size
    piece->process_tiling_ready = FALSE;
  }
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *const roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const int m = _margin(piece->data, piece, roi_in);
  const int fw = MAX(1, (int)(piece->buf_in.width * roi_in->scale + 0.5f));
  const int fh = MAX(1, (int)(piece->buf_in.height * roi_in->scale + 0.5f));
  const int x0 = MAX(roi_out->x - m, 0), y0 = MAX(roi_out->y - m, 0);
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
  // floats per pixel at the peak: input and output 8, rendered copy 4,
  // depth, ellipses and blur 5, renderer 31 (layer coordinate, color,
  // ellipses, composite, source, source ellipses, pull-push fill 7,
  // blurred layer, distance), pyramid level buffers about 13 / 3:
  // about 52 floats, 13 times the 4-float input.
  // OpenCL (depthfocus_cl.h), on the device: input and output images 8,
  // input, depth, ellipses and result buffers 13, renderer 32 (layer
  // coordinate, color, composite, source, source ellipses, blurred layer,
  // distance and its 3 integer scratch planes), pull-push pyramid of two
  // float4 planes about 11, blur levels 13: about 77 floats
  tiling->factor = 13.0f;
  tiling->factor_cl = 19.5f;
  tiling->maxbuf = 1.75f;   // pull-push fill, 7 floats per pixel
  tiling->maxbuf_cl = 1.0f; // float4 planes
  tiling->overhead = 0;
  tiling->overlap = _margin(piece->data, piece, roi_in);
  tiling->align = 1;
}

// false colors from far (0) to near (1), display-referred
static const float _ramp[5][3] = { { 0.40f, 0.20f, 0.60f }, { 0.16f, 0.47f, 0.93f }, { 0.11f, 0.86f, 0.46f },
                                   { 0.98f, 0.73f, 0.20f }, { 0.80f, 0.10f, 0.05f } };

static inline void _ramp_color(const float t, float rgb[3])
{
  const float u = fminf(fmaxf(t, 0.0f), 1.0f) * 4.0f;
  const int i = MIN((int)u, 3);
  const float a = u - i;
  for(int c = 0; c < 3; c++) rgb[c] = _ramp[i][c] * (1.0f - a) + _ramp[i + 1][c] * a;
}

// position on the false color ramp: log depth between the far (0) and
// near (1) ends of the layer range, which spreads distant depths more than
// inverse depth does
static inline void _ramp_range(const float inv_near, const float inv_far, float *z_near, float *log_span)
{
  *z_near = 1.0f / fmaxf(inv_near, 1e-6f);
  const float z_far = 1.0f / fmaxf(inv_far, 1e-3f);
  *log_span = fmaxf(logf(z_far / *z_near), 1e-6f);
}

static void _mask(const dt_iop_depthfocus_data_t *d, const dt_depthfocus_lens_t *L, const float *depth,
                  const int w, const int h, const float x0, const float y0, const float step, float *mask)
{
  const float fe = fmaxf(d->mask_feather, 1e-6f);
  const double pl = sqrt(_df_dot3(L->plane_n, L->plane_n));
  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t i = (size_t)y * w + x;
      float v;
      if(d->mask_mode == DT_DEPTHFOCUS_MASK_RANGE)
        v = depth[i];
      else
      {
        // signed distance from the focus plane, positive beyond it
        double P[3];
        dt_depthfocus_backproject(L, x0 + (x + 0.5) * step, y0 + (y + 0.5) * step, depth[i], P);
        v = (float)((_df_dot3(L->plane_n, P) - L->plane_d) / pl);
        if(L->plane_n[2] < 0.0) v = -v;
      }
      // feathered window [near, far]: smoothstep over the feather width
      const float a = fminf(fmaxf((v - d->mask_near) / fe + 0.5f, 0.0f), 1.0f);
      const float b = fminf(fmaxf((d->mask_far - v) / fe + 0.5f, 0.0f), 1.0f);
      const float sa = a * a * (3.0f - 2.0f * a), sb = b * b * (3.0f - 2.0f * b);
      mask[i] = sa * sb;
    }
}

// the GUI view: anything but the image only in the darkroom's full pipe
static _view_t _view(dt_iop_module_t *self, const dt_dev_pixelpipe_t *pipe)
{
  _view_t view = _VIEW_IMAGE;
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  if(g && self->dev->gui_attached && dt_pipe_is_full(pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    view = g->view_mode;
    dt_iop_gui_leave_critical_section(self);
  }
  return view;
}

// the depth to render with, or NULL if there is none up to date (logged)
static _depth_entry_t *_depth_for_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  dt_dev_pixelpipe_t *pipe = piece->pipe;
  const dt_imgid_t imgid = pipe->image.id;
  const gboolean is_export = pipe->type & DT_DEV_PIXELPIPE_EXPORT;

  _depth_entry_t *e = _depth_acquire(gd, imgid);
  if(is_export)
  {
    // an export renders with the depth the darkroom shows, out of date or
    // not, so that it never differs from what the user saw; only a missing
    // depth is estimated (with the preference) or skips the module
    const dt_hash_t hash = _geometry_hash(self->dev, self->iop_order);
    dt_print(DT_DEBUG_AI, "[depthfocus] image %d: geometry hash %" PRIx64 ", depth %" PRIx64, imgid,
             (uint64_t)hash, e && e->map ? (uint64_t)e->map->hash : (uint64_t)0);
    if(!e && dt_conf_get_bool(CONF_ESTIMATE_ON_EXPORT))
    {
      const _job_t j = { .gd = gd, .imgid = imgid, .history_end = 0, .iop_order = self->iop_order,
                         .hash = hash, .model_id = _model_choice() };
      const gint cancel = 0;
      dt_depth_map_t *map = _estimate(&j, NULL, &cancel);
      g_free(j.model_id);
      if(map)
      {
        _depth_replace(gd, imgid, map);
        e = _depth_acquire(gd, imgid);
      }
    }
    if(!e)
      dt_print(DT_DEBUG_ALWAYS, "[depthfocus] image %d: no depth, module skipped", imgid);
    else if(!e->override && e->map->hash != hash)
      dt_print(DT_DEBUG_ALWAYS,
               "[depthfocus] image %d: depth out of date (geometry changed since it was estimated),"
               " rendered with it as in the darkroom", imgid);
  }
  return e;
}

// buffers of one run, on the host
typedef struct _run_t
{
  dt_depthfocus_lens_t L;
  dt_depthfocus_render_t R;
  float *depth;             // z-depth, depth scale applied
  float *ell;               // blur ellipses, 3 per pixel
  float *sd;                // signed blur diameter
  float fx0, fy0, step;
  double W, H;
} _run_t;

static void _run_free(_run_t *r)
{
  dt_free_align(r->depth);
  dt_free_align(r->ell);
  dt_free_align(r->sd);
}

/* depth on the buffer, refined along the edges of the input (RGBA on the
   host), its blur ellipses and the renderer settings. FALSE if out of
   memory or the focus has no real image (logged) */
static gboolean _prepare(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, const _depth_entry_t *e,
                         const float *const in, const dt_iop_roi_t *const roi_in, _run_t *r)
{
  const dt_iop_depthfocus_data_t *d = piece->data;
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  const dt_depth_map_t *map = e->map;
  const int w = roi_in->width, h = roi_in->height;
  const size_t n = (size_t)w * h;
  memset(r, 0, sizeof(*r));
  r->W = (double)piece->buf_in.width * piece->iscale;
  r->H = (double)piece->buf_in.height * piece->iscale;
  r->step = _step(piece, roi_in);
  r->fx0 = roi_in->x * r->step;
  r->fy0 = roi_in->y * r->step;
  const double W = r->W, H = r->H;
  const float step = r->step;

  if(!_lens(d, &piece->pipe->image, map, W, H, &r->L))
  {
    dt_print(DT_DEBUG_ALWAYS, "[depthfocus] focus distance has no real image");
    return FALSE;
  }
  r->depth = dt_alloc_align_float(n);
  r->ell = dt_alloc_align_float(3 * n);
  r->sd = dt_alloc_align_float(n);
  float *conf = dt_alloc_align_float(n);
  if(!r->depth || !r->ell || !r->sd || !conf)
  {
    dt_free_align(conf);
    _run_free(r);
    return FALSE;
  }

  dt_depthfocus_sample_grid(map->depth, map->width, map->height, (float)W, (float)H, r->fx0, r->fy0, step, w,
                            h, 1, r->depth);
  dt_depthfocus_sample_grid(map->confidence, map->width, map->height, (float)W, (float)H, r->fx0, r->fy0, step,
                            w, h, 0, conf);
  const int radius = (int)lroundf(d->edge_refine * 0.004f * fmaxf(W, H) / step);
  dt_depthfocus_refine_depth(in, conf, w, h, radius, 1e-3f, r->depth);
  dt_free_align(conf);

  dt_depthfocus_blur_map(&r->L, r->depth, d->depth_scale, w, h, r->fx0, r->fy0, step, r->ell, r->sd);
  for(size_t i = 0; i < n; i++) r->depth[i] *= d->depth_scale;

  dt_depthfocus_render_t *R = &r->R;
  R->width = w;
  R->height = h;
  R->layers = d->quality;
  _layer_range(gd, (_depth_entry_t *)e, d->depth_scale, &R->inv_near, &R->inv_far);
  R->blades = d->blades;
  R->blade_rotation = d->blade_rotation * M_PI / 180.0f;
  R->cat_eye = d->cat_eye;
  R->frame_x0 = r->fx0;
  R->frame_y0 = r->fy0;
  R->frame_step = step;
  R->frame_cx = 0.5f * W;
  R->frame_cy = 0.5f * H;
  R->frame_half_diag = 0.5f * hypot(W, H);
  R->highlight_boost = d->highlight_boost;
  R->highlight_threshold = d->highlight_threshold;
  R->max_diameter = d->max_blur * fmaxf(W, H) / step;
  return TRUE;
}

// raster mask from the run's depth, cropped to roi_out
static void _raster_mask(dt_dev_pixelpipe_iop_t *piece, const _run_t *r, const dt_iop_roi_t *const roi_in,
                         const dt_iop_roi_t *const roi_out)
{
  const dt_iop_depthfocus_data_t *d = piece->data;
  if(d->mask_mode == DT_DEPTHFOCUS_MASK_OFF || !dt_iop_is_raster_mask_stored(piece, _mask_id))
  {
    g_hash_table_remove(piece->raster_masks, GINT_TO_POINTER(_mask_id));
    return;
  }
  const int w = roi_in->width, h = roi_in->height;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  float *mask = dt_alloc_align_float((size_t)roi_out->width * roi_out->height);
  float *full = dt_alloc_align_float((size_t)w * h);
  if(mask && full)
  {
    _mask(d, &r->L, r->depth, w, h, r->fx0, r->fy0, r->step, full);
    for(int y = 0; y < roi_out->height; y++)
      memcpy(mask + (size_t)y * roi_out->width, full + (size_t)(y + oy) * w + ox,
             sizeof(float) * roi_out->width);
    g_hash_table_replace(piece->raster_masks, GINT_TO_POINTER(_mask_id), mask);
    mask = NULL;
  }
  else
    g_hash_table_remove(piece->raster_masks, GINT_TO_POINTER(_mask_id));
  dt_free_align(mask);
  dt_free_align(full);
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  dt_dev_pixelpipe_t *pipe = piece->pipe;

  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in, roi_out))
    return;

  _depth_entry_t *e = _depth_for_pipe(self, piece);
  if(!e)
  {
    dt_iop_copy_image_roi(ovoid, ivoid, 4, roi_in, roi_out);
    g_hash_table_remove(piece->raster_masks, GINT_TO_POINTER(_mask_id));
    return;
  }

  const int w = roi_in->width, h = roi_in->height;
  const size_t n = (size_t)w * h;
  _run_t r;
  float *tmp = NULL;
  if(!_prepare(self, piece, e, (const float *)ivoid, roi_in, &r) || !(tmp = dt_alloc_align_float(4 * n)))
  {
    dt_iop_copy_image_roi(ovoid, ivoid, 4, roi_in, roi_out);
    g_hash_table_remove(piece->raster_masks, GINT_TO_POINTER(_mask_id));
    goto cleanup;
  }
  const float *depth = r.depth, *sd = r.sd;
  dt_depthfocus_render((const float *)ivoid, r.depth, r.ell, &r.R, tmp);

  const _view_t view = _view(self, pipe);
  if(view == _VIEW_DEPTH)
  {
    float z_near, log_span;
    _ramp_range(r.R.inv_near, r.R.inv_far, &z_near, &log_span);
    DT_OMP_FOR()
    for(size_t i = 0; i < n; i++)
    {
      float rgb[3];
      _ramp_color(1.0f - logf(fmaxf(depth[i], 1e-6f) / z_near) / log_span, rgb);
      // display-referred ramp to linear, mid gray around 0.18
      for(int c = 0; c < 3; c++) tmp[4 * i + c] = powf(rgb[c], 2.2f);
    }
    pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;
  }
  else if(view == _VIEW_FOCUS)
  {
    // in focus: blur below the circle of confusion of the depth of field
    // in the info line, or below one pixel at the current zoom if that is
    // larger (sd is in buffer pixels)
    const float coc = fmaxf((float)(hypot(r.W, r.H) / COC_DIAGONAL) / r.step, 1.0f);
    DT_OMP_FOR()
    for(size_t i = 0; i < n; i++)
      if(fabsf(sd[i]) < coc)
      {
        float *o = tmp + 4 * i;
        const float Y = fmaxf(0.2126f * o[0] + 0.7152f * o[1] + 0.0722f * o[2], 0.05f);
        o[0] = 0.5f * o[0];
        o[1] = 0.5f * o[1] + 0.5f * Y * 1.6f;
        o[2] = 0.5f * o[2] + 0.1f * Y;
      }
  }

  // crop to roi_out
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  DT_OMP_FOR()
  for(int y = 0; y < roi_out->height; y++)
    memcpy((float *)ovoid + (size_t)4 * y * roi_out->width, tmp + 4 * ((size_t)(y + oy) * w + ox),
           sizeof(float) * 4 * roi_out->width);

  _raster_mask(piece, &r, roi_in, roi_out);

cleanup:
  _run_free(&r);
  dt_free_align(tmp);
  _depth_release(gd, e);
}

#ifdef HAVE_OPENCL
/* backend of depthfocus_cl.h on darktable's OpenCL wrappers */
typedef struct _dtcl_t
{
  int devid;
  const int *kernels;
} _dtcl_t;

static void *_dtcl_alloc(void *c, const size_t bytes)
{
  return dt_opencl_alloc_device_buffer(((_dtcl_t *)c)->devid, bytes);
}

static void _dtcl_release(void *c, void *mem)
{
  dt_opencl_release_mem_object(mem);
}

static int _dtcl_write(void *c, void *mem, const void *host, const size_t bytes)
{
  return dt_opencl_write_buffer_to_device(((_dtcl_t *)c)->devid, (void *)host, mem, 0, bytes, TRUE);
}

static int _dtcl_read(void *c, void *mem, void *host, const size_t bytes)
{
  return dt_opencl_read_buffer_from_device(((_dtcl_t *)c)->devid, host, mem, 0, bytes, TRUE);
}

static int _dtcl_run(void *c, const int kernel, const size_t gx, const size_t gy, const size_t *local,
                     const int nargs, const dt_depthfocus_cl_arg_t *args)
{
  const _dtcl_t *b = c;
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
  // 1D kernels index by x only: rounding a height of 1 up would run every
  // item several times, and "over" or the counters would add up repeatedly
  const size_t sizes[2] = { ROUNDUPDWD(gx, devid), gy == 1 ? 1 : ROUNDUPDHT(gy, devid) };
  return dt_opencl_enqueue_kernel_2d(devid, k, sizes);
}

/* the image view on the device; the depth and in-focus views of the
   darkroom fall back to process(). The depth refinement and blur map run
   on the host (2 % of the CPU time at full size), with the input read
   back as their guide */
int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  const int devid = piece->pipe->devid;
  if(_view(self, piece->pipe) != _VIEW_IMAGE) return DT_OPENCL_PROCESS_CL;

  const int w = roi_in->width, h = roi_in->height;
  const size_t n = (size_t)w * h;
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  const size_t origin_out[] = { 0, 0, 0 };
  const size_t region_out[] = { roi_out->width, roi_out->height, 1 };

  _depth_entry_t *e = _depth_for_pipe(self, piece);
  if(!e)
  {
    g_hash_table_remove(piece->raster_masks, GINT_TO_POINTER(_mask_id));
    const size_t origin_in[] = { ox, oy, 0 };
    return dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, origin_in, origin_out, region_out);
  }

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  _run_t r = { 0 };
  float *in = dt_alloc_align_float(4 * n), *ell4 = dt_alloc_align_float(4 * n);
  cl_mem dev_buf = NULL, dev_depth = NULL, dev_ell = NULL, dev_res = NULL;
  if(!in || !ell4) goto cleanup;
  err = dt_opencl_copy_image_to_host(devid, in, dev_in, w, h, sizeof(float) * 4);
  if(err != CL_SUCCESS) goto cleanup;
  if(!_prepare(self, piece, e, in, roi_in, &r))
  {
    // as process(): the input unchanged
    err = CL_SUCCESS;
    g_hash_table_remove(piece->raster_masks, GINT_TO_POINTER(_mask_id));
    const size_t origin_in[] = { ox, oy, 0 };
    err = dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, origin_in, origin_out, region_out);
    goto cleanup;
  }
  for(size_t i = 0; i < n; i++)
  {
    for(int c = 0; c < 3; c++) ell4[4 * i + c] = r.ell[3 * i + c];
    ell4[4 * i + 3] = 0.0f;
  }

  err = DT_OPENCL_DEFAULT_ERROR;
  dev_buf = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * n);
  dev_depth = dt_opencl_alloc_device_buffer(devid, sizeof(float) * n);
  dev_ell = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * n);
  dev_res = dt_opencl_alloc_device_buffer(devid, sizeof(float) * 4 * roi_out->width * roi_out->height);
  if(!dev_buf || !dev_depth || !dev_ell || !dev_res) goto cleanup;
  const size_t origin[] = { 0, 0, 0 };
  const size_t region[] = { w, h, 1 };
  err = dt_opencl_enqueue_copy_image_to_buffer(devid, dev_in, dev_buf, origin, region, 0);
  if(err != CL_SUCCESS) goto cleanup;
  err = dt_opencl_write_buffer_to_device(devid, r.depth, dev_depth, 0, sizeof(float) * n, TRUE);
  if(err != CL_SUCCESS) goto cleanup;
  err = dt_opencl_write_buffer_to_device(devid, ell4, dev_ell, 0, sizeof(float) * 4 * n, TRUE);
  if(err != CL_SUCCESS) goto cleanup;

  const _dtcl_t ctx = { devid, gd->kernels };
  const dt_depthfocus_cl_backend_t B = { (void *)&ctx, _dtcl_alloc, _dtcl_release, _dtcl_write, _dtcl_read,
                                         _dtcl_run };
  err = dt_depthfocus_cl_render(&B, dev_buf, dev_depth, dev_ell, &r.R, dev_res, roi_out->width,
                                roi_out->height, ox, oy);
  if(err != CL_SUCCESS)
  {
    if(err == -1) err = DT_OPENCL_DEFAULT_ERROR;
    goto cleanup;
  }
  err = dt_opencl_enqueue_copy_buffer_to_image(devid, dev_res, dev_out, 0, origin_out, region_out);
  if(err != CL_SUCCESS) goto cleanup;

  _raster_mask(piece, &r, roi_in, roi_out);

cleanup:
  dt_opencl_release_mem_object(dev_buf);
  dt_opencl_release_mem_object(dev_depth);
  dt_opencl_release_mem_object(dev_ell);
  dt_opencl_release_mem_object(dev_res);
  dt_free_align(in);
  dt_free_align(ell4);
  _run_free(&r);
  _depth_release(gd, e);
  return err;
}
#endif

void reload_defaults(dt_iop_module_t *self)
{
  // the lens from EXIF as the visible default; 0 (no EXIF) still means
  // "from EXIF or the depth model's field of view" in _lens()
  dt_iop_depthfocus_params_t *d = self->default_params;
  const dt_image_t *img = &self->dev->image_storage;
  const double W = img->p_width > 0 ? img->p_width : img->width;
  const double H = img->p_height > 0 ? img->p_height : img->height;
  d->focal_length_mm = img->exif_focal_length > 0.0f ? img->exif_focal_length : 0.0f;
  d->sensor_width_mm = (float)_exif_sensor_width(img, W, H);
}

void init_global(dt_iop_module_so_t *self)
{
  dt_iop_depthfocus_global_data_t *gd = g_new0(dt_iop_depthfocus_global_data_t, 1);
  g_mutex_init(&gd->lock);
  gd->running = g_hash_table_new(g_direct_hash, g_direct_equal);
  const int program = 55; // depthfocus.cl, from programs.conf
  for(int k = 0; k < DT_DEPTHFOCUS_CL_COUNT; k++)
    gd->kernels[k] = dt_opencl_create_kernel(program, dt_depthfocus_cl_kernel_names[k]);
  self->data = gd;
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_depthfocus_global_data_t *gd = self->data;
  g_list_free_full(gd->entries, (GDestroyNotify)_entry_free);
  g_hash_table_destroy(gd->running);
  for(int k = 0; k < DT_DEPTHFOCUS_CL_COUNT; k++) dt_opencl_free_kernel(gd->kernels[k]);
  g_mutex_clear(&gd->lock);
  g_free(gd);
  self->data = NULL;
}

/* ---- depth estimation job ---------------------------------------------- */

/* render the module input of the whole image as the models expect it:
   display-referred sRGB, at the depth grid size. The pipe runs to the end
   (tone mapping included) with every depthfocus instance and the
   distortion modules after this one disabled, so its geometry is the
   module input's. Returns RGBA, or NULL */
static float *_render_input(const dt_imgid_t imgid, const int32_t history_end, const double iop_order,
                            int *gw, int *gh, int *full_w, int *full_h, dt_image_t *img)
{
  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, imgid);
  // the database's history may lag behind the darkroom (see object.c)
  if(history_end > 0 && history_end > dev.history_end) dev.history_end = history_end;
  *img = dev.image_storage;

  dt_mipmap_buffer_t buf;
  dt_mipmap_cache_get(&buf, imgid, DT_MIPMAP_FULL, DT_MIPMAP_BLOCKING, 'r');
  float *out = NULL;
  dt_dev_pixelpipe_t pipe;
  if(!buf.buf || !buf.width || !buf.height
     || !dt_dev_pixelpipe_init_export(&pipe, buf.width, buf.height, IMAGEIO_FLOAT, FALSE))
  {
    dt_mipmap_cache_release(&buf);
    dt_dev_cleanup(&dev);
    return NULL;
  }
  // order as the export code: resync, input, nodes, synch
  // (src/common/ai/restore_raw_linear.c)
  dt_ioppr_resync_modules_order(&dev);
  dt_dev_pixelpipe_set_icc(&pipe, DT_COLORSPACE_SRGB, NULL, DT_INTENT_PERCEPTUAL);
  dt_dev_pixelpipe_set_input(&pipe, &dev, (float *)buf.buf, buf.width, buf.height, buf.iscale);
  dt_dev_pixelpipe_create_nodes(&pipe, &dev);
  dt_dev_pixelpipe_synch_all(&pipe, &dev);
  for(GList *l = pipe.nodes; l; l = g_list_next(l))
  {
    dt_dev_pixelpipe_iop_t *piece = l->data;
    if(dt_iop_module_is(piece->module, "depthfocus")
       || (piece->module->iop_order > iop_order && (piece->module->operation_tags() & IOP_TAG_DISTORT)))
      piece->enabled = FALSE;
  }
  dt_dev_pixelpipe_get_dimensions(&pipe, &dev, pipe.iwidth, pipe.iheight, &pipe.processed_width,
                                  &pipe.processed_height);
  *full_w = pipe.processed_width;
  *full_h = pipe.processed_height;
  dt_depth_grid_size(*full_w, *full_h, gw, gh);
  const double scale = (double)*gw / *full_w;
  dt_dev_pixelpipe_process_no_gamma(&pipe, &dev, 0, 0, *gw, *gh, scale);
  if(pipe.backbuf && pipe.backbuf_width == *gw && pipe.backbuf_height == *gh)
  {
    const size_t np = (size_t)*gw * *gh * 4;
    out = dt_alloc_align_float(np);
    if(out)
      for(size_t i = 0; i < np; i++) out[i] = CLAMP(((const float *)pipe.backbuf)[i], 0.0f, 1.0f);
  }
  else
    dt_print(DT_DEBUG_ALWAYS, "[depthfocus] rendering the input failed (%dx%d, got %dx%d)", *gw, *gh,
             pipe.backbuf_width, pipe.backbuf_height);
  dt_dev_pixelpipe_cleanup(&pipe);
  dt_mipmap_cache_release(&buf);
  dt_dev_cleanup(&dev);
  return out;
}

static gboolean _cancelled(dt_job_t *job, const gint *cancel)
{
  return g_atomic_int_get(cancel) || (job && dt_control_job_get_state(job) == DT_JOB_STATE_CANCELLED);
}

/* estimate and cache the depth of an image. A cancel (the flag, or the
   job's progress bar) is checked between the stages: an inference itself
   cannot be interrupted */
static dt_depth_map_t *_estimate(const _job_t *j, dt_job_t *job, const gint *cancel)
{
  if(job)
  {
    dt_control_job_set_progress_message(job, _("depth: rendering image"));
    dt_control_job_set_progress(job, 0.05);
  }
  int gw = 0, gh = 0, W = 0, H = 0;
  dt_image_t img;
  float *rgb = _render_input(j->imgid, j->history_end, j->iop_order, &gw, &gh, &W, &H, &img);
  if(!rgb || _cancelled(job, cancel))
  {
    dt_free_align(rgb);
    return NULL;
  }

  // the EXIF focal length fixes the metric scale for both model families
  float f_px_grid = 0.0f;
  if(img.exif_focal_length > 0.0f && img.exif_crop > 0.0f)
    f_px_grid = img.exif_focal_length * img.exif_crop * hypot(W, H) / hypot(36.0, 24.0) * gw / W;

  if(job)
  {
    dt_control_job_set_progress_message(job, _("depth: loading model"));
    dt_control_job_set_progress(job, 0.2);
  }
  dt_ai_environment_t *env = dt_ai_env_init(NULL);
  double need_mb = 0.0, free_mb = 0.0;
  const gboolean fits = env && j->model_id && dt_depth_plan_memory(env, j->model_id, &need_mb, &free_mb);
  dt_depth_context_t *ctx = fits ? dt_depth_load(env, j->model_id) : NULL;
  dt_depth_map_t *map = NULL;
  if(ctx && !_cancelled(job, cancel))
  {
    if(job)
    {
      dt_control_job_set_progress_message(job, _("depth: estimating (%s)"), dt_depth_model_id(ctx));
      dt_control_job_set_progress(job, 0.4);
    }
    map = dt_depth_estimate(ctx, rgb, gw, gh, 4, f_px_grid, cancel);
    if(!map && !_cancelled(job, cancel) && dt_ai_env_get_provider(env) != DT_AI_PROVIDER_CPU)
    {
      // accelerated inference failed: retry on the CPU, as the object mask
      dt_print(DT_DEBUG_AI, "[depthfocus] estimation failed, retrying on the CPU");
      dt_depth_free(ctx);
      dt_ai_env_set_provider(env, DT_AI_PROVIDER_CPU);
      ctx = dt_depth_load(env, j->model_id);
      if(ctx) map = dt_depth_estimate(ctx, rgb, gw, gh, 4, f_px_grid, cancel);
    }
  }
  else if(!env)
    dt_control_log(_("depth focus: AI features are disabled, enable them in preferences > AI"));
  else if(!fits && need_mb > 0.0)
    dt_control_log(_("depth focus: not enough memory for the depth model, %.1f GB needed and %.1f GB free;"
                     " close other applications or choose a smaller model"),
                   (need_mb + DT_AI_MEMORY_MARGIN_MB) / 1024.0, free_mb / 1024.0);
  else if(!ctx && j->model_id)
    dt_control_log(_("depth focus: cannot load the depth model '%s', start darktable with -d ai for details"),
                   j->model_id);
  else if(!ctx)
    dt_control_log(_("depth focus: no depth model, install one in preferences > AI"));
  dt_depth_free(ctx);
  if(env) dt_ai_env_destroy(env);
  dt_free_align(rgb);
  if(map && _cancelled(job, cancel))
  {
    dt_depth_map_free(map);
    map = NULL;
  }
  if(!map) return NULL;

  map->full_width = W;
  map->full_height = H;
  map->hash = j->hash;
  dt_depth_cache_save(map, j->imgid);
  return map;
}

static gboolean _estimate_done_idle(gpointer data);

static int32_t _estimate_job_run(dt_job_t *job)
{
  _job_t *j = dt_control_job_get_params(job);
  const gint cancel = 0;
  dt_depth_map_t *map = _estimate(j, job, &cancel);
  if(map)
  {
    dt_print(DT_DEBUG_AI, "[depthfocus] image %d: depth %dx%d from %s in %.1f s", j->imgid, map->width,
             map->height, map->model_id, map->seconds);
    _depth_replace(j->gd, j->imgid, map);
  }
  g_mutex_lock(&j->gd->lock);
  g_hash_table_remove(j->gd->running, GINT_TO_POINTER(j->imgid));
  g_mutex_unlock(&j->gd->lock);
  g_idle_add(_estimate_done_idle, GINT_TO_POINTER(j->imgid));
  return 0;
}

static void _start_estimation(dt_iop_module_t *self)
{
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  const dt_imgid_t imgid = self->dev->image_storage.id;
  g_mutex_lock(&gd->lock);
  const gboolean running = g_hash_table_contains(gd->running, GINT_TO_POINTER(imgid));
  if(!running) g_hash_table_add(gd->running, GINT_TO_POINTER(imgid));
  g_mutex_unlock(&gd->lock);
  if(running) return;

  // the job loads the image from the database: write the current edits
  dt_dev_write_history(self->dev);
  _job_t *j = g_new0(_job_t, 1);
  j->gd = gd;
  j->imgid = imgid;
  j->history_end = self->dev->history_end;
  j->iop_order = self->iop_order;
  j->hash = _geometry_hash(self->dev, self->iop_order);
  j->model_id = _model_choice();
  dt_job_t *job = dt_control_job_create(_estimate_job_run, "depth focus: estimate depth");
  dt_control_job_set_params(job, j, _job_free);
  dt_control_job_add_progress(job, _("estimating depth"), TRUE);
  dt_control_add_job(DT_JOB_QUEUE_USER_BG, job);
}

/* ---- GUI ---------------------------------------------------------------- */

static void _update_info(dt_iop_module_t *self);

static gboolean _estimate_done_idle(gpointer data)
{
  const dt_imgid_t imgid = GPOINTER_TO_INT(data);
  dt_develop_t *dev = darktable.develop;
  if(!dev || !dev->gui_attached || dev->image_storage.id != imgid) return G_SOURCE_REMOVE;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *m = l->data;
    if(dt_iop_module_is(m, "depthfocus") && m->gui_data)
    {
      _update_info(m);
      dt_iop_refresh_all(m);
    }
  }
  return G_SOURCE_REMOVE;
}

static float _focus_to_slider(const float focus_inv)
{
  return focus_inv > 1.0f / FOCUS_MAX_M ? CLAMP(1.0f / focus_inv, FOCUS_MIN_M, FOCUS_MAX_M) : FOCUS_MAX_M;
}

static void _focus_changed(GtkWidget *slider, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_depthfocus_params_t *p = self->params;
  const float m = dt_bauhaus_slider_get(slider);
  p->focus_inv = m >= FOCUS_MAX_M ? 0.0f : 1.0f / m;
  _update_info(self);
  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void _estimate_clicked(GtkButton *button, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  if(!self->enabled)
  {
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), TRUE);
    dt_dev_add_history_item(darktable.develop, self, TRUE);
  }
  _start_estimation(self);
  _update_info(self);
}

static void _set_pick(dt_iop_module_t *self, const _pick_t pick)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  g->pick = pick;
  g->npoints = 0;
  ++darktable.gui->reset;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->pick_focus), pick == _PICK_FOCUS);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->pick_plane), pick == _PICK_PLANE);
  --darktable.gui->reset;
  if(pick != _PICK_NONE) dt_iop_request_focus(self);
  dt_control_change_cursor(pick != _PICK_NONE ? "crosshair" : "default");
  dt_control_queue_redraw_center();
}

static void _pick_toggled(GtkToggleButton *button, dt_iop_module_t *self)
{
  if(darktable.gui->reset) return;
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  const _pick_t which = GTK_WIDGET(button) == g->pick_focus ? _PICK_FOCUS : _PICK_PLANE;
  _set_pick(self, gtk_toggle_button_get_active(button) ? which : _PICK_NONE);
}

// the view buttons act as radio buttons: exactly one stays pressed
static void _view_toggled(GtkToggleButton *button, dt_iop_module_t *self)
{
  if(darktable.gui->reset) return;
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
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

// depth at normalized module coordinates (u, v): median of the 5 x 5 grid
// cells around it, robust at edges
static gboolean _depth_at(const dt_depth_map_t *map, const float u, const float v, float *z)
{
  const int cx = (int)(u * map->width), cy = (int)(v * map->height);
  float vals[25];
  int k = 0;
  for(int dy = -2; dy <= 2; dy++)
    for(int dx = -2; dx <= 2; dx++)
    {
      const int x = cx + dx, y = cy + dy;
      if(x >= 0 && y >= 0 && x < map->width && y < map->height) vals[k++] = map->depth[(size_t)y * map->width + x];
    }
  if(!k) return FALSE;
  qsort(vals, k, sizeof(float), _df_cmp_float);
  *z = vals[k / 2];
  return *z > 0.0f;
}

static gboolean _screen_to_module(dt_iop_module_t *self, const float x, const float y, float *u, float *v)
{
  float wd, ht;
  if(!dt_dev_get_preview_size(self->dev, &wd, &ht)) return FALSE;
  float pts[2] = { x * wd, y * ht };
  dt_dev_distort_backtransform_plus(self->dev, self->dev->preview_pipe, self->iop_order,
                                    DT_DEV_TRANSFORM_DIR_FORW_EXCL, pts, 1);
  const dt_dev_pixelpipe_iop_t *piece = dt_dev_distort_get_iop_pipe(self->dev, self->dev->preview_pipe, self);
  if(!piece || piece->buf_in.width < 1 || piece->buf_in.height < 1) return FALSE;
  *u = pts[0] / piece->buf_in.width;
  *v = pts[1] / piece->buf_in.height;
  return *u >= 0.0f && *v >= 0.0f && *u <= 1.0f && *v <= 1.0f;
}

static void _apply_picks(dt_iop_module_t *self)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  dt_iop_depthfocus_params_t *p = self->params;
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  _depth_entry_t *e = _depth_acquire(gd, self->dev->image_storage.id);
  if(!e)
  {
    dt_control_log(_("depth focus: estimate the depth first"));
    _set_pick(self, _PICK_NONE);
    return;
  }
  const dt_depth_map_t *map = e->map;
  const double W = map->full_width > 0 ? map->full_width : map->width;
  const double H = map->full_height > 0 ? map->full_height : map->height;
  dt_depthfocus_lens_t L;
  gboolean ok = _lens(p, &self->dev->image_storage, map, W, H, &L);
  gboolean changed = FALSE;
  double P[3][3];
  for(int k = 0; k < g->npoints && ok; k++)
  {
    float z;
    ok = _depth_at(map, g->points[k][0], g->points[k][1], &z);
    if(ok) dt_depthfocus_backproject(&L, g->points[k][0] * W, g->points[k][1] * H, z * p->depth_scale, P[k]);
  }

  if(!ok)
  {
    dt_control_log(_("depth focus: no depth at this point"));
    g->npoints = 0;
  }
  else if(g->pick == _PICK_FOCUS)
  {
    double inv;
    if(!dt_depthfocus_focus_through(&L, P[0], &inv))
    {
      p->focus_inv = inv;
      changed = TRUE;
    }
    else
      dt_control_log(_("depth focus: this point cannot be focused"));
    _set_pick(self, _PICK_FOCUS);   // stay in the mode for further clicks
  }
  else if(g->pick == _PICK_PLANE)
  {
    const dt_depthfocus_status_t st = dt_depthfocus_solve_3points(&L, P[0], P[1], P[2], MAX_TILT_DEG * M_PI / 180.0);
    if(st == DT_DEPTHFOCUS_OK)
    {
      p->focus_inv = L.focus_inv;
      p->tilt = L.tilt * 180.0 / M_PI;
      p->swing = L.swing * 180.0 / M_PI;
      changed = TRUE;
    }
    else
      dt_control_log("%s", st == DT_DEPTHFOCUS_DEGENERATE ? _("depth focus: the points are on a line")
                         : st == DT_DEPTHFOCUS_TILT_RANGE ? _("depth focus: this plane needs more than 15° of tilt or swing")
                                                          : _("depth focus: no lens orientation focuses on this plane"));
    _set_pick(self, _PICK_NONE);
  }
  _depth_release(gd, e);
  if(!changed) return;

  ++darktable.gui->reset;
  dt_bauhaus_slider_set(g->focus, _focus_to_slider(p->focus_inv));
  dt_bauhaus_slider_set(g->tilt, p->tilt);
  dt_bauhaus_slider_set(g->swing, p->swing);
  --darktable.gui->reset;
  _update_info(self);
  dt_dev_add_history_item(darktable.develop, self, TRUE);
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
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  if(!g || g->pick == _PICK_NONE) return 0;
  if(which == GDK_BUTTON_SECONDARY)
  {
    _set_pick(self, _PICK_NONE);
    return 1;
  }
  if(which != GDK_BUTTON_PRIMARY || type == GDK_2BUTTON_PRESS) return 1;
  float u, v;
  if(!_screen_to_module(self, x, y, &u, &v) || g->npoints >= 3) return 1;
  g->points[g->npoints][0] = u;
  g->points[g->npoints][1] = v;
  g->npoints++;
  if(g->pick == _PICK_FOCUS || g->npoints == 3) _apply_picks(self);
  dt_control_queue_redraw_center();
  return 1;
}

void gui_post_expose(dt_iop_module_t *self,
                     cairo_t *cr,
                     const float wd,
                     const float ht,
                     const float pzx,
                     const float pzy,
                     const float zoom_scale)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  if(!g) return;

  // picked points of the 3-point mode
  if(g->pick == _PICK_PLANE && g->npoints > 0)
  {
    const dt_dev_pixelpipe_iop_t *piece = dt_dev_distort_get_iop_pipe(self->dev, self->dev->preview_pipe, self);
    if(piece)
    {
      float pts[6];
      for(int k = 0; k < g->npoints; k++)
      {
        pts[2 * k] = g->points[k][0] * piece->buf_in.width;
        pts[2 * k + 1] = g->points[k][1] * piece->buf_in.height;
      }
      dt_dev_distort_transform_plus(self->dev, self->dev->preview_pipe, self->iop_order,
                                    DT_DEV_TRANSFORM_DIR_FORW_EXCL, pts, g->npoints);
      const double r = DT_PIXEL_APPLY_DPI(6.0) / zoom_scale;
      cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(2.0) / zoom_scale);
      for(int k = 0; k < g->npoints; k++)
      {
        cairo_arc(cr, pts[2 * k], pts[2 * k + 1], r, 0.0, 2.0 * M_PI);
        dt_draw_set_color_overlay(cr, TRUE, 1.0);
        cairo_stroke(cr);
      }
    }
  }

  // legend of the depth map view, in the image's top left corner. The
  // darkroom clips to the image, and the image spans wd x ht here
  if(g->view_mode == _VIEW_DEPTH)
  {
    dt_iop_depthfocus_global_data_t *gd = self->global_data;
    const dt_iop_depthfocus_params_t *p = self->params;
    _depth_entry_t *e = _depth_acquire(gd, self->dev->image_storage.id);
    if(!e) return;
    float inv_near, inv_far, z_near, log_span;
    _layer_range(gd, e, p->depth_scale, &inv_near, &inv_far);
    _depth_release(gd, e);
    _ramp_range(inv_near, inv_far, &z_near, &log_span);

    const double u = 1.0 / zoom_scale;
    const double bw = DT_PIXEL_APPLY_DPI(16.0) * u, bh = DT_PIXEL_APPLY_DPI(200.0) * u;
    const double x0 = DT_PIXEL_APPLY_DPI(16.0) * u, y0 = DT_PIXEL_APPLY_DPI(16.0) * u;
    for(int i = 0; i < 100; i++)
    {
      float rgb[3];
      _ramp_color(1.0f - i / 99.0f, rgb);   // near at the top
      cairo_set_source_rgb(cr, rgb[0], rgb[1], rgb[2]);
      cairo_rectangle(cr, x0, y0 + bh * i / 100.0, bw, bh / 100.0 + u);
      cairo_fill(cr);
    }
    cairo_set_font_size(cr, DT_PIXEL_APPLY_DPI(12.0) * u);
    for(int k = 0; k <= 4; k++)
    {
      char text[32];
      snprintf(text, sizeof(text), "%.3g m", z_near * expf(log_span * k / 4.0f));
      const double tx = x0 + bw + DT_PIXEL_APPLY_DPI(5.0) * u;
      const double ty = y0 + bh * k / 4.0 + DT_PIXEL_APPLY_DPI(4.0) * u;
      cairo_set_source_rgb(cr, 0.0, 0.0, 0.0);
      cairo_move_to(cr, tx + u, ty + u);
      cairo_show_text(cr, text);
      cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
      cairo_move_to(cr, tx, ty);
      cairo_show_text(cr, text);
    }
  }
}

static void _update_info(dt_iop_module_t *self)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  dt_iop_depthfocus_global_data_t *gd = self->global_data;
  const dt_iop_depthfocus_params_t *p = self->params;
  if(!g) return;
  const dt_imgid_t imgid = self->dev->image_storage.id;

  g_mutex_lock(&gd->lock);
  const gboolean running = g_hash_table_contains(gd->running, GINT_TO_POINTER(imgid));
  g_mutex_unlock(&gd->lock);

  _depth_entry_t *e = _depth_acquire(gd, imgid);
  gchar *status;
  if(running)
    status = g_strdup(_("estimating depth..."));
  else if(!e)
    status = g_strdup(_("no depth: press estimate depth"));
  else if(e->override)
    status = g_strdup(_("depth from DT_DEPTHFOCUS_DEPTH"));
  else
  {
    const gboolean stale = e->map->hash != _geometry_hash(self->dev, self->iop_order);
    char *chosen = _model_choice();
    const gboolean other = chosen && strcmp(chosen, e->map->model_id);
    g_free(chosen);
    status = g_strdup_printf(_("%s, %.1f s%s%s"), e->map->model_id, e->map->seconds,
                             stale ? _("\ndepth out of date (geometry changed): recompute") : "",
                             other ? _("\nrecompute to use the selected model") : "");
  }
  gtk_label_set_text(GTK_LABEL(g->status), status);
  g_free(status);
  gtk_button_set_label(GTK_BUTTON(g->estimate), e ? _("recompute depth") : _("estimate depth"));
  gtk_widget_set_sensitive(g->estimate, !running);

  gchar *info = NULL;
  if(e)
  {
    const dt_depth_map_t *map = e->map;
    const double W = map->full_width > 0 ? map->full_width : map->width;
    const double H = map->full_height > 0 ? map->full_height : map->height;
    dt_depthfocus_lens_t L;
    if(_lens(p, &self->dev->image_storage, map, W, H, &L))
    {
      GString *s = g_string_new(NULL);
      if(p->focus_inv > 0.0f)
        g_string_append_printf(s, _("focus %.3g m"), 1.0 / p->focus_inv);
      else if(p->focus_inv == 0.0f)
        g_string_append(s, _("focus at infinity"));
      else
        g_string_append_printf(s, _("focus plane meets the axis %.3g m behind the camera"), -1.0 / p->focus_inv);
      g_string_append_printf(s, _(", lens %.0f mm, sensor %.1f mm"), L.f * 1e3, L.sensor_w * 1e3);
      if(p->tilt == 0.0f && p->swing == 0.0f && p->focus_inv > 0.0f)
      {
        double near, far;
        dt_depthfocus_dof(&L, hypot(W, H) / COC_DIAGONAL, &near, &far);
        g_string_append_printf(s, _("\ndepth of field %.3g m to "), near);
        if(isfinite(far))
          g_string_append_printf(s, _("%.3g m"), far);
        else
          g_string_append(s, _("infinity"));
      }
      if(isfinite(L.hinge))
        g_string_append_printf(s, _("\nhinge distance %.3g m, focus plane at %.1f° to the sensor"), L.hinge,
                               L.plane_angle * 180.0 / M_PI);
      info = g_string_free(s, FALSE);
    }
    else
      info = g_strdup(_("this focus distance has no real image"));
  }
  gtk_label_set_text(GTK_LABEL(g->info), info ? info : "");
  g_free(info);
  _depth_release(gd, e);
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  const dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  const dt_iop_depthfocus_params_t *p = self->params;
  const gboolean mask = p->mask_mode != DT_DEPTHFOCUS_MASK_OFF;
  gtk_widget_set_visible(g->mask_near, mask);
  gtk_widget_set_visible(g->mask_far, mask);
  gtk_widget_set_visible(g->mask_feather, mask);
  _update_info(self);
}

// list the installed depth models; models can be installed or removed in
// preferences while the module is open
static void _models_populate(dt_iop_module_t *self)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  GList *ids = dt_depth_models();
  char *chosen = _model_choice();
  ++darktable.gui->reset;
  dt_bauhaus_combobox_clear(g->model);
  int pos = 0, sel = 0;
  for(GList *l = ids; l; l = g_list_next(l), pos++)
  {
    dt_ai_model_t *m = dt_ai_models_get_by_id(l->data);
    dt_bauhaus_combobox_add_full(g->model, m && m->name ? m->name : l->data, DT_BAUHAUS_COMBOBOX_ALIGN_LEFT,
                                 g_strdup(l->data), g_free, TRUE);
    dt_ai_model_free(m);
    if(!g_strcmp0(l->data, chosen)) sel = pos;
  }
  if(!ids) dt_bauhaus_combobox_add_full(g->model, _("none installed"), DT_BAUHAUS_COMBOBOX_ALIGN_LEFT,
                                        NULL, NULL, FALSE);
  dt_bauhaus_combobox_set(g->model, sel);
  gtk_widget_set_sensitive(g->model, ids != NULL);
  --darktable.gui->reset;
  g_free(chosen);
  g_list_free_full(ids, g_free);
}

static void _model_changed(GtkWidget *widget, dt_iop_module_t *self)
{
  if(darktable.gui->reset) return;
  const char *id = dt_bauhaus_combobox_get_data(widget);
  if(id) dt_conf_set_string(CONF_MODEL, id);
  _update_info(self);
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  const dt_iop_depthfocus_params_t *p = self->params;
  dt_bauhaus_slider_set(g->focus, _focus_to_slider(p->focus_inv));
  g->npoints = 0;
  _models_populate(self);
  gui_changed(self, NULL, NULL);
}

static void _history_changed(gpointer instance, dt_iop_module_t *self)
{
  // an upstream geometry change makes the depth out of date
  _update_info(self);
}

void gui_focus(dt_iop_module_t *self, gboolean in)
{
  dt_iop_depthfocus_gui_data_t *g = self->gui_data;
  if(!in && g->pick != _PICK_NONE) _set_pick(self, _PICK_NONE);
  if(in)
  {
    _models_populate(self);
    _update_info(self);
  }
}

// a multi-line label that wraps to the panel width (as imageop.c:3279);
// dt_ui_label_new() ellipsizes, which does not combine with wrapping
static GtkWidget *_wrapping_label(void)
{
  GtkWidget *label = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(label), 0);
  gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
  return label;
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_depthfocus_gui_data_t *g = IOP_GUI_ALLOC(depthfocus);
  self->widget = dt_gui_vbox();

  // depth
  g->model = dt_bauhaus_combobox_new(self);
  dt_bauhaus_widget_set_label(g->model, NULL, N_("depth model"));
  gtk_widget_set_tooltip_text(g->model, _("the model the next depth estimation uses, for every image.\n"
                                          "install models in preferences > AI"));
  g_signal_connect(G_OBJECT(g->model), "value-changed", G_CALLBACK(_model_changed), self);
  dt_gui_box_add(self->widget, g->model);
  g->estimate = dt_iop_button_new(self, N_("estimate depth"), G_CALLBACK(_estimate_clicked), FALSE, 0, 0,
                                  NULL, 0, self->widget);
  gtk_widget_set_tooltip_text(g->estimate, _("estimate the depth of the whole image with the selected\n"
                                             "depth model; runs in the background"));
  g->status = _wrapping_label();
  dt_gui_box_add(self->widget, g->status);

  // view
  static const char *view_labels[3] = { N_("image"), N_("depth map"), N_("in focus") };
  static const char *view_tooltips[3]
      = { N_("the refocused image"),
          N_("the depth as false colors, with a distance legend on the image"),
          N_("tint what is within the depth of field given in the information at the bottom") };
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

  // focus
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "focus")));
  g->focus = dt_bauhaus_slider_new_with_range(self, FOCUS_MIN_M, FOCUS_MAX_M, 0, 3.0f, 2);
  dt_bauhaus_widget_set_label(g->focus, NULL, N_("focus distance"));
  dt_bauhaus_slider_set_log_curve(g->focus);
  dt_bauhaus_slider_set_soft_range(g->focus, 0.3f, 100.0f);
  dt_bauhaus_slider_set_format(g->focus, " m");
  dt_bauhaus_slider_set_digits(g->focus, 2);
  gtk_widget_set_tooltip_text(g->focus, _("distance of the focus plane along the camera axis;\n"
                                          "the maximum stands for infinity"));
  g_signal_connect(G_OBJECT(g->focus), "value-changed", G_CALLBACK(_focus_changed), self);
  dt_gui_box_add(self->widget, g->focus);

  g->f_number = dt_bauhaus_slider_from_params(self, "f_number");
  dt_bauhaus_slider_set_log_curve(g->f_number);
  dt_bauhaus_slider_set_soft_range(g->f_number, 0.5f, 22.0f);
  dt_bauhaus_slider_set_digits(g->f_number, 1);
  dt_bauhaus_slider_set_format(g->f_number, "");
  gtk_widget_set_tooltip_text(g->f_number, _("aperture: smaller numbers blur more.\nbelow f/1 the blur is stronger than any real lens;\nright-click to type values down to 0.1"));

  GtkWidget *picks = dt_gui_hbox();
  g->pick_focus = gtk_toggle_button_new_with_label(_("click to focus"));
  gtk_widget_set_tooltip_text(g->pick_focus, _("click on the image to focus there (tilt and swing unchanged);\n"
                                               "right-click to stop"));
  g->pick_plane = gtk_toggle_button_new_with_label(_("focus plane"));
  gtk_widget_set_tooltip_text(g->pick_plane, _("click three points on the image: tilt, swing and focus are\n"
                                               "set to put the plane of sharp focus through them"));
  gtk_widget_set_hexpand(g->pick_focus, TRUE);
  gtk_widget_set_hexpand(g->pick_plane, TRUE);
  g_signal_connect(G_OBJECT(g->pick_focus), "toggled", G_CALLBACK(_pick_toggled), self);
  g_signal_connect(G_OBJECT(g->pick_plane), "toggled", G_CALLBACK(_pick_toggled), self);
  dt_gui_box_add(picks, g->pick_focus, g->pick_plane);
  dt_gui_box_add(self->widget, picks);

  g->tilt = dt_bauhaus_slider_from_params(self, "tilt");
  dt_bauhaus_slider_set_format(g->tilt, "°");
  dt_bauhaus_slider_set_digits(g->tilt, 2);
  gtk_widget_set_tooltip_text(g->tilt, _("lens tilt about the horizontal axis: positive puts the focus plane's\n"
                                         "hinge below the camera (e.g. along the ground), negative above\n"
                                         "(miniature effect)"));
  g->swing = dt_bauhaus_slider_from_params(self, "swing");
  dt_bauhaus_slider_set_format(g->swing, "°");
  dt_bauhaus_slider_set_digits(g->swing, 2);
  gtk_widget_set_tooltip_text(g->swing, _("lens swing about the vertical axis"));
  g->depth_scale = dt_bauhaus_slider_from_params(self, "depth_scale");
  dt_bauhaus_slider_set_log_curve(g->depth_scale);
  dt_bauhaus_slider_set_soft_range(g->depth_scale, 0.25f, 4.0f);
  dt_bauhaus_slider_set_digits(g->depth_scale, 2);
  gtk_widget_set_tooltip_text(g->depth_scale, _("multiply the estimated distances: corrects the model's scale,\n"
                                                "or exaggerates (above 1) or flattens the depth"));

  // lens
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "lens")));
  GtkWidget *slider = dt_bauhaus_slider_from_params(self, "focal_length_mm");
  dt_bauhaus_slider_set_soft_range(slider, 0.0f, 300.0f);
  dt_bauhaus_slider_set_format(slider, " mm");
  gtk_widget_set_tooltip_text(slider, _("lens focal length, by default from the image's EXIF data;\n0: from EXIF or the depth model's field of view"));
  slider = dt_bauhaus_slider_from_params(self, "sensor_width_mm");
  dt_bauhaus_slider_set_soft_range(slider, 0.0f, 60.0f);
  dt_bauhaus_slider_set_format(slider, " mm");
  gtk_widget_set_tooltip_text(slider, _("sensor size along the image's long side, by default from the EXIF crop factor;\n0: from EXIF or the focal length and field of view"));

  // bokeh
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "bokeh")));
  slider = dt_bauhaus_slider_from_params(self, "blades");
  gtk_widget_set_tooltip_text(slider, _("number of aperture blades; below 3: circular aperture"));
  slider = dt_bauhaus_slider_from_params(self, "blade_rotation");
  dt_bauhaus_slider_set_format(slider, "°");
  slider = dt_bauhaus_slider_from_params(self, "cat_eye");
  dt_bauhaus_slider_set_format(slider, "%");
  dt_bauhaus_slider_set_factor(slider, 100.0f);
  gtk_widget_set_tooltip_text(slider, _("mechanical vignetting: bokeh towards the corners is cut\n"
                                        "into a cat's eye shape"));
  slider = dt_bauhaus_slider_from_params(self, "highlight_boost");
  dt_bauhaus_slider_set_soft_range(slider, 0.0f, 5.0f);
  gtk_widget_set_tooltip_text(slider, _("brighten the bokeh of highlights above the threshold,\n"
                                        "which stand for more light than their clipped value"));
  slider = dt_bauhaus_slider_from_params(self, "highlight_threshold");
  dt_bauhaus_slider_set_log_curve(slider);
  dt_bauhaus_slider_set_soft_range(slider, 0.25f, 4.0f);
  gtk_widget_set_tooltip_text(slider, _("input value from which highlights are boosted"));

  // quality
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "quality")));
  slider = dt_bauhaus_slider_from_params(self, "edge_refine");
  dt_bauhaus_slider_set_format(slider, "%");
  dt_bauhaus_slider_set_factor(slider, 100.0f);
  gtk_widget_set_tooltip_text(slider, _("align the depth with the image edges (guided filter);\n"
                                        "0: the model's depth as is"));
  slider = dt_bauhaus_slider_from_params(self, "quality");
  dt_bauhaus_slider_set_soft_range(slider, 4.0f, 32.0f);
  gtk_widget_set_tooltip_text(slider, _("number of depth layers for occlusion: more layers separate\n"
                                        "nearby depths better and take longer"));
  slider = dt_bauhaus_slider_from_params(self, "max_blur");
  dt_bauhaus_slider_set_format(slider, "%");
  dt_bauhaus_slider_set_factor(slider, 100.0f);
  dt_bauhaus_slider_set_digits(slider, 1);
  gtk_widget_set_tooltip_text(slider, _("largest blur diameter, relative to the long side of the image"));

  // mask
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "mask")));
  slider = dt_bauhaus_combobox_from_params(self, "mask_mode");
  gtk_widget_set_tooltip_text(slider, _("publish a raster mask for other modules: the depth range\n"
                                        "[near, far], or the signed distance from the focus plane\n"
                                        "in that range (negative in front of the plane)"));
  g->mask_near = dt_bauhaus_slider_from_params(self, "mask_near");
  dt_bauhaus_slider_set_soft_range(g->mask_near, 0.0f, 50.0f);
  dt_bauhaus_slider_set_format(g->mask_near, " m");
  g->mask_far = dt_bauhaus_slider_from_params(self, "mask_far");
  dt_bauhaus_slider_set_soft_range(g->mask_far, 0.0f, 100.0f);
  dt_bauhaus_slider_set_format(g->mask_far, " m");
  g->mask_feather = dt_bauhaus_slider_from_params(self, "mask_feather");
  dt_bauhaus_slider_set_soft_range(g->mask_feather, 0.0f, 10.0f);
  dt_bauhaus_slider_set_format(g->mask_feather, " m");

  // information
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "information")));
  g->info = _wrapping_label();
  dt_gui_box_add(self->widget, g->info);

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_HISTORY_CHANGE, _history_changed);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
