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

#include "develop/depth_map.h"
#include "bauhaus/bauhaus.h"
#include "common/ai_models.h"
#include "common/iop_order.h"
#include "common/mipmap_cache.h"
#include "control/conf.h"
#include "control/control.h"
#include "control/jobs.h"
#include "develop/develop.h"
#include "develop/imageop_gui.h"
#include "develop/pixelpipe_hb.h"
#include "gui/gtk.h"

#define DF_ALLOC(bytes) dt_alloc_aligned(bytes)
#define DF_FREE(ptr) dt_free_align(ptr)
#include "iop/depthfocus_core.h"

#include <glib/gstdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CONF_ESTIMATE_ON_EXPORT "plugins/darkroom/depthfocus/estimate_on_export"
#define CONF_MODEL "plugins/darkroom/depthfocus/model"

// shared by the modules that use a depth map
static GMutex _lock;
static GList *_entries = NULL;         // dt_dev_depth_t, most recently used first
static GHashTable *_running = NULL;    // image ids with an estimation job

// the modules that use a depth map
static gboolean _uses_depth(const dt_iop_module_t *module)
{
  return dt_iop_module_is(module, "depthfocus") || dt_iop_module_is(module, "depthmask");
}

// geometry of a module's input: the enabled distortion modules before it
// (also hashed by the object mask, src/develop/masks/object.c).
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

static void _entry_free(dt_dev_depth_t *e)
{
  dt_depth_map_free(e->map);
  g_free(e);
}

dt_dev_depth_t *dt_dev_depth_acquire(const dt_imgid_t imgid)
{
  g_mutex_lock(&_lock);
  dt_dev_depth_t *e = NULL;
  for(GList *l = _entries; l; l = g_list_next(l))
  {
    dt_dev_depth_t *c = l->data;
    if(c->imgid == imgid)
    {
      e = c;
      _entries = g_list_remove_link(_entries, l);
      _entries = g_list_concat(l, _entries);
      break;
    }
  }
  if(!e)
  {
    const char *override = g_getenv("DT_DEPTHFOCUS_DEPTH");
    dt_depth_map_t *map = override && override[0] ? _load_override(override) : dt_depth_cache_load(imgid);
    if(map)
    {
      e = g_new0(dt_dev_depth_t, 1);
      e->imgid = imgid;
      e->map = map;
      e->override = override && override[0];
      e->range_scale = -1.0f;
      _entries = g_list_prepend(_entries, e);
      // keep a few images: the darkroom one and concurrent exports
      while(g_list_length(_entries) > 4)
      {
        GList *last = g_list_last(_entries);
        dt_dev_depth_t *old = last->data;
        if(old->refs > 0) break;
        _entries = g_list_delete_link(_entries, last);
        _entry_free(old);
      }
    }
  }
  if(e) e->refs++;
  g_mutex_unlock(&_lock);
  return e;
}

void dt_dev_depth_release(dt_dev_depth_t *e)
{
  if(!e) return;
  g_mutex_lock(&_lock);
  e->refs--;
  const gboolean free_it = e->dead && e->refs == 0;
  g_mutex_unlock(&_lock);
  if(free_it) _entry_free(e);
}

// replace the depth of an image (new estimate); takes ownership of map
static void _depth_replace(const dt_imgid_t imgid, dt_depth_map_t *map)
{
  g_mutex_lock(&_lock);
  for(GList *l = _entries; l; l = g_list_next(l))
  {
    dt_dev_depth_t *c = l->data;
    if(c->imgid == imgid)
    {
      _entries = g_list_delete_link(_entries, l);
      if(c->refs > 0)
        c->dead = TRUE;
      else
        _entry_free(c);
      break;
    }
  }
  dt_dev_depth_t *e = g_new0(dt_dev_depth_t, 1);
  e->imgid = imgid;
  e->map = map;
  e->range_scale = -1.0f;
  _entries = g_list_prepend(_entries, e);
  g_mutex_unlock(&_lock);
}

void dt_dev_depth_range(dt_dev_depth_t *e, const float depth_scale,
                        float *inv_near, float *inv_far)
{
  g_mutex_lock(&_lock);
  if(e->range_scale != depth_scale)
  {
    dt_depthfocus_layer_range(e->map->depth, (size_t)e->map->width * e->map->height, depth_scale,
                              &e->inv_near, &e->inv_far);
    e->range_scale = depth_scale;
  }
  *inv_near = e->inv_near;
  *inv_far = e->inv_far;
  g_mutex_unlock(&_lock);
}

typedef struct _job_t
{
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

/* ---- depth estimation job ---------------------------------------------- */

/* render the module input of the whole image as the models expect it:
   display-referred sRGB, at the depth grid size. The pipe runs to the end
   (tone mapping included) with the modules that use a depth and
   the distortion modules after this one disabled, so its geometry is the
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
    if(_uses_depth(piece->module)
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
    dt_print(DT_DEBUG_ALWAYS, "[depth] rendering the input failed (%dx%d, got %dx%d)", *gw, *gh,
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
      dt_print(DT_DEBUG_AI, "[depth] estimation failed, retrying on the CPU");
      dt_depth_free(ctx);
      dt_ai_env_set_provider(env, DT_AI_PROVIDER_CPU);
      ctx = dt_depth_load(env, j->model_id);
      if(ctx) map = dt_depth_estimate(ctx, rgb, gw, gh, 4, f_px_grid, cancel);
    }
  }
  else if(!env)
    dt_control_log(_("depth: AI features are disabled, enable them in preferences > AI"));
  else if(!fits && need_mb > 0.0)
    dt_control_log(_("depth: not enough memory for the depth model, %.1f GB needed and %.1f GB free;"
                     " close other applications or choose a smaller model"),
                   (need_mb + DT_AI_MEMORY_MARGIN_MB) / 1024.0, free_mb / 1024.0);
  else if(!ctx && j->model_id)
    dt_control_log(_("depth: cannot load the depth model '%s', start darktable with -d ai for details"),
                   j->model_id);
  else if(!ctx)
    dt_control_log(_("depth: no depth model, install one in preferences > AI"));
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

static gboolean _estimate_done_idle(gpointer data)
{
  const dt_imgid_t imgid = GPOINTER_TO_INT(data);
  dt_develop_t *dev = darktable.develop;
  if(!dev || !dev->gui_attached || dev->image_storage.id != imgid) return G_SOURCE_REMOVE;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *m = l->data;
    if(_uses_depth(m) && m->gui_data)
    {
      dt_iop_gui_update(m);
      dt_iop_refresh_all(m);
    }
  }
  return G_SOURCE_REMOVE;
}

static int32_t _estimate_job_run(dt_job_t *job)
{
  _job_t *j = dt_control_job_get_params(job);
  const gint cancel = 0;
  dt_depth_map_t *map = _estimate(j, job, &cancel);
  if(map)
  {
    dt_print(DT_DEBUG_AI, "[depth] image %d: depth %dx%d from %s in %.1f s", j->imgid, map->width,
             map->height, map->model_id, map->seconds);
    _depth_replace(j->imgid, map);
  }
  g_mutex_lock(&_lock);
  g_hash_table_remove(_running, GINT_TO_POINTER(j->imgid));
  g_mutex_unlock(&_lock);
  g_idle_add(_estimate_done_idle, GINT_TO_POINTER(j->imgid));
  return 0;
}

static void _start_estimation(dt_iop_module_t *self)
{
  const dt_imgid_t imgid = self->dev->image_storage.id;
  g_mutex_lock(&_lock);
  const gboolean running = _running && g_hash_table_contains(_running, GINT_TO_POINTER(imgid));
  if(!_running) _running = g_hash_table_new(g_direct_hash, g_direct_equal);
  if(!running) g_hash_table_add(_running, GINT_TO_POINTER(imgid));
  g_mutex_unlock(&_lock);
  if(running) return;

  // the job loads the image from the database: write the current edits
  dt_dev_write_history(self->dev);
  _job_t *j = g_new0(_job_t, 1);
  j->imgid = imgid;
  j->history_end = self->dev->history_end;
  j->iop_order = self->iop_order;
  j->hash = _geometry_hash(self->dev, self->iop_order);
  j->model_id = _model_choice();
  dt_job_t *job = dt_control_job_create(_estimate_job_run, "estimate depth");
  dt_control_job_set_params(job, j, _job_free);
  dt_control_job_add_progress(job, _("estimating depth"), TRUE);
  dt_control_add_job(DT_JOB_QUEUE_USER_BG, job);
}

dt_dev_depth_t *dt_dev_depth_for_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece)
{
  dt_dev_pixelpipe_t *pipe = piece->pipe;
  const dt_imgid_t imgid = pipe->image.id;
  const gboolean is_export = pipe->type & DT_DEV_PIXELPIPE_EXPORT;

  dt_dev_depth_t *e = dt_dev_depth_acquire(imgid);
  if(is_export)
  {
    // an export renders with the depth the darkroom shows, out of date or
    // not, so that it never differs from what the user saw; only a missing
    // depth is estimated (with the preference) or skips the module
    const dt_hash_t hash = _geometry_hash(self->dev, self->iop_order);
    dt_print(DT_DEBUG_AI, "[%s] image %d: geometry hash %" PRIx64 ", depth %" PRIx64, self->op, imgid,
             (uint64_t)hash, e && e->map ? (uint64_t)e->map->hash : (uint64_t)0);
    if(!e && dt_conf_get_bool(CONF_ESTIMATE_ON_EXPORT))
    {
      const _job_t j = { .imgid = imgid, .history_end = 0, .iop_order = self->iop_order,
                         .hash = hash, .model_id = _model_choice() };
      const gint cancel = 0;
      dt_depth_map_t *map = _estimate(&j, NULL, &cancel);
      g_free(j.model_id);
      if(map)
      {
        _depth_replace(imgid, map);
        e = dt_dev_depth_acquire(imgid);
      }
    }
    if(!e)
      dt_print(DT_DEBUG_ALWAYS, "[%s] image %d: no depth, module skipped", self->op, imgid);
    else if(!e->override && e->map->hash != hash)
      dt_print(DT_DEBUG_ALWAYS,
               "[%s] image %d: depth out of date (geometry changed since it was estimated),"
               " rendered with it as in the darkroom", self->op, imgid);
  }
  return e;
}

// median of the 5 x 5 grid cells around the point, robust at edges
gboolean dt_dev_depth_at(const dt_depth_map_t *map, const float u, const float v, float *z)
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

gboolean dt_dev_depth_screen_to_module(dt_iop_module_t *self, const float x, const float y, float *u, float *v)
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

gboolean dt_dev_depth_sample(const dt_dev_pixelpipe_iop_t *piece, const dt_depth_map_t *map, const float *in,
                             const dt_iop_roi_t *roi, const float edge_refine, float *depth)
{
  const int w = roi->width, h = roi->height;
  const float step = piece->iscale / roi->scale;
  const float W = (double)piece->buf_in.width * piece->iscale, H = (double)piece->buf_in.height * piece->iscale;
  const float x0 = roi->x * step, y0 = roi->y * step;
  float *conf = dt_alloc_align_float((size_t)w * h);
  if(!conf) return FALSE;
  dt_depthfocus_sample_grid(map->depth, map->width, map->height, W, H, x0, y0, step, w, h, 1, depth);
  dt_depthfocus_sample_grid(map->confidence, map->width, map->height, W, H, x0, y0, step, w, h, 0, conf);
  const int radius = (int)lroundf(edge_refine * DT_DEV_DEPTH_REFINE * fmaxf(W, H) / step);
  dt_depthfocus_refine_depth(in, conf, w, h, radius, 1e-3f, depth);
  dt_free_align(conf);
  return TRUE;
}

void dt_dev_depth_draw_legend(cairo_t *cr, const float inv_near, const float inv_far, const float zoom_scale)
{
  float z_near, log_span;
  dt_dev_depth_ramp_range(inv_near, inv_far, &z_near, &log_span);
  const double u = 1.0 / zoom_scale;
  const double bw = DT_PIXEL_APPLY_DPI(16.0) * u, bh = DT_PIXEL_APPLY_DPI(200.0) * u;
  const double x0 = DT_PIXEL_APPLY_DPI(16.0) * u, y0 = DT_PIXEL_APPLY_DPI(16.0) * u;
  for(int i = 0; i < 100; i++)
  {
    float rgb[3];
    dt_dev_depth_ramp_color(1.0f - i / 99.0f, rgb);   // near at the top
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

void dt_dev_depth_gui_update(dt_dev_depth_gui_t *g)
{
  const dt_iop_module_t *self = g->module;
  const dt_imgid_t imgid = self->dev->image_storage.id;

  g_mutex_lock(&_lock);
  const gboolean running = _running && g_hash_table_contains(_running, GINT_TO_POINTER(imgid));
  g_mutex_unlock(&_lock);

  dt_dev_depth_t *e = dt_dev_depth_acquire(imgid);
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
  dt_dev_depth_release(e);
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
  dt_dev_depth_gui_update(g_object_get_data(G_OBJECT(button), "depth"));
}

void dt_dev_depth_gui_list_models(dt_dev_depth_gui_t *g)
{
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

static void _model_changed(GtkWidget *widget, dt_dev_depth_gui_t *g)
{
  if(darktable.gui->reset) return;
  const char *id = dt_bauhaus_combobox_get_data(widget);
  if(id) dt_conf_set_string(CONF_MODEL, id);
  dt_dev_depth_gui_update(g);
}

// as imageop.c:3279; dt_ui_label_new() ellipsizes, which does not combine
// with wrapping
GtkWidget *dt_dev_depth_wrapping_label(void)
{
  GtkWidget *label = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(label), 0);
  gtk_label_set_xalign(GTK_LABEL(label), 0.0f);
  return label;
}

void dt_dev_depth_gui_init(dt_iop_module_t *self, dt_dev_depth_gui_t *g)
{
  g->module = self;
  g->model = dt_bauhaus_combobox_new(self);
  dt_bauhaus_widget_set_label(g->model, NULL, N_("depth model"));
  gtk_widget_set_tooltip_text(g->model, _("the model the next depth estimation uses, for every image.\n"
                                          "install models in preferences > AI"));
  g_signal_connect(G_OBJECT(g->model), "value-changed", G_CALLBACK(_model_changed), g);
  dt_gui_box_add(self->widget, g->model);
  g->estimate = dt_iop_button_new(self, N_("estimate depth"), G_CALLBACK(_estimate_clicked), FALSE, 0, 0,
                                  NULL, 0, self->widget);
  g_object_set_data(G_OBJECT(g->estimate), "depth", g);
  gtk_widget_set_tooltip_text(g->estimate, _("estimate the depth of the whole image with the selected\n"
                                             "depth model; runs in the background"));
  g->status = dt_dev_depth_wrapping_label();
  dt_gui_box_add(self->widget, g->status);
}

void dt_dev_depth_cleanup(void)
{
  g_mutex_lock(&_lock);
  g_list_free_full(_entries, (GDestroyNotify)_entry_free);
  _entries = NULL;
  if(_running) g_hash_table_destroy(_running);
  _running = NULL;
  g_mutex_unlock(&_lock);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
