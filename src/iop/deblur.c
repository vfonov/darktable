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

/* deblur: defocus deblurring with the AI task "deblur" (LaKDNet models,
 * src/common/ai/restore.h), in the pipe so that blending and masks apply.
 *
 * The module sits right after demosaic (and demosaicscale, which only
 * resizes the darkroom canvas) and is a fence: the model must see
 * the image as the camera recorded it, before any denoising, sharpening,
 * blur or resampling, and nothing can be moved in front of it. Its input
 * is the camera RGB of a raw (white balanced, linear) or the file's own
 * pixels for other images; it is converted with the input profile of
 * colorin to the working profile, which the restore code converts to the
 * sRGB encoding the models were trained on and back.
 *
 * The network sees about the whole frame through each 1024 px tile and
 * takes minutes per image on the CPU, so it runs once, on request, on the
 * module's input of the whole image at full resolution. The result is kept as a
 * residual, model output minus input, next to the image
 * (DSC00219.ARW.deblur.tif, see _cache_path()) with a hash of the history
 * before the module. process() adds strength x residual, sampled at the
 * pipe's scale, so the strength slider, blending and masks are
 * interactive, and every zoom and the export show the same result. The
 * darkroom and exports keep using a stale result until the user
 * recomputes it; an export with no result leaves the image unchanged (or
 * computes it first, by preference).
 *
 * Coordinates: "full" pixels are those of the module input at full
 * resolution, W = buf_in.width * iscale. A buffer pixel x of a pipe at roi
 * scale s covers [(roi.x + x) * step, (roi.x + x + 1) * step) with
 * step = iscale / s. */

#include "bauhaus/bauhaus.h"
#include "ai/backend.h"
#include "common/ai/restore.h"
#include "common/ai/restore_rgb.h"
#include "common/ai_models.h"
#include "common/colorspaces.h"
#include "common/darktable.h"
#include "common/database.h"
#include "common/file_location.h"
#include "common/grealpath.h"
#include "common/image.h"
#include "common/imagebuf.h"
#include "common/iop_order.h"
#include "common/iop_profile.h"
#include "common/mipmap_cache.h"
#include "control/conf.h"
#include "control/control.h"
#include "control/jobs.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/pixelpipe_hb.h"
#include "develop/tiling.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

#include <glib/gstdio.h>
#include <gtk/gtk.h>
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <tiffio.h>

DT_MODULE_INTROSPECTION(1, dt_iop_deblur_params_t)

#define CONF_COMPUTE_ON_EXPORT "plugins/darkroom/deblur/compute_on_export"
#define TASK "deblur"
#define FILE_FORMAT "darktable deblur residual 1"
#define CACHE_SUBDIR "deblur"
// residual on disk: 16-bit signed integers in steps of 1/RESIDUAL_SCALE,
// about 0.016/255, which a later 8 or 16-bit export cannot show
#define RESIDUAL_SCALE 16384.0f

typedef struct dt_iop_deblur_params_t
{
  float strength; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "strength"
} dt_iop_deblur_params_t;

typedef dt_iop_deblur_params_t dt_iop_deblur_data_t;

// the residual of an image and instance, shared by all its pipes, with
// reference counting: a new result replaces it while pipes may still use
// the old one
typedef struct _result_t
{
  dt_imgid_t imgid;
  int instance;             // multi_priority
  int width, height;        // full module input
  float *residual;          // 3 floats per pixel, working profile
  dt_hash_t hash;
  char model_id[128];
  double seconds;
  int refs;
  gboolean dead;            // replaced: free when the last user releases it
} _result_t;

// the module input the job's pipe hands over (see process())
typedef struct _capture_t
{
  const dt_dev_pixelpipe_t *pipe;
  int instance;
  float *rgba;
  int width, height;
  gboolean seen;
} _capture_t;

typedef struct dt_iop_deblur_global_data_t
{
  GMutex lock;
  GList *entries;           // most recently used first
  GHashTable *running;      // _key() of images with a job
  GMutex capture_lock;      // one capture render at a time
  _capture_t *capture;      // under lock
} dt_iop_deblur_global_data_t;

typedef struct dt_iop_deblur_gui_data_t
{
  GtkWidget *model, *compute, *status;
  gchar *model_ids; // the ids listed in model, joined
} dt_iop_deblur_gui_data_t;

const char *name()
{
  return _("deblur");
}

const char *aliases()
{
  return _("defocus|sharpen|out of focus|AI");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("reduce defocus blur with an AI model (LaKDNet),\n"
                                  "computed once for the whole image"),
                                _("corrective"), _("linear or non-linear, RGB, scene-referred"),
                                _("non-linear, RGB"), _("linear or non-linear, RGB, scene-referred"));
}

int default_group()
{
  return IOP_GROUP_CORRECT | IOP_GROUP_EFFECTS;
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_ALLOW_TILING
         | IOP_FLAGS_FENCE | IOP_FLAGS_ONE_INSTANCE;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

static inline gpointer _key(const dt_imgid_t imgid, const int instance)
{
  return GINT_TO_POINTER((imgid << 8) | (instance & 0xff));
}

/* ---- input hash ---------------------------------------------------------- */

// the history of every module before this one: any change there changes
// the module input. From the history, not the modules: an export dev
// applies the history to the pipe only, its modules keep their defaults
// (as _geometry_hash() of depthfocus.c). Drawn mask shapes are not
// hashed.

static dt_hash_t _input_hash(const dt_develop_t *dev, const double order)
{
  dt_hash_t h = DT_INITHASH;
  for(const GList *l = dev->iop; l; l = g_list_next(l))
  {
    const dt_iop_module_t *m = l->data;
    if(m->iop_order >= order) continue;
    const dt_dev_history_item_t *last = NULL;
    int k = 0;
    for(const GList *hl = dev->history; hl && k < dev->history_end; hl = g_list_next(hl), k++)
      if(((dt_dev_history_item_t *)hl->data)->module == m) last = hl->data;
    if(last && last->enabled)
    {
      h = dt_hash(h, m->op, strlen(m->op));
      h = dt_hash(h, &m->multi_priority, sizeof(m->multi_priority));
      h = dt_hash(h, &m->iop_order, sizeof(m->iop_order));
      h = dt_hash(h, last->params, m->params_size);
      if(last->blend_params) h = dt_hash(h, last->blend_params, sizeof(dt_develop_blend_params_t));
    }
  }
  return h;
}

/* ---- disk cache ---------------------------------------------------------- */

/* next to the image, named like its XMP sidecar (DSC00219.ARW.deblur.tif,
   DSC00219_01.ARW.deblur.tif for a duplicate, .deblur-<n>.tif for the
   instance n > 0), as the depth of depthfocus (src/common/ai/depth.c).
   Where the image's folder is not writable, in the cache directory: one
   directory per library, files named by image id */
static gboolean _cache_path(const dt_imgid_t imgid, const int instance, const gboolean for_writing,
                            char *out, const size_t size)
{
  gboolean from_cache = FALSE;
  char path[PATH_MAX] = { 0 };
  dt_image_full_path(imgid, path, sizeof(path), &from_cache);
  gchar *suffix = instance > 0 ? g_strdup_printf(".deblur-%d.tif", instance) : g_strdup(".deblur.tif");
  gboolean ok = FALSE;
  if(path[0])
  {
    dt_image_path_append_version(imgid, path, sizeof(path));
    gchar *dir = g_path_get_dirname(path);
    gchar *side = g_strconcat(path, suffix, NULL);
    const gboolean usable = for_writing ? g_access(dir, W_OK) == 0 : g_file_test(side, G_FILE_TEST_EXISTS);
    if(usable) ok = g_strlcpy(out, side, size) < size;
    g_free(dir);
    g_free(side);
  }
  if(!ok)
  {
    const gchar *dbpath = darktable.db ? dt_database_get_path(darktable.db) : NULL;
    if(dbpath && strcmp(dbpath, ":memory:"))
    {
      char cachedir[PATH_MAX] = { 0 };
      dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
      gchar *abspath = g_realpath(dbpath);
      if(!abspath) abspath = g_strdup(dbpath);
      gchar *hash = g_compute_checksum_for_string(G_CHECKSUM_SHA1, abspath, -1);
      ok = snprintf(out, size, "%s/%s-%s.d/%d%s", cachedir, CACHE_SUBDIR, hash, imgid, suffix) < (int)size;
      g_free(hash);
      g_free(abspath);
    }
  }
  g_free(suffix);
  return ok;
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

// 3 x 16-bit signed residual, deflate with horizontal differencing; the
// ImageDescription holds the format name and key=value lines
static gboolean _cache_save(const _result_t *r)
{
  char path[PATH_MAX];
  if(!_cache_path(r->imgid, r->instance, TRUE, path, sizeof(path))) return FALSE;
  gchar *dir = g_path_get_dirname(path);
  g_mkdir_with_parents(dir, 0750);
  g_free(dir);
  gchar *tmp = g_strconcat(path, ".part", NULL);
  char sec[G_ASCII_DTOSTR_BUF_SIZE], scale[G_ASCII_DTOSTR_BUF_SIZE];
  g_ascii_formatd(sec, sizeof(sec), "%.3f", r->seconds);
  g_ascii_formatd(scale, sizeof(scale), "%.1f", RESIDUAL_SCALE);
  gchar *desc = g_strdup_printf(FILE_FORMAT "\n"
                                "content=model output minus module input, working profile\n"
                                "scale=%s\n"
                                "model=%s\n"
                                "hash=%016" PRIx64 "\n"
                                "image_width=%d\n"
                                "image_height=%d\n"
                                "seconds=%s\n",
                                scale, r->model_id, (uint64_t)r->hash, r->width, r->height, sec);
  TIFF *tif = _tiff_open(tmp, "w");
  gboolean ok = tif != NULL;
  int16_t *row = g_try_malloc(sizeof(int16_t) * 3 * r->width);
  if(ok && row)
  {
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, r->width);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, r->height);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_INT);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, TIFFDefaultStripSize(tif, 0));
    TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, desc);
    TIFFSetField(tif, TIFFTAG_SOFTWARE, darktable_package_string);
    for(int y = 0; ok && y < r->height; y++)
    {
      const float *src = r->residual + (size_t)3 * r->width * y;
      for(int i = 0; i < 3 * r->width; i++)
        row[i] = (int16_t)CLAMP(lrintf(src[i] * RESIDUAL_SCALE), -32767, 32767);
      ok = TIFFWriteScanline(tif, row, y, 0) == 1;
    }
  }
  else
    ok = FALSE;
  if(tif) TIFFClose(tif);
  g_free(row);
  if(ok) ok = g_rename(tmp, path) == 0;
  if(!ok)
  {
    g_unlink(tmp);
    dt_print(DT_DEBUG_ALWAYS, "[deblur] cannot write %s", path);
  }
  else
    dt_print(DT_DEBUG_AI, "[deblur] saved %s", path);
  g_free(tmp);
  g_free(desc);
  return ok;
}

static _result_t *_cache_load(const dt_imgid_t imgid, const int instance)
{
  char path[PATH_MAX];
  if(!_cache_path(imgid, instance, FALSE, path, sizeof(path)) || !g_file_test(path, G_FILE_TEST_EXISTS))
    return NULL;
  TIFF *tif = _tiff_open(path, "r");
  if(!tif) return NULL;
  uint32_t width = 0, height = 0;
  uint16_t spp = 0, bps = 0, format = 0, planar = 0;
  const char *desc = NULL;
  _result_t *r = NULL;
  gboolean ok = TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &width) && TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &height)
    && TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp) && spp == 3
    && TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps) && bps == 16
    && TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format) && format == SAMPLEFORMAT_INT
    && TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar) && planar == PLANARCONFIG_CONTIG
    && TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &desc) && desc && width > 0 && height > 0;
  if(ok)
  {
    r = g_new0(_result_t, 1);
    r->imgid = imgid;
    r->instance = instance;
    r->width = width;
    r->height = height;
    float scale = 0.0f;
    gchar **lines = g_strsplit(desc, "\n", -1);
    ok = lines[0] && !strcmp(lines[0], FILE_FORMAT);
    for(int i = 1; ok && lines[i]; i++)
    {
      if(g_str_has_prefix(lines[i], "scale="))
        scale = g_ascii_strtod(lines[i] + 6, NULL);
      else if(g_str_has_prefix(lines[i], "model="))
        g_strlcpy(r->model_id, lines[i] + 6, sizeof(r->model_id));
      else if(g_str_has_prefix(lines[i], "hash="))
        r->hash = g_ascii_strtoull(lines[i] + 5, NULL, 16);
      else if(g_str_has_prefix(lines[i], "seconds="))
        r->seconds = g_ascii_strtod(lines[i] + 8, NULL);
    }
    g_strfreev(lines);
    ok = ok && scale > 0.0f;
    r->residual = ok ? dt_alloc_align_float((size_t)3 * width * height) : NULL;
    int16_t *row = ok ? g_try_malloc(sizeof(int16_t) * 3 * width) : NULL;
    ok = r->residual && row;
    const float inv = ok ? 1.0f / scale : 0.0f;
    for(uint32_t y = 0; ok && y < height; y++)
    {
      ok = TIFFReadScanline(tif, row, y, 0) == 1;
      float *dst = r->residual + (size_t)3 * width * y;
      for(uint32_t i = 0; ok && i < 3 * width; i++) dst[i] = row[i] * inv;
    }
    g_free(row);
  }
  TIFFClose(tif);
  if(!ok && r)
  {
    dt_print(DT_DEBUG_ALWAYS, "[deblur] cannot read %s", path);
    dt_free_align(r->residual);
    g_free(r);
    r = NULL;
  }
  return r;
}

/* ---- memory cache -------------------------------------------------------- */

static void _result_free(_result_t *r)
{
  if(!r) return;
  dt_free_align(r->residual);
  g_free(r);
}

// the residual of an image and instance, from memory or disk; NULL if
// none. Release with _release()
static _result_t *_acquire(dt_iop_deblur_global_data_t *gd, const dt_imgid_t imgid, const int instance)
{
  g_mutex_lock(&gd->lock);
  _result_t *e = NULL;
  for(GList *l = gd->entries; l; l = g_list_next(l))
  {
    _result_t *c = l->data;
    if(c->imgid == imgid && c->instance == instance)
    {
      e = c;
      gd->entries = g_list_remove_link(gd->entries, l);
      gd->entries = g_list_concat(l, gd->entries);
      break;
    }
  }
  if(!e && (e = _cache_load(imgid, instance)))
  {
    gd->entries = g_list_prepend(gd->entries, e);
    // keep a few: the darkroom image and concurrent exports; each takes
    // 12 bytes per pixel
    while(g_list_length(gd->entries) > 3)
    {
      GList *last = g_list_last(gd->entries);
      _result_t *old = last->data;
      if(old->refs > 0) break;
      gd->entries = g_list_delete_link(gd->entries, last);
      _result_free(old);
    }
  }
  if(e) e->refs++;
  g_mutex_unlock(&gd->lock);
  return e;
}

static void _release(dt_iop_deblur_global_data_t *gd, _result_t *e)
{
  if(!e) return;
  g_mutex_lock(&gd->lock);
  e->refs--;
  const gboolean free_it = e->dead && e->refs == 0;
  g_mutex_unlock(&gd->lock);
  if(free_it) _result_free(e);
}

// a new result replaces the old one; takes ownership
static void _replace(dt_iop_deblur_global_data_t *gd, _result_t *r)
{
  g_mutex_lock(&gd->lock);
  for(GList *l = gd->entries; l; l = g_list_next(l))
  {
    _result_t *c = l->data;
    if(c->imgid == r->imgid && c->instance == r->instance)
    {
      gd->entries = g_list_delete_link(gd->entries, l);
      if(c->refs > 0)
        c->dead = TRUE;
      else
        _result_free(c);
      break;
    }
  }
  gd->entries = g_list_prepend(gd->entries, r);
  g_mutex_unlock(&gd->lock);
}

/* ---- computing a result -------------------------------------------------- */

typedef struct _job_t
{
  dt_iop_deblur_global_data_t *gd;
  dt_imgid_t imgid;
  int instance;
  int32_t history_end;
  double iop_order;
  dt_hash_t hash;
} _job_t;

/* the module input of the whole image at full resolution, converted to
   the working profile: an export pipe runs with every module after this
   one disabled (only the input matters, and nothing may crop it), and
   this module's process() copies its input into gd->capture instead
   of processing. Returns RGBA, or NULL */
static float *_render_input(dt_iop_deblur_global_data_t *gd, const _job_t *j, int *W, int *H)
{
  dt_develop_t dev;
  dt_dev_init(&dev, FALSE);
  dt_dev_load_image(&dev, j->imgid);
  // the database's history may lag behind the darkroom (see object.c)
  if(j->history_end > 0 && j->history_end > dev.history_end) dev.history_end = j->history_end;

  dt_mipmap_buffer_t buf;
  dt_mipmap_cache_get(&buf, j->imgid, DT_MIPMAP_FULL, DT_MIPMAP_BLOCKING, 'r');
  dt_dev_pixelpipe_t pipe;
  if(!buf.buf || !buf.width || !buf.height
     || !dt_dev_pixelpipe_init_export(&pipe, buf.width, buf.height, IMAGEIO_FLOAT, FALSE))
  {
    dt_mipmap_cache_release(&buf);
    dt_dev_cleanup(&dev);
    return NULL;
  }
  // order as the export code: resync, input, nodes, synch
  dt_ioppr_resync_modules_order(&dev);
  dt_dev_pixelpipe_set_input(&pipe, &dev, (float *)buf.buf, buf.width, buf.height, buf.iscale);
  dt_dev_pixelpipe_create_nodes(&pipe, &dev);
  dt_dev_pixelpipe_synch_all(&pipe, &dev);
  gboolean found = FALSE;
  for(GList *l = pipe.nodes; l; l = g_list_next(l))
  {
    dt_dev_pixelpipe_iop_t *piece = l->data;
    if(dt_iop_module_is(piece->module, "deblur") && piece->module->multi_priority == j->instance)
      found = piece->enabled;
    else if(piece->module->iop_order > j->iop_order)
      piece->enabled = FALSE;
  }
  dt_dev_pixelpipe_get_dimensions(&pipe, &dev, pipe.iwidth, pipe.iheight, &pipe.processed_width,
                                  &pipe.processed_height);
  *W = pipe.processed_width;
  *H = pipe.processed_height;

  _capture_t cap = { .pipe = &pipe, .instance = j->instance, .width = *W, .height = *H };
  cap.rgba = found && *W > 0 && *H > 0 ? dt_alloc_align_float((size_t)4 * *W * *H) : NULL;
  if(cap.rgba)
  {
    g_mutex_lock(&gd->capture_lock);
    g_mutex_lock(&gd->lock);
    gd->capture = &cap;
    g_mutex_unlock(&gd->lock);
    dt_dev_pixelpipe_process_no_gamma(&pipe, &dev, 0, 0, *W, *H, 1.0f);
    g_mutex_lock(&gd->lock);
    gd->capture = NULL;
    g_mutex_unlock(&gd->lock);
    g_mutex_unlock(&gd->capture_lock);
  }
  // the profiles colorin committed to the pipe (synch_all), disabled or not
  const dt_iop_order_iccprofile_info_t *in_prof = dt_ioppr_get_pipe_input_profile_info(&pipe);
  const dt_iop_order_iccprofile_info_t *work_prof = dt_ioppr_get_pipe_work_profile_info(&pipe);
  if(!cap.seen || !in_prof || !work_prof)
  {
    dt_print(DT_DEBUG_ALWAYS, "[deblur] image %d: rendering the module input failed", j->imgid);
    dt_free_align(cap.rgba);
    cap.rgba = NULL;
  }
  else
    dt_ioppr_transform_image_colorspace_rgb(cap.rgba, cap.rgba, *W, *H, in_prof, work_prof, "deblur");
  dt_dev_pixelpipe_cleanup(&pipe);
  dt_mipmap_cache_release(&buf);
  dt_dev_cleanup(&dev);
  return cap.rgba;
}

typedef struct _writer_t
{
  const float *rgba;
  float *residual;
  int width;
} _writer_t;

static int _residual_row(const float *scanline, const int out_w, const int y, void *data)
{
  _writer_t *w = data;
  const float *in = w->rgba + (size_t)4 * w->width * y;
  float *r = w->residual + (size_t)3 * w->width * y;
  for(int x = 0; x < out_w; x++)
    for(int c = 0; c < 3; c++) r[3 * x + c] = scanline[3 * x + c] - in[4 * x + c];
  return 0;
}

/* compute and store the residual of an image. job (NULL-safe) gets the
   progress, and its cancel stops the inference between tiles */
static _result_t *_compute(const _job_t *j, dt_job_t *job)
{
  if(job) dt_control_job_set_progress_message(job, _("deblur: rendering image"));
  int W = 0, H = 0;
  float *rgba = _render_input(j->gd, j, &W, &H);
  if(!rgba) return NULL;

  dt_restore_env_t *env = dt_restore_env_init();
  // the residual is allocated next to the model
  const double residual_mb = 3.0 * sizeof(float) * W * H / DT_MEGA;
  dt_restore_memory_plan_t plan = { 0 };
  const gboolean fits = env && dt_restore_deblur_plan_memory(env, residual_mb, 0, &plan);
  dt_restore_context_t *ctx = fits ? dt_restore_load_deblur_plan(env, &plan) : NULL;
  if(fits && !ctx && plan.coreml)
  {
    // the CoreML copy did not load: the model as it runs on the CPU
    dt_print(DT_DEBUG_AI, "[deblur] image %d: CoreML copy failed to load", j->imgid);
    ctx = dt_restore_deblur_plan_memory(env, residual_mb, plan.rung + 1, &plan)
      ? dt_restore_load_deblur_plan(env, &plan) : NULL;
  }
  _result_t *r = NULL;
  if(!env)
    dt_control_log(_("deblur: AI features are disabled, enable them in preferences > AI"));
  else if(!fits && plan.tile)
    dt_control_log(_("deblur: not enough memory, %.1f GB needed and %.1f GB free;"
                     " close other applications and try again"),
                   (plan.need_mb + DT_AI_MEMORY_MARGIN_MB) / 1024.0, plan.free_mb / 1024.0);
  else if(!ctx)
    dt_control_log(_("deblur: cannot load a deblur model, install one in preferences > AI"
                     " (start darktable with -d ai for details)"));
  else
  {
    const dt_colorspaces_color_profile_t *work = dt_colorspaces_get_work_profile(j->imgid);
    r = g_new0(_result_t, 1);
    r->imgid = j->imgid;
    r->instance = j->instance;
    r->width = W;
    r->height = H;
    r->hash = j->hash;
    g_strlcpy(r->model_id, dt_restore_get_model_id(ctx), sizeof(r->model_id));
    r->residual = dt_alloc_align_float((size_t)3 * W * H);
    if(job) dt_control_job_set_progress_message(job, _("deblur: %s"), r->model_id);
    _writer_t wr = { .rgba = rgba, .residual = r->residual, .width = W };
    const double t0 = dt_get_wtime();
    gboolean ok = FALSE;
    for(int attempt = 0; ctx && r->residual && attempt < 2 && !ok; attempt++)
    {
      dt_restore_set_profile(ctx, work ? work->profile : NULL);
      dt_restore_set_preserve_wide_gamut(ctx, TRUE);
      dt_restore_set_tile_size(ctx, plan.tile);
      ok = !dt_restore_process_tiled(ctx, rgba, W, H, 1, _residual_row, &wr, job);
      if(ok || attempt || (job && dt_control_job_get_state(job) == DT_JOB_STATE_CANCELLED)) break;
      // a failed run may be an allocation that failed: once more, a rung
      // down the memory ladder (the CPU after CoreML, no arena or a
      // smaller tile)
      dt_restore_unref(ctx);
      ctx = dt_restore_deblur_plan_memory(env, residual_mb, plan.rung + 1, &plan)
        ? dt_restore_load_deblur_plan(env, &plan) : NULL;
      if(ctx) dt_print(DT_DEBUG_AI, "[deblur] image %d: inference failed, retrying with tile %d",
                       j->imgid, plan.tile);
    }
    if(!ok)
    {
      if(!job || dt_control_job_get_state(job) != DT_JOB_STATE_CANCELLED)
        dt_control_log(_("deblur: inference failed"));
      _result_free(r);
      r = NULL;
    }
    else
    {
      r->seconds = dt_get_wtime() - t0;
      dt_print(DT_DEBUG_AI | DT_DEBUG_PERF, "[deblur] image %d: %dx%d with %s, tile %d, in %.1f s",
               j->imgid, W, H, r->model_id, plan.tile, r->seconds);
      _cache_save(r);
    }
  }
  if(ctx) dt_restore_unref(ctx);
  dt_restore_env_destroy(env);
  dt_free_align(rgba);
  return r;
}

static gboolean _job_done_idle(gpointer data);

static int32_t _job_run(dt_job_t *job)
{
  _job_t *j = dt_control_job_get_params(job);
  _result_t *r = _compute(j, job);
  if(r) _replace(j->gd, r);
  g_mutex_lock(&j->gd->lock);
  g_hash_table_remove(j->gd->running, _key(j->imgid, j->instance));
  g_mutex_unlock(&j->gd->lock);
  g_idle_add(_job_done_idle, GINT_TO_POINTER(j->imgid));
  return 0;
}

static void _start_job(dt_iop_module_t *self)
{
  dt_iop_deblur_global_data_t *gd = self->global_data;
  const dt_imgid_t imgid = self->dev->image_storage.id;
  const gpointer key = _key(imgid, self->multi_priority);
  g_mutex_lock(&gd->lock);
  const gboolean running = g_hash_table_contains(gd->running, key);
  if(!running) g_hash_table_add(gd->running, key);
  g_mutex_unlock(&gd->lock);
  if(running) return;

  // the job loads the image from the database: write the current edits
  dt_dev_write_history(self->dev);
  _job_t *j = g_new0(_job_t, 1);
  j->gd = gd;
  j->imgid = imgid;
  j->instance = self->multi_priority;
  j->history_end = self->dev->history_end;
  j->iop_order = self->iop_order;
  j->hash = _input_hash(self->dev, self->iop_order);
  dt_job_t *job = dt_control_job_create(_job_run, "deblur: compute");
  dt_control_job_set_params(job, j, g_free);
  dt_control_job_add_progress(job, _("deblurring"), TRUE);
  dt_control_add_job(DT_JOB_QUEUE_USER_BG, job);
}

/* ---- pipe ---------------------------------------------------------------- */

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  // input and output; the residual is shared and outside the pipe
  tiling->factor = 2.0f;
  tiling->factor_cl = 2.0f;
  tiling->maxbuf = 1.0f;
  tiling->maxbuf_cl = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
}

// the result for a pipe, or NULL (logged for exports)
static _result_t *_result_for_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_deblur_global_data_t *gd = self->global_data;
  dt_dev_pixelpipe_t *pipe = piece->pipe;
  const dt_imgid_t imgid = pipe->image.id;
  _result_t *e = _acquire(gd, imgid, self->multi_priority);
  if(pipe->type & DT_DEV_PIXELPIPE_EXPORT)
  {
    // an export uses the result the darkroom shows, out of date or not,
    // so that it never differs from what the user saw; only a missing one
    // is computed (with the preference) or skips the module
    const dt_hash_t hash = _input_hash(self->dev, self->iop_order);
    if(!e && dt_conf_get_bool(CONF_COMPUTE_ON_EXPORT))
    {
      const _job_t j = { .gd = gd, .imgid = imgid, .instance = self->multi_priority, .history_end = 0,
                         .iop_order = self->iop_order, .hash = hash };
      _result_t *r = _compute(&j, NULL);
      if(r)
      {
        _replace(gd, r);
        e = _acquire(gd, imgid, self->multi_priority);
      }
    }
    if(!e)
      dt_print(DT_DEBUG_ALWAYS, "[deblur] image %d: not computed, module skipped", imgid);
    else if(e->hash != hash)
      dt_print(DT_DEBUG_ALWAYS,
               "[deblur] image %d: result out of date (the image changed before the module since it"
               " was computed), used as in the darkroom", imgid);
  }
  return e;
}

// the job's capture pipe: hand the input over; TRUE if this was it
static gboolean _capture(dt_iop_deblur_global_data_t *gd, dt_dev_pixelpipe_iop_t *piece, const float *in,
                         const dt_iop_roi_t *roi_in, const dt_iop_roi_t *roi_out)
{
  g_mutex_lock(&gd->lock);
  _capture_t *cap = gd->capture;
  const gboolean mine = cap && cap->pipe == piece->pipe && piece->module->multi_priority == cap->instance;
  g_mutex_unlock(&gd->lock);
  if(!mine) return FALSE;
  // scale 1, no distortion after the module: roi_out is in the module
  // input's full pixels, possibly a tile of it
  const int ox = roi_out->x - roi_in->x, oy = roi_out->y - roi_in->y;
  for(int y = 0; y < roi_out->height; y++)
  {
    const int fy = roi_out->y + y;
    if(fy < 0 || fy >= cap->height) continue;
    const int x0 = MAX(0, -roi_out->x), x1 = MIN(roi_out->width, cap->width - roi_out->x);
    if(x1 <= x0) continue;
    memcpy(cap->rgba + (size_t)4 * ((size_t)fy * cap->width + roi_out->x + x0),
           in + (size_t)4 * ((size_t)(y + oy) * roi_in->width + ox + x0), sizeof(float) * 4 * (x1 - x0));
  }
  cap->seen = TRUE;
  return TRUE;
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  dt_iop_deblur_global_data_t *gd = self->global_data;
  const dt_iop_deblur_data_t *d = piece->data;
  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in, roi_out))
    return;
  const float *const in = ivoid;
  float *const out = ovoid;
  dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
  if(_capture(gd, piece, in, roi_in, roi_out)) return;

  _result_t *e = _result_for_pipe(self, piece);
  // the residual is in the working profile, the module input in colorin's
  // input profile
  const dt_iop_order_iccprofile_info_t *in_prof = dt_ioppr_get_pipe_input_profile_info(piece->pipe);
  const dt_iop_order_iccprofile_info_t *work_prof = dt_ioppr_get_pipe_work_profile_info(piece->pipe);
  if(!e || d->strength <= 0.0f || !in_prof || !work_prof)
  {
    _release(gd, e);
    return;
  }
  dt_ioppr_transform_image_colorspace_rgb(out, out, roi_out->width, roi_out->height, in_prof, work_prof,
                                          "deblur");

  // a buffer pixel covers step full pixels; the residual may have been
  // computed for another input size (stale result after a change of the
  // raw crop in rawprepare)
  const float step = piece->iscale / roi_out->scale;
  const float sx = e->width / fmaxf(piece->buf_in.width * piece->iscale, 1.0f);
  const float sy = e->height / fmaxf(piece->buf_in.height * piece->iscale, 1.0f);
  const float fx = step * sx, fy = step * sy;
  const int W = e->width, H = e->height;
  const float *const res = e->residual;
  const float s = d->strength;

  DT_OMP_FOR()
  for(int y = 0; y < roi_out->height; y++)
  {
    const float y0 = (roi_out->y + y) * fy, y1 = y0 + fy;
    float *o = out + (size_t)4 * roi_out->width * y;
    for(int x = 0; x < roi_out->width; x++)
    {
      const float x0 = (roi_out->x + x) * fx, x1 = x0 + fx;
      float acc[3] = { 0.0f, 0.0f, 0.0f };
      if(fx <= 1.0f && fy <= 1.0f)
      {
        // zoomed in: bilinear at the pixel centre
        const float cx = CLAMP(0.5f * (x0 + x1) - 0.5f, 0.0f, W - 1.0f);
        const float cy = CLAMP(0.5f * (y0 + y1) - 0.5f, 0.0f, H - 1.0f);
        const int ix = MIN((int)cx, W - 2 < 0 ? 0 : W - 2), iy = MIN((int)cy, H - 2 < 0 ? 0 : H - 2);
        const int jx = MIN(ix + 1, W - 1), jy = MIN(iy + 1, H - 1);
        const float ax = cx - ix, ay = cy - iy;
        const float *p00 = res + 3 * ((size_t)iy * W + ix), *p01 = res + 3 * ((size_t)iy * W + jx);
        const float *p10 = res + 3 * ((size_t)jy * W + ix), *p11 = res + 3 * ((size_t)jy * W + jx);
        for(int c = 0; c < 3; c++)
          acc[c] = (1.0f - ay) * ((1.0f - ax) * p00[c] + ax * p01[c]) + ay * ((1.0f - ax) * p10[c] + ax * p11[c]);
      }
      else
      {
        // zoomed out: mean over the full pixels the buffer pixel covers
        const int ix0 = CLAMP((int)floorf(x0), 0, W - 1), ix1 = CLAMP((int)ceilf(x1), ix0 + 1, W);
        const int iy0 = CLAMP((int)floorf(y0), 0, H - 1), iy1 = CLAMP((int)ceilf(y1), iy0 + 1, H);
        for(int yy = iy0; yy < iy1; yy++)
        {
          const float *r = res + 3 * ((size_t)yy * W + ix0);
          for(int xx = 0; xx < ix1 - ix0; xx++)
            for(int c = 0; c < 3; c++) acc[c] += r[3 * xx + c];
        }
        const float n = 1.0f / ((ix1 - ix0) * (iy1 - iy0));
        for(int c = 0; c < 3; c++) acc[c] *= n;
      }
      for(int c = 0; c < 3; c++) o[4 * x + c] += s * acc[c];
    }
  }
  _release(gd, e);
  dt_ioppr_transform_image_colorspace_rgb(out, out, roi_out->width, roi_out->height, work_prof, in_prof,
                                          "deblur");
}

void init_global(dt_iop_module_so_t *self)
{
  dt_iop_deblur_global_data_t *gd = g_new0(dt_iop_deblur_global_data_t, 1);
  g_mutex_init(&gd->lock);
  g_mutex_init(&gd->capture_lock);
  gd->running = g_hash_table_new(g_direct_hash, g_direct_equal);
  self->data = gd;
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_deblur_global_data_t *gd = self->data;
  g_list_free_full(gd->entries, (GDestroyNotify)_result_free);
  g_hash_table_destroy(gd->running);
  g_mutex_clear(&gd->capture_lock);
  g_mutex_clear(&gd->lock);
  g_free(gd);
  self->data = NULL;
}

/* ---- GUI ----------------------------------------------------------------- */

static void _update_status(dt_iop_module_t *self)
{
  dt_iop_deblur_gui_data_t *g = self->gui_data;
  dt_iop_deblur_global_data_t *gd = self->global_data;
  if(!g) return;
  const dt_imgid_t imgid = self->dev->image_storage.id;
  g_mutex_lock(&gd->lock);
  const gboolean running = g_hash_table_contains(gd->running, _key(imgid, self->multi_priority));
  g_mutex_unlock(&gd->lock);

  _result_t *e = _acquire(gd, imgid, self->multi_priority);
  char *active = dt_ai_models_get_active_for_task(TASK);
  gchar *status;
  if(running)
    status = g_strdup(_("deblurring... (see the progress bar)"));
  else if(!e && !(active && active[0]))
    status = g_strdup(_("no deblur model: install one in preferences > AI"));
  else if(!e)
    status = g_strdup_printf(_("not computed: press deblur (%s)"), active);
  else
  {
    const gboolean stale = e->hash != _input_hash(self->dev, self->iop_order);
    const gboolean other = active && active[0] && strcmp(active, e->model_id);
    status = g_strdup_printf(_("%s, %.0f s%s%s"), e->model_id, e->seconds,
                             stale ? _("\nout of date (the image changed before this module): recompute") : "",
                             other ? _("\nrecompute to use the selected model") : "");
  }
  gtk_label_set_text(GTK_LABEL(g->status), status);
  g_free(status);
  g_free(active);
  gtk_button_set_label(GTK_BUTTON(g->compute), e ? _("recompute") : _("deblur"));
  gtk_widget_set_sensitive(g->compute, !running);
  _release(gd, e);
}

static gboolean _job_done_idle(gpointer data)
{
  const dt_imgid_t imgid = GPOINTER_TO_INT(data);
  dt_develop_t *dev = darktable.develop;
  if(!dev || !dev->gui_attached || dev->image_storage.id != imgid) return G_SOURCE_REMOVE;
  for(GList *l = dev->iop; l; l = g_list_next(l))
  {
    dt_iop_module_t *m = l->data;
    if(dt_iop_module_is(m, "deblur") && m->gui_data)
    {
      _update_status(m);
      dt_iop_refresh_all(m);
    }
  }
  return G_SOURCE_REMOVE;
}

static void _compute_clicked(GtkButton *button, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  if(!self->enabled)
  {
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), TRUE);
    dt_dev_add_history_item(darktable.develop, self, TRUE);
  }
  _start_job(self);
  _update_status(self);
}

// list the installed deblur models; the choice is the active model of the
// task, shared with preferences > AI and the deblur tab of neural restore
// (not a parameter: an edit does not name a model another machine may lack)
static void _models_populate(dt_iop_module_t *self)
{
  dt_iop_deblur_gui_data_t *g = self->gui_data;
  char *active = dt_ai_models_get_active_for_task(TASK);
  GPtrArray *ids = g_ptr_array_new_with_free_func(g_free);
  GPtrArray *names = g_ptr_array_new_with_free_func(g_free);
  int sel = -1;
  const int count = dt_ai_models_get_count();
  for(int i = 0; i < count; i++)
  {
    dt_ai_model_t *m = dt_ai_models_get_by_index(i);
    if(m && m->task && !strcmp(m->task, TASK)
       && (m->status == DT_AI_MODEL_DOWNLOADED || m->status == DT_AI_MODEL_UPDATE_AVAILABLE))
    {
      if(!g_strcmp0(m->id, active)) sel = ids->len;
      g_ptr_array_add(ids, g_strdup(m->id));
      g_ptr_array_add(names, g_strdup(m->name && m->name[0] ? m->name : m->id));
    }
    dt_ai_model_free(m);
  }
  g_ptr_array_add(ids, NULL);
  gchar *key = g_strjoinv("\n", (gchar **)ids->pdata);
  const int n = ids->len - 1;

  ++darktable.gui->reset;
  // a choice made in this combobox comes back through
  // DT_SIGNAL_AI_MODELS_CHANGED while its popup is open: clearing the
  // entries then crashes the popup, so with the same models only the
  // selection moves
  if(sel >= 0 && !g_strcmp0(key, g->model_ids))
    dt_bauhaus_combobox_set(g->model, sel);
  else
  {
    dt_bauhaus_combobox_clear(g->model);
    for(int i = 0; i < n; i++)
      dt_bauhaus_combobox_add_full(g->model, names->pdata[i], DT_BAUHAUS_COMBOBOX_ALIGN_LEFT,
                                   g_strdup(ids->pdata[i]), g_free, TRUE);
    // no active model, or one that is not installed: say so rather than
    // show the first entry as if it were in use
    if(sel < 0)
      dt_bauhaus_combobox_add_full(g->model, n ? _("none selected") : _("none installed"),
                                   DT_BAUHAUS_COMBOBOX_ALIGN_LEFT, NULL, NULL, FALSE);
    dt_bauhaus_combobox_set(g->model, sel < 0 ? n : sel);
    gtk_widget_set_sensitive(g->model, n > 0);
    g_free(g->model_ids);
    g->model_ids = key;
    key = NULL;
  }
  --darktable.gui->reset;
  g_free(key);
  g_ptr_array_free(ids, TRUE);
  g_ptr_array_free(names, TRUE);
  g_free(active);
}

static void _model_changed(GtkWidget *widget, dt_iop_module_t *self)
{
  if(darktable.gui->reset) return;
  const char *id = dt_bauhaus_combobox_get_data(widget);
  if(!id) return;
  dt_ai_models_set_active_for_task(TASK, id);
  // preferences > AI, neural restore and other instances follow; this
  // module updates in _ai_models_changed()
  DT_CONTROL_SIGNAL_RAISE(DT_SIGNAL_AI_MODELS_CHANGED);
}

void gui_update(dt_iop_module_t *self)
{
  _models_populate(self);
  _update_status(self);
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  _update_status(self);
}

void gui_focus(dt_iop_module_t *self, gboolean in)
{
  if(!in) return;
  _models_populate(self);
  _update_status(self);
}

static void _history_changed(gpointer instance, dt_iop_module_t *self)
{
  // an upstream change makes the result out of date
  _update_status(self);
}

static void _ai_models_changed(gpointer instance, dt_iop_module_t *self)
{
  // a model chosen or installed elsewhere shows at once
  _models_populate(self);
  _update_status(self);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_deblur_gui_data_t *g = IOP_GUI_ALLOC(deblur);
  self->widget = dt_gui_vbox();

  g->model = dt_bauhaus_combobox_new(self);
  dt_bauhaus_widget_set_label(g->model, NULL, N_("deblur model"));
  gtk_widget_set_tooltip_text(g->model, _("the model the next deblur uses, for every image; the same\n"
                                          "choice as in preferences > AI and in neural restore.\n"
                                          "install models in preferences > AI"));
  g_signal_connect(G_OBJECT(g->model), "value-changed", G_CALLBACK(_model_changed), self);
  dt_gui_box_add(self->widget, g->model);

  g->compute = dt_iop_button_new(self, N_("deblur"), G_CALLBACK(_compute_clicked), FALSE, 0, 0, NULL, 0,
                                 self->widget);
  gtk_widget_set_tooltip_text(g->compute, _("run the selected deblur model on the\n"
                                            "whole image; runs in the background and can take many\n"
                                            "minutes without a GPU. the result is kept next to the image"));
  // a multi-line label that wraps to the panel width, as in depthfocus.c
  g->status = gtk_label_new("");
  gtk_label_set_line_wrap(GTK_LABEL(g->status), TRUE);
  gtk_label_set_max_width_chars(GTK_LABEL(g->status), 0);
  gtk_label_set_xalign(GTK_LABEL(g->status), 0.0f);
  dt_gui_box_add(self->widget, g->status);

  GtkWidget *slider = dt_bauhaus_slider_from_params(self, "strength");
  dt_bauhaus_slider_set_format(slider, "%");
  dt_bauhaus_slider_set_factor(slider, 100.0f);
  dt_bauhaus_slider_set_digits(slider, 0);
  gtk_widget_set_tooltip_text(slider, _("blend between the module input (0%) and the model's result (100%);\n"
                                        "use the blending masks to limit it to out-of-focus areas"));

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_HISTORY_CHANGE, _history_changed);
  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_AI_MODELS_CHANGED, _ai_models_changed);
}

void gui_cleanup(dt_iop_module_t *self)
{
  dt_iop_deblur_gui_data_t *g = self->gui_data;
  g_free(g->model_ids);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
