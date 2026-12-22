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

#include "common/ai/deblur_cache.h"
#include "common/database.h"
#include "common/file_location.h"
#include "common/grealpath.h"
#include "common/image.h"

#include <gio/gio.h>
#include <glib/gstdio.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#define CACHE_SUBDIR "deblur"

gboolean dt_deblur_cache_path(const dt_imgid_t imgid,
                              const int instance,
                              const gboolean for_writing,
                              char *out,
                              const size_t size)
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

static gboolean _link_or_copy(const char *from, const char *to)
{
  gchar *dir = g_path_get_dirname(to);
  g_mkdir_with_parents(dir, 0750);
  g_free(dir);
  // left behind by a removed image of the same name
  g_unlink(to);
#ifndef _WIN32
  if(link(from, to) == 0) return TRUE;
#endif

  // no hard links on this file system, or another one. rename the finished
  // copy, so a reader never sees half a file
  gchar *tmp = g_strconcat(to, ".part", NULL);
  GFile *src = g_file_new_for_path(from);
  GFile *dst = g_file_new_for_path(tmp);
  const gboolean ok = g_file_copy(src, dst, G_FILE_COPY_OVERWRITE, NULL, NULL, NULL, NULL)
    && g_rename(tmp, to) == 0;
  if(!ok) g_unlink(tmp);
  g_object_unref(src);
  g_object_unref(dst);
  g_free(tmp);
  return ok;
}

void dt_deblur_cache_copy(const dt_imgid_t from,
                          const dt_imgid_t to)
{
  if(from == to) return;
  // instance 0 only: the module has a single instance (IOP_FLAGS_ONE_INSTANCE)
  char src[PATH_MAX] = { 0 }, dst[PATH_MAX] = { 0 };
  if(!dt_deblur_cache_path(from, 0, FALSE, src, sizeof(src))
     || !g_file_test(src, G_FILE_TEST_IS_REGULAR))
    return;
  if(dt_deblur_cache_path(to, 0, TRUE, dst, sizeof(dst)) && _link_or_copy(src, dst))
    dt_print(DT_DEBUG_AI, "[deblur] image %d: result copied from image %d", to, from);
  else
    dt_print(DT_DEBUG_ALWAYS, "[deblur] image %d: cannot copy the result of image %d", to, from);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
