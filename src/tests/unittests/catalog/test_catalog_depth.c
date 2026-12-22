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

#include <stdarg.h>
#include <stddef.h>
#include <setjmp.h>
#include <string.h>
#include <cmocka.h>

#include "catalog_fixture.h"
#include "common/ai/depth.h"
#include "common/film.h"
#include "common/image.h"

#include <glib/gstdio.h>

#define W 8
#define H 6

static dt_depth_map_t *_map(const float depth, const gboolean confidence)
{
  dt_depth_map_t *map = g_new0(dt_depth_map_t, 1);
  map->width = W;
  map->height = H;
  map->full_width = 10 * W;
  map->full_height = 10 * H;
  map->hash = 42;
  map->has_confidence = confidence;
  g_strlcpy(map->model_id, "test", sizeof(map->model_id));
  map->depth = dt_alloc_align_float(W * H);
  map->confidence = dt_alloc_align_float(W * H);
  for(int i = 0; i < W * H; i++)
  {
    map->depth[i] = depth + i;
    map->confidence[i] = confidence ? 0.0f : 1.0f;
  }
  return map;
}

static void _save(const dt_imgid_t imgid, const float depth, const gboolean confidence)
{
  dt_depth_map_t *map = _map(depth, confidence);
  assert_true(dt_depth_cache_save(map, imgid));
  dt_depth_map_free(map);
}

static void _check(const dt_imgid_t imgid, const float depth, const gboolean confidence)
{
  dt_depth_map_t *map = dt_depth_cache_load(imgid);
  assert_non_null(map);
  assert_int_equal(map->width, W);
  assert_int_equal(map->hash, 42);
  assert_int_equal(map->has_confidence, confidence);
  for(int i = 0; i < W * H; i++)
  {
    assert_true(map->depth[i] == depth + i);
    assert_true(map->confidence[i] == (confidence ? 0.0f : 1.0f));
  }
  dt_depth_map_free(map);
}

static void _check_none(const dt_imgid_t imgid)
{
  assert_null(dt_depth_cache_load(imgid));
}

// an image in a writable folder of its own: the integration test images
// are in the source tree
static dt_imgid_t _import(const char *folder, gchar **dir)
{
  *dir = g_build_filename(dt_test_catalog_tmpdir(), folder, NULL);
  assert_int_equal(g_mkdir(*dir, 0755), 0);
  gchar *src = g_build_filename(DT_TEST_IMAGES, "bayer4.crw", NULL);
  gchar *dst = g_build_filename(*dir, "a.crw", NULL);
  gchar *data = NULL;
  gsize size = 0;
  assert_true(g_file_get_contents(src, &data, &size, NULL));
  assert_true(g_file_set_contents(dst, data, size, NULL));
  g_free(data);

  dt_film_t film;
  dt_film_init(&film);
  const dt_filmid_t filmid = dt_film_new(&film, *dir);
  dt_film_cleanup(&film);
  const dt_imgid_t imgid = dt_image_import(filmid, dst, TRUE, FALSE);
  assert_true(dt_is_valid_imgid(imgid));
  g_free(src);
  g_free(dst);
  return imgid;
}

static dt_imgid_t _duplicate(const dt_imgid_t imgid)
{
  const dt_imgid_t dup = dt_image_duplicate(imgid);
  assert_true(dt_is_valid_imgid(dup));
  assert_int_not_equal(dup, imgid);
  return dup;
}

static void test_duplicate(void **state)
{
  gchar *dir;
  const dt_imgid_t imgid = _import("duplicate", &dir);

  // nothing to copy
  _check_none(_duplicate(imgid));

  _save(imgid, 1.0f, TRUE);
  const dt_imgid_t with_confidence = _duplicate(imgid);
  _check(with_confidence, 1.0f, TRUE);

  // the duplicates are independent of the original, in both directions
  _save(imgid, 2.0f, FALSE);
  _check(with_confidence, 1.0f, TRUE);
  const dt_imgid_t without_confidence = _duplicate(imgid);
  _check(without_confidence, 2.0f, FALSE);
  _save(without_confidence, 3.0f, TRUE);
  _check(imgid, 2.0f, FALSE);
  dt_depth_cache_remove(imgid);
  _check(with_confidence, 1.0f, TRUE);
  _check(without_confidence, 3.0f, TRUE);

  // a duplicate of a duplicate
  _check(_duplicate(with_confidence), 1.0f, TRUE);
  g_free(dir);
}

static void test_replace(void **state)
{
  gchar *dir;
  const dt_imgid_t imgid = _import("replace", &dir);
  const dt_imgid_t dup = _duplicate(imgid);
  _save(dup, 5.0f, TRUE);
  gchar *confidence = g_build_filename(dir, "a_01.crw.depth-confidence.tif", NULL);
  assert_true(g_file_test(confidence, G_FILE_TEST_EXISTS));

  // without a source the target keeps its depth
  assert_false(dt_depth_cache_copy(imgid, dup));
  assert_false(dt_depth_cache_copy(dup, dup));
  _check(dup, 5.0f, TRUE);

  // both files are replaced, also when the source has no confidence
  _save(imgid, 1.0f, FALSE);
  assert_true(dt_depth_cache_copy(imgid, dup));
  _check(dup, 1.0f, FALSE);
  assert_false(g_file_test(confidence, G_FILE_TEST_EXISTS));
  g_free(confidence);
  g_free(dir);
}

static void test_read_only_folder(void **state)
{
  gchar *dir;
  const dt_imgid_t in_folder = _import("readonly", &dir);
  _save(in_folder, 1.0f, TRUE);
  assert_int_equal(g_chmod(dir, 0555), 0);
  if(g_access(dir, W_OK) == 0)
  {
    // running as root, or on Windows
    g_free(dir);
    skip();
  }

  // from the folder to the cache directory
  const dt_imgid_t dup = _duplicate(in_folder);
  _check(dup, 1.0f, TRUE);
  gchar *sidecar = g_build_filename(dir, "a_01.crw.depth.tif", NULL);
  assert_false(g_file_test(sidecar, G_FILE_TEST_EXISTS));

  // within the cache directory
  const dt_imgid_t dup2 = _duplicate(dup);
  _check(dup2, 1.0f, TRUE);
  _save(dup, 2.0f, TRUE);
  _check(dup2, 1.0f, TRUE);

  assert_int_equal(g_chmod(dir, 0755), 0);
  g_free(sidecar);
  g_free(dir);
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_duplicate),
    cmocka_unit_test(test_replace),
    cmocka_unit_test(test_read_only_folder),
  };
  return cmocka_run_group_tests(tests, dt_test_catalog_setup_file_library, dt_test_catalog_teardown);
}
