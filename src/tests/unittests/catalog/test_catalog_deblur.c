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
#include "common/ai/deblur_cache.h"
#include "common/image.h"

#include <glib/gstdio.h>

// replaces the file by a rename, as the module does
static void _save(const dt_imgid_t imgid, const char *text)
{
  char path[PATH_MAX];
  assert_true(dt_deblur_cache_path(imgid, 0, TRUE, path, sizeof(path)));
  assert_true(g_file_set_contents(path, text, -1, NULL));
}

static void _check(const dt_imgid_t imgid, const char *text)
{
  char path[PATH_MAX];
  gchar *found = NULL;
  assert_true(dt_deblur_cache_path(imgid, 0, FALSE, path, sizeof(path)));
  assert_true(g_file_get_contents(path, &found, NULL, NULL));
  assert_string_equal(found, text);
  g_free(found);
}

static void _check_none(const dt_imgid_t imgid)
{
  char path[PATH_MAX];
  if(dt_deblur_cache_path(imgid, 0, FALSE, path, sizeof(path)))
    assert_false(g_file_test(path, G_FILE_TEST_EXISTS));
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
  const dt_imgid_t imgid = dt_test_catalog_import_copy("duplicate", &dir);
  assert_true(dt_is_valid_imgid(imgid));
  g_free(dir);

  // nothing to copy
  const dt_imgid_t none = _duplicate(imgid);
  _check_none(none);

  _save(imgid, "one");
  const dt_imgid_t dup = _duplicate(imgid);
  _check(dup, "one");

  // independent afterwards, in both directions
  _save(imgid, "two");
  _check(dup, "one");
  _save(dup, "three");
  _check(imgid, "two");

  // copying again replaces the target's result; without a source it stays
  dt_deblur_cache_copy(imgid, dup);
  _check(dup, "two");
  dt_deblur_cache_copy(none, dup);
  _check(dup, "two");
}

static void test_read_only_folder(void **state)
{
  gchar *dir;
  const dt_imgid_t imgid = dt_test_catalog_import_copy("readonly", &dir);
  assert_true(dt_is_valid_imgid(imgid));
  _save(imgid, "one");
  assert_int_equal(g_chmod(dir, 0555), 0);
  if(g_access(dir, W_OK) == 0)
  {
    // running as root, or on Windows
    g_free(dir);
    skip();
  }

  // from the folder to the cache directory, and within it
  const dt_imgid_t dup = _duplicate(imgid);
  _check(dup, "one");
  gchar *sidecar = g_build_filename(dir, "a_01.crw.deblur.tif", NULL);
  assert_false(g_file_test(sidecar, G_FILE_TEST_EXISTS));
  _check(_duplicate(dup), "one");

  assert_int_equal(g_chmod(dir, 0755), 0);
  g_free(sidecar);
  g_free(dir);
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_duplicate),
    cmocka_unit_test(test_read_only_folder),
  };
  return cmocka_run_group_tests(tests, dt_test_catalog_setup_file_library, dt_test_catalog_teardown);
}
