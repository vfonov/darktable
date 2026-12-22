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

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>

#include <cmocka.h>

#include "iop/depthmask.c"

#ifdef _WIN32
#include "win/main_wrapper.h"
#endif

static const float EPS = 1e-5f;

static void _test_range(void **state)
{
  const dt_iop_depthmask_params_t p
    = { .near_m = 2.0f, .near_fade = 1.0f, .far_m = 16.0f, .far_fade = 2.0f };
  // half at both distances
  assert_float_equal(_opacity(&p, 2.0f), 0.5f, EPS);
  assert_float_equal(_opacity(&p, 16.0f), 0.5f, EPS);
  // each fade ends half its width, in stops, from the distance
  assert_float_equal(_opacity(&p, 2.0f / sqrtf(2.0f)), 0.0f, EPS);
  assert_float_equal(_opacity(&p, 2.0f * sqrtf(2.0f)), 1.0f, EPS);
  assert_float_equal(_opacity(&p, 8.0f), 1.0f, EPS);
  assert_float_equal(_opacity(&p, 32.0f), 0.0f, EPS);
  // smoothstep(1/4) and smoothstep(3/4)
  assert_float_equal(_opacity(&p, 2.0f * exp2f(-0.25f)), 0.15625f, EPS);
  assert_float_equal(_opacity(&p, 2.0f * exp2f(0.25f)), 0.84375f, EPS);
}

static void _test_open_ends(void **state)
{
  dt_iop_depthmask_params_t p
    = { .near_m = 0.0f, .near_fade = 1.0f, .far_m = 3.0f, .far_fade = 1.0f };
  assert_float_equal(_opacity(&p, 0.0f), 1.0f, EPS);
  assert_float_equal(_opacity(&p, 1.0f), 1.0f, EPS);
  assert_float_equal(_opacity(&p, 100.0f), 0.0f, EPS);
  p.near_m = 3.0f;
  p.far_m = FAR_MAX_M;
  assert_float_equal(_opacity(&p, 1.0f), 0.0f, EPS);
  assert_float_equal(_opacity(&p, 1e5f), 1.0f, EPS);
  // nothing is closer than a far distance of 0
  p.near_m = 0.0f;
  p.far_m = 0.0f;
  assert_float_equal(_opacity(&p, 0.0f), 0.0f, EPS);
  assert_float_equal(_opacity(&p, 1.0f), 0.0f, EPS);
}

static void _test_hard_edges(void **state)
{
  const dt_iop_depthmask_params_t p = { .near_m = 2.0f, .far_m = 4.0f };
  assert_float_equal(_opacity(&p, 1.999f), 0.0f, EPS);
  assert_float_equal(_opacity(&p, 2.001f), 1.0f, EPS);
  assert_float_equal(_opacity(&p, 3.999f), 1.0f, EPS);
  assert_float_equal(_opacity(&p, 4.001f), 0.0f, EPS);
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(_test_range),
    cmocka_unit_test(_test_open_ends),
    cmocka_unit_test(_test_hard_edges)
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
