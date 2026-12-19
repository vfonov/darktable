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
/*
 * cmocka unit tests for the module iop/c2g.c and its algorithms in
 * iop/c2g_core.h
 *
 * Please see README.md for more detailed documentation.
 */
#include <limits.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <math.h>

#include <cmocka.h>

#include "../util/assert.h"
#include "../util/tracing.h"

#include "iop/c2g.c"

#ifdef _WIN32
#include "win/main_wrapper.h"
#endif

/*
 * DEFINITIONS
 */

// test images are small, so the spatial methods use a small radius
#define W 64
#define H 48
#define N (W * H)

enum { M_GLOBAL, M_STRESS, M_GRADIENT, M_STRESS_AD, M_COUNT };
static const char *method_name[M_COUNT]
  = { "global", "STRESS", "gradient", "STRESS-AD" };

/*
 * HELPERS
 */

// gray (linear Y) of an interleaved RGB image (stride 3) with each method
static void _run(const int method, const float *rgb, float *gray,
                 const int w, const int h)
{
  const c2g_roi_t roi = { w, h, 0.0f, 0.0f, 1.0f };
  switch(method)
  {
    case M_GLOBAL:
    {
      c2g_global_params_t p;
      c2g_global_params_init(&p, C2G_VARIANT_RTCPD, 1, c2g_srgb_to_xyz_d65);
      p.weights[0] = 0.6f;
      p.weights[1] = 0.3f;
      p.weights[2] = 0.1f;
      c2g_global_apply(rgb, gray, (size_t)w * h, &p);
      break;
    }
    case M_STRESS:
    {
      c2g_stress_params_t p;
      c2g_stress_params_init(&p);
      p.radius = 30.0f;
      c2g_stress(rgb, gray, roi, &p);
      break;
    }
    case M_GRADIENT:
    {
      c2g_gradient_params_t p;
      c2g_gradient_params_init(&p, c2g_srgb_to_xyz_d65);
      p.radius = 30.0f;
      assert_int_equal(c2g_gradient(rgb, gray, roi, &p), 0);
      break;
    }
    default:
    {
      c2g_stread_params_t p;
      c2g_stread_params_init(&p);
      p.radius = 30.0f;
      assert_int_equal(c2g_stread(rgb, gray, roi, &p, NULL), 0);
      break;
    }
  }
}

static float *_image(void)
{
  return calloc((size_t)3 * N, sizeof(float));
}

// red and green of equal luminance Y = 0.2 (sRGB primaries)
static void _isoluminant_pair(float red[3], float green[3])
{
  const float y = 0.2f;
  red[0] = y / c2g_srgb_to_xyz_d65[1][0];
  red[1] = red[2] = 0.0f;
  green[1] = y / c2g_srgb_to_xyz_d65[1][1];
  green[0] = green[2] = 0.0f;
}

/*
 * TEST FUNCTIONS
 */

static void test_name(void **state)
{
  assert_string_equal(name(), "color to gray");
}

static void test_default_group(void **state)
{
  assert_int_equal(default_group(), IOP_GROUP_COLOR | IOP_GROUP_EFFECTS);
}

static void test_legacy_params_v1(void **state)
{
  // version 1 is version 3 without the STRESS-AD and brightness fields
  dt_iop_c2g_params_t v1;
  memset(&v1, 0, sizeof(v1));
  v1.method = C2G_GRADIENT;
  v1.strength = 0.5f;
  v1.radius = 123.0f;
  v1.weights[2] = 0.25f;
  v1.grad_diffusion = DT_C2G_DIFFUSION_ISOTROPIC;
  const size_t v1_size = offsetof(dt_iop_c2g_params_t, stread_attachment);

  void *out = NULL;
  int32_t out_size = 0;
  int out_version = 0;
  assert_int_equal(legacy_params(NULL, &v1, 1, &out, &out_size,
                                 &out_version), 0);
  assert_int_equal(out_version, 3);
  assert_int_equal(out_size, sizeof(dt_iop_c2g_params_t));

  const dt_iop_c2g_params_t *n = out;
  assert_memory_equal(n, &v1, v1_size);
  assert_float_equal(n->stread_attachment, 2.0f, 0.0f);
  assert_int_equal(n->stread_steps, 4);
  assert_float_equal(n->stread_sigma, 0.0f, 0.0f);
  assert_int_equal(n->preserve_brightness, FALSE);
  assert_float_equal(n->brightness_radius, 150.0f, 0.0f);
  free(out);

  // unknown versions are refused
  assert_int_not_equal(legacy_params(NULL, &v1, 4, &out, &out_size,
                                     &out_version), 0);
}

static void test_legacy_params_v2(void **state)
{
  // version 2 is version 3 without the brightness fields
  dt_iop_c2g_params_t v2;
  memset(&v2, 0, sizeof(v2));
  v2.method = C2G_STRESS_AD;
  v2.strength = 0.5f;
  v2.radius = 123.0f;
  v2.stread_attachment = 7.0f;
  v2.stread_steps = 9;
  v2.stread_sigma = 1.5f;
  const size_t v2_size = offsetof(dt_iop_c2g_params_t, preserve_brightness);

  void *out = NULL;
  int32_t out_size = 0;
  int out_version = 0;
  assert_int_equal(legacy_params(NULL, &v2, 2, &out, &out_size,
                                 &out_version), 0);
  assert_int_equal(out_version, 3);
  assert_int_equal(out_size, sizeof(dt_iop_c2g_params_t));

  const dt_iop_c2g_params_t *n = out;
  assert_memory_equal(n, &v2, v2_size);
  assert_int_equal(n->preserve_brightness, FALSE);
  assert_float_equal(n->brightness_radius, 150.0f, 0.0f);
  free(out);
}

static void test_uniform_stays_uniform(void **state)
{
  float *rgb = _image();
  float *gray = calloc(N, sizeof(float));
  for(int k = 0; k < N; k++)
  {
    rgb[3 * k + 0] = 0.6f;
    rgb[3 * k + 1] = 0.3f;
    rgb[3 * k + 2] = 0.1f;
  }
  for(int m = 0; m < M_COUNT; m++)
  {
    TR_DEBUG("method %s", method_name[m]);
    _run(m, rgb, gray, W, H);
    float mn = gray[0], mx = gray[0];
    for(int k = 0; k < N; k++)
    {
      mn = fminf(mn, gray[k]);
      mx = fmaxf(mx, gray[k]);
    }
    assert_float_equal(mx, mn, 1e-5f);
  }
  free(gray);
  free(rgb);
}

static void test_gray_ramp_stays_monotone(void **state)
{
  // a neutral ramp has no color contrast: every method must keep its order
  float *rgb = _image();
  float *gray = calloc(N, sizeof(float));
  for(int k = 0; k < N; k++)
  {
    const float v = 0.02f + 0.9f * (float)(k % W) / (W - 1);
    rgb[3 * k + 0] = rgb[3 * k + 1] = rgb[3 * k + 2] = v;
  }
  for(int m = 0; m < M_COUNT; m++)
  {
    _run(m, rgb, gray, W, H);
    float col[W];
    for(int i = 0; i < W; i++)
    {
      double s = 0.0;
      for(int j = 0; j < H; j++) s += gray[j * W + i];
      col[i] = (float)(s / H);
    }
    if(m == M_STRESS)
    {
      // STRESS samples pseudo-randomly, so its columns are noisy: Kendall
      // tau of the column means against the ramp
      long concordant = 0, discordant = 0;
      for(int a = 0; a < W; a++)
        for(int b = a + 1; b < W; b++)
        {
          concordant += col[b] > col[a];
          discordant += col[b] < col[a];
        }
      const double tau
        = (double)(concordant - discordant) / (concordant + discordant);
      TR_DEBUG("method %s: Kendall tau %.3f", method_name[m], tau);
      assert_true(tau > 0.9);
    }
    else
    {
      TR_DEBUG("method %s", method_name[m]);
      for(int i = 1; i < W; i++) assert_true(col[i] >= col[i - 1] - 1e-5f);
    }
  }
  free(gray);
  free(rgb);
}

static void test_isoluminant_contrast(void **state)
{
  // left half red, right half green, both Y = 0.2: luminance renders them
  // the same gray, every c2g method must separate them by at least 3 L*
  float red[3], green[3];
  _isoluminant_pair(red, green);
  float *rgb = _image();
  float *gray = calloc(N, sizeof(float));
  for(int k = 0; k < N; k++)
  {
    const float *c = (k % W) < W / 2 ? red : green;
    for(int ch = 0; ch < 3; ch++) rgb[3 * k + ch] = c[ch];
  }
  for(int m = 0; m < M_COUNT; m++)
  {
    _run(m, rgb, gray, W, H);
    double left = 0.0, right = 0.0;
    for(int j = 0; j < H; j++)
      for(int i = 0; i < W / 2; i++)
      {
        left += c2g_lstar_from_y(gray[j * W + i]);
        right += c2g_lstar_from_y(gray[j * W + W / 2 + i]);
      }
    const double diff = fabs(left - right) / (N / 2);
    TR_DEBUG("method %s: |L*(red) - L*(green)| = %.2f", method_name[m], diff);
    assert_true(diff > 3.0);
  }
  free(gray);
  free(rgb);
}

static void test_deterministic(void **state)
{
  // STRESS samples pseudo-randomly: the hash seed makes it repeatable
  float red[3], green[3];
  _isoluminant_pair(red, green);
  float *rgb = _image();
  float *a = calloc(N, sizeof(float));
  float *b = calloc(N, sizeof(float));
  for(int k = 0; k < N; k++)
  {
    const float *c = ((k % W) / 8 + (k / W) / 8) % 2 ? red : green;
    for(int ch = 0; ch < 3; ch++) rgb[3 * k + ch] = c[ch];
  }
  for(int m = 0; m < M_COUNT; m++)
  {
    TR_DEBUG("method %s", method_name[m]);
    _run(m, rgb, a, W, H);
    _run(m, rgb, b, W, H);
    assert_memory_equal(a, b, sizeof(float) * N);
  }
  free(b);
  free(a);
  free(rgb);
}

static void test_operator_stencil(void **state)
{
  // the 3x3 stencil used to build the multigrid hierarchy equals the
  // matrix-free operator alpha I + tau G^T D G applied to unit vectors
  enum { SW = 9, SH = 7, SN = SW * SH };
  float d11[SN], d12[SN], d22[SN], e[SN], y[SN];
  for(int k = 0; k < SN; k++)
  {
    const float th = 0.37f * k;
    const float l1 = 0.05f + 0.9f * (float)((k * 7) % 11) / 10.0f;
    const float c = cosf(th), s = sinf(th);
    d11[k] = l1 * c * c + s * s;
    d12[k] = (l1 - 1.0f) * c * s;
    d22[k] = l1 * s * s + c * c;
  }
  const c2g__op_t op = { d11, d12, d22, SW, SH, 1.5f, 3.0f };
  for(int q = 0; q < SN; q++)
  {
    memset(e, 0, sizeof(e));
    e[q] = 1.0f;
    c2g__op_apply(&op, e, y);
    float s[9];
    c2g__op_stencil(&op, q % SW, q / SW, 0, s);
    for(int t = 0; t < 9; t++)
    {
      const int i = q % SW + t % 3 - 1, j = q / SW + t / 3 - 1;
      const float expect
        = (i >= 0 && j >= 0 && i < SW && j < SH) ? y[j * SW + i] : 0.0f;
      assert_float_equal(s[t], expect, 1e-5f);
    }
  }
}

static void test_solver(void **state)
{
  // (I + tau A) x = b with large tau and edge-stopping coefficients:
  // PCG with the black-box multigrid recovers x in few iterations
  enum { SW = 120, SH = 90, SN = SW * SH };
  float *d11 = malloc(sizeof(float) * SN);
  float *d12 = malloc(sizeof(float) * SN);
  float *d22 = malloc(sizeof(float) * SN);
  float *xs = malloc(sizeof(float) * SN);
  float *b = malloc(sizeof(float) * SN);
  float *x = calloc(SN, sizeof(float));
  for(int k = 0; k < SN; k++)
  {
    const int i = k % SW, j = k / SW;
    const float edge
      = (abs(i - 50) < 2 || abs(j - 20 - i / 2) < 2) ? 1e-4f : 1.0f;
    d11[k] = d22[k] = edge;
    d12[k] = 0.3f * edge;
    xs[k] = 0.4f + 0.3f * sinf(0.05f * i) + 0.2f * (j > 40);
  }
  const c2g__op_t op = { d11, d12, d22, SW, SH, 1.0f, 5000.0f };
  c2g__op_apply(&op, xs, b);
  c2g__mg_t mg;
  c2g__mg_build(&mg, &op);
  int iterations = 0;
  double residual = 0.0;
  c2g__pcg_run(&mg, b, x, 500, 1e-6, &iterations, &residual);
  c2g__mg_free(&mg);
  TR_DEBUG("%d PCG iterations, residual %.2e", iterations, residual);
  assert_true(residual < 1e-6);
  assert_true(iterations < 40);
  for(int k = 0; k < SN; k++) assert_float_equal(x[k], xs[k], 1e-3f);
  free(x);
  free(b);
  free(xs);
  free(d22);
  free(d12);
  free(d11);
}

/*
 * MAIN FUNCTION
 */
int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_name),
    cmocka_unit_test(test_default_group),
    cmocka_unit_test(test_legacy_params_v1),
    cmocka_unit_test(test_legacy_params_v2),
    cmocka_unit_test(test_uniform_stays_uniform),
    cmocka_unit_test(test_gray_ramp_stays_monotone),
    cmocka_unit_test(test_isoluminant_contrast),
    cmocka_unit_test(test_deterministic),
    cmocka_unit_test(test_operator_stencil),
    cmocka_unit_test(test_solver)
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
