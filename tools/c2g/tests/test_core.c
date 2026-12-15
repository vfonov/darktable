/* Unit tests for src/iop/c2g_core.h. Minimal harness: no external test framework. */
#include "c2g_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0, g_failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    g_checks++;                                                                \
    if(!(cond)) {                                                              \
      g_failures++;                                                            \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
    }                                                                          \
  } while(0)

#define CHECK_NEAR(a, b, tol)                                                  \
  do {                                                                         \
    const double _a = (a), _b = (b);                                           \
    g_checks++;                                                                \
    if(!(fabs(_a - _b) <= (tol))) {                                            \
      g_failures++;                                                            \
      fprintf(stderr, "%s:%d: CHECK_NEAR failed: %s = %.9g, %s = %.9g (tol %g)\n", \
              __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol));              \
    }                                                                          \
  } while(0)

#define RUN(fn)                                                                \
  do {                                                                         \
    const int _f = g_failures;                                                 \
    fn();                                                                      \
    printf("%-40s %s\n", #fn, g_failures == _f ? "ok" : "FAIL");               \
  } while(0)

/* ---------------------------------------------------------------- colour */

static void test_srgb_transfer(void)
{
  CHECK_NEAR(c2g_srgb_oetf(0.5f), 0.735356983, 1e-6);
  CHECK_NEAR(c2g_srgb_oetf(0.0f), 0.0, 1e-9);
  CHECK_NEAR(c2g_srgb_oetf(1.0f), 1.0, 1e-6);
  for(int i = 0; i <= 100; i++)
  {
    const float x = i / 100.0f;
    CHECK_NEAR(c2g_srgb_eotf(c2g_srgb_oetf(x)), x, 2e-6);
  }
}

static void test_colorspace_white_and_luminance(void)
{
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  const float white[3] = { 1.0f, 1.0f, 1.0f };
  float lab[3];
  c2g_rgb_to_lab(&cs, white, lab);
  CHECK_NEAR(lab[0], 100.0, 1e-3);
  CHECK_NEAR(lab[1], 0.0, 1e-3);
  CHECK_NEAR(lab[2], 0.0, 1e-3);
  /* luminance is row 1 of the matrix */
  const float red[3] = { 1.0f, 0.0f, 0.0f };
  CHECK_NEAR(c2g_luminance(&cs, red), 0.2126729, 1e-6);
  CHECK_NEAR(c2g_luminance(&cs, white), 1.0, 1e-5);
  /* any neutral value has a = b = 0 */
  const float grey[3] = { 0.18f, 0.18f, 0.18f };
  c2g_rgb_to_lab(&cs, grey, lab);
  CHECK_NEAR(lab[0], 49.4961, 1e-3);
  CHECK_NEAR(lab[1], 0.0, 1e-4);
  CHECK_NEAR(lab[2], 0.0, 1e-4);
}

static void test_colorspace_known_patch(void)
{
  /* linear sRGB red, D65 white: CIELAB (53.2408, 80.0925, 67.2032) */
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  const float red[3] = { 1.0f, 0.0f, 0.0f };
  float lab[3];
  c2g_rgb_to_lab(&cs, red, lab);
  CHECK_NEAR(lab[0], 53.2408, 0.01);
  CHECK_NEAR(lab[1], 80.0925, 0.05);
  CHECK_NEAR(lab[2], 67.2032, 0.05);
}

static void test_colorspace_white_from_matrix(void)
{
  /* a D50-adapted matrix (as darktable uses) must give L=100, a=b=0 for RGB white too */
  const float m_d50[3][3] = { { 0.4360747f, 0.3850649f, 0.1430804f },
                              { 0.2225045f, 0.7168786f, 0.0606169f },
                              { 0.0139322f, 0.0971045f, 0.7141733f } };
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, m_d50);
  const float white[3] = { 1.0f, 1.0f, 1.0f };
  float lab[3];
  c2g_rgb_to_lab(&cs, white, lab);
  CHECK_NEAR(lab[0], 100.0, 1e-3);
  CHECK_NEAR(lab[1], 0.0, 1e-3);
  CHECK_NEAR(lab[2], 0.0, 1e-3);
}

static void test_lstar_roundtrip(void)
{
  CHECK_NEAR(c2g_lstar_from_y(0.18f), 49.4961, 1e-3);
  CHECK_NEAR(c2g_lstar_from_y(1.0f), 100.0, 1e-4);
  CHECK_NEAR(c2g_lstar_from_y(0.0f), 0.0, 1e-6);
  for(int i = 0; i <= 200; i++)
  {
    const float y = i / 200.0f;
    CHECK_NEAR(c2g_y_from_lstar(c2g_lstar_from_y(y)), y, 1e-5);
  }
}

static void test_din99(void)
{
  float din[3];
  const float white[3] = { 100.0f, 0.0f, 0.0f };
  c2g_lab_to_din99(white, din);
  CHECK_NEAR(din[0], 100.0, 0.01); /* 105.51 ln(1 + 1.58) */
  CHECK_NEAR(din[1], 0.0, 1e-6);
  CHECK_NEAR(din[2], 0.0, 1e-6);
  /* hand-computed: Lab (50, 20, -30) */
  const float lab[3] = { 50.0f, 20.0f, -30.0f };
  c2g_lab_to_din99(lab, din);
  const double c16 = cos(16.0 * C2G_PI / 180.0), s16 = sin(16.0 * C2G_PI / 180.0);
  const double e = 20.0 * c16 - 30.0 * s16;
  const double f = 0.7 * (-20.0 * s16 - 30.0 * c16);
  const double C = sqrt(e * e + f * f);
  const double Cp = log(1.0 + 0.045 * C) / 0.045;
  CHECK_NEAR(din[0], 105.51 * log(1.0 + 0.0158 * 50.0), 1e-3);
  CHECK_NEAR(din[1], e * Cp / C, 1e-3);
  CHECK_NEAR(din[2], f * Cp / C, 1e-3);
}

int main(void)
{
  RUN(test_srgb_transfer);
  RUN(test_colorspace_white_and_luminance);
  RUN(test_colorspace_known_patch);
  RUN(test_colorspace_white_from_matrix);
  RUN(test_lstar_roundtrip);
  RUN(test_din99);
  printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
