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

/* ---------------------------------------------------------------- global */

static void test_global_candidates(void)
{
  float w[C2G_GLOBAL_NCAND][3];
  CHECK(c2g_global_candidates(w) == 66);
  int has_pure[3] = { 0, 0, 0 };
  for(int i = 0; i < 66; i++)
  {
    CHECK_NEAR(w[i][0] + w[i][1] + w[i][2], 1.0, 1e-6);
    CHECK(w[i][0] >= 0.0f && w[i][1] >= 0.0f && w[i][2] >= 0.0f);
    for(int c = 0; c < 3; c++) has_pure[c] |= w[i][c] > 0.999f;
    for(int j = 0; j < i; j++) /* all distinct */
      CHECK(fabsf(w[i][0] - w[j][0]) + fabsf(w[i][1] - w[j][1]) > 0.05f);
  }
  CHECK(has_pure[0] && has_pure[1] && has_pure[2]);
}

static void test_downsample_constant(void)
{
  const int w = 157, h = 101, stride = 4;
  float *in = malloc(sizeof(float) * stride * w * h);
  for(int k = 0; k < w * h; k++) { in[4 * k] = 0.2f; in[4 * k + 1] = 0.5f; in[4 * k + 2] = 0.7f; in[4 * k + 3] = 9.0f; }
  float out[64 * 64 * 3];
  c2g_downsample_area(in, w, h, stride, 64, 64, out);
  float maxerr = 0.0f;
  for(int k = 0; k < 64 * 64; k++)
  {
    maxerr = fmaxf(maxerr, fabsf(out[3 * k] - 0.2f));
    maxerr = fmaxf(maxerr, fabsf(out[3 * k + 1] - 0.5f));
    maxerr = fmaxf(maxerr, fabsf(out[3 * k + 2] - 0.7f));
  }
  CHECK(maxerr < 1e-5f);
  /* the mean is preserved for non-constant input */
  double sum_in = 0.0, sum_out = 0.0;
  for(int k = 0; k < w * h; k++) { in[4 * k] = (float)((k * 7919) % 1000) / 1000.0f; sum_in += in[4 * k]; }
  c2g_downsample_area(in, w, h, stride, 64, 64, out);
  for(int k = 0; k < 64 * 64; k++) sum_out += out[3 * k];
  CHECK_NEAR(sum_out / (64 * 64), sum_in / (w * h), 1e-4);
  free(in);
}

static void test_global_pairs(void)
{
  const int w = 64, h = 64, n = w * h;
  const int maxp = c2g_global_max_pairs(w, h);
  CHECK(maxp == (w - 1) * h + w * (h - 1) + n);
  int *a1 = malloc(sizeof(int) * maxp), *b1 = malloc(sizeof(int) * maxp);
  int *a2 = malloc(sizeof(int) * maxp), *b2 = malloc(sizeof(int) * maxp);
  const int n1 = c2g_global_pairs(w, h, 42, a1, b1);
  const int n2 = c2g_global_pairs(w, h, 42, a2, b2);
  CHECK(n1 == maxp && n2 == n1);
  int same = 1, self = 0, oob = 0;
  for(int i = 0; i < n1; i++)
  {
    same &= a1[i] == a2[i] && b1[i] == b2[i];
    self += a1[i] == b1[i];
    oob += a1[i] < 0 || a1[i] >= n || b1[i] < 0 || b1[i] >= n;
  }
  CHECK(same);
  CHECK(self == 0);
  CHECK(oob == 0);
  /* a different seed changes the random pairs only */
  c2g_global_pairs(w, h, 43, a2, b2);
  int diff_local = 0, diff_rand = 0;
  const int nlocal = (w - 1) * h + w * (h - 1);
  for(int i = 0; i < n1; i++)
    if(b1[i] != b2[i])
    {
      if(i < nlocal) diff_local++;
      else diff_rand++;
    }
  CHECK(diff_local == 0);
  CHECK(diff_rand > n / 2);
  free(a1); free(b1); free(a2); free(b2);
}

static void test_rtcpd_energy_hand(void)
{
  /* two pixels, one pair: gray difference dg, contrast delta */
  const float enc[6] = { 0.6f, 0.2f, 0.1f, 0.3f, 0.4f, 0.5f };
  const float delta[1] = { 0.2f };
  const int pa[1] = { 0 }, pb[1] = { 1 };
  const float w[3] = { 0.5f, 0.3f, 0.2f };
  const double sigma = 0.05;
  const double g0 = 0.5 * 0.6 + 0.3 * 0.2 + 0.2 * 0.1, g1 = 0.5 * 0.3 + 0.3 * 0.4 + 0.2 * 0.5;
  const double dg = g0 - g1, s2 = 2 * sigma * sigma;
  const double expect = -log(exp(-(dg - 0.2) * (dg - 0.2) / s2) + exp(-(dg + 0.2) * (dg + 0.2) / s2));
  CHECK_NEAR(c2g_rtcpd_energy(enc, delta, pa, pb, 1, w, sigma), expect, 1e-6 * fabs(expect));
  /* large mismatch must not overflow to inf */
  const float delta_big[1] = { 1.5f };
  CHECK(isfinite(c2g_rtcpd_energy(enc, delta_big, pa, pb, 1, w, sigma)));
}

static void test_gcs_objective_hand(void)
{
  /* GcsDecolor Eq. 18 on 3 pairs, computed by hand in double precision */
  const float enc[12] = { 0.9f, 0.1f, 0.2f, 0.2f, 0.8f, 0.3f, 0.5f, 0.5f, 0.5f, 0.1f, 0.1f, 0.9f };
  const int pa[3] = { 0, 1, 2 }, pb[3] = { 1, 2, 3 };
  const float w[3] = { 0.3f, 0.6f, 0.1f };
  const double eps = 0.25;
  double expect = 0.0;
  for(int k = 0; k < 3; k++)
  {
    double dg = 0.0;
    for(int c = 0; c < 3; c++) dg += (double)w[c] * ((double)enc[3 * pa[k] + c] - enc[3 * pb[k] + c]);
    dg = fabs(dg);
    for(int c = 0; c < 3; c++)
    {
      const double di = fabs((double)enc[3 * pa[k] + c] - enc[3 * pb[k] + c]) + eps;
      expect -= 2.0 * di * dg / (di * di + dg * dg);
    }
  }
  CHECK_NEAR(c2g_gcs_objective(enc, pa, pb, 3, w, eps), expect, 1e-9);
  /* bounded in [-3|P|, 0]: each term is a similarity in [0, 1] */
  const double o = c2g_gcs_objective(enc, pa, pb, 3, w, eps);
  CHECK(o <= 0.0 && o >= -9.0);
}

static void test_gcs_pair_filter(void)
{
  /* smooth low-contrast image: most neighbour pairs are closer than 0.07 */
  const int w = 64, h = 64;
  float *img = malloc(sizeof(float) * 3 * w * h);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float *p = img + 3 * (y * w + x);
      p[0] = 0.2f + 0.5f * x / w;
      p[1] = 0.3f;
      p[2] = 0.6f - 0.4f * y / h;
    }
  c2g_global_params_t p;
  c2g_global_params_init(&p, C2G_VARIANT_GCS, 1, c2g_srgb_to_xyz_d65);
  CHECK_NEAR(p.pair_threshold, 0.07, 1e-7);
  c2g_global_estimate(img, w, h, &p);
  const int filtered = p.npairs;
  p.pair_threshold = 0.0f;
  c2g_global_estimate(img, w, h, &p);
  CHECK(p.npairs == c2g_global_max_pairs(w, h));
  CHECK(filtered < p.npairs / 2); /* local pairs dropped, random ones mostly kept */
  CHECK(filtered > 0);
  free(img);
}

static float *make_gray_ramp(int w, int h, int stride)
{
  float *img = malloc(sizeof(float) * stride * w * h);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
      for(int c = 0; c < stride; c++) img[stride * (y * w + x) + c] = c2g_y_from_lstar(100.0f * x / (w - 1));
  return img;
}

static float *make_isoluminant(int w, int h, int stride, const c2g_colorspace_t *cs)
{
  /* left half reddish, right half greenish, both at L* = 60 (sRGB linear values from Lab) */
  const float red[3] = { 0.703556f, 0.168871f, 0.150157f }; /* Lab (60, 40, 22) */
  const float grn[3] = { 0.072869f, 0.359042f, 0.124230f }; /* Lab (60,-40, 25) */
  float *img = malloc(sizeof(float) * stride * w * h);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
      for(int c = 0; c < 3; c++) img[stride * (y * w + x) + c] = (x < w / 2 ? red : grn)[c];
  (void)cs;
  return img;
}

static void test_global_neutral_identity(void)
{
  const int w = 200, h = 40, stride = 3;
  float *img = make_gray_ramp(w, h, stride);
  for(int variant = 0; variant < 2; variant++)
    for(int enc = 0; enc < 2; enc++)
    {
      c2g_global_params_t p;
      c2g_global_params_init(&p, variant, enc, c2g_srgb_to_xyz_d65);
      p.stride = stride;
      c2g_global_estimate(img, w, h, &p);
      CHECK_NEAR(p.weights[0] + p.weights[1] + p.weights[2], 1.0, 1e-6);
      float *gray = malloc(sizeof(float) * w * h);
      c2g_global_apply(img, gray, (size_t)w * h, &p);
      float maxerr = 0.0f;
      for(int k = 0; k < w * h; k++) maxerr = fmaxf(maxerr, fabsf(gray[k] - img[stride * k]));
      CHECK(maxerr < 1e-5f);
      free(gray);
    }
  free(img);
}

static void test_global_isoluminant_not_flat(void)
{
  const int w = 128, h = 64, stride = 4;
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  float *img = make_isoluminant(w, h, stride, &cs);
  float lab_r[3], lab_g[3];
  c2g_rgb_to_lab(&cs, img, lab_r);
  c2g_rgb_to_lab(&cs, img + stride * (w - 1), lab_g);
  CHECK_NEAR(lab_r[0], lab_g[0], 0.5); /* the fixture is isoluminant */
  for(int variant = 0; variant < 2; variant++)
  {
    c2g_global_params_t p;
    c2g_global_params_init(&p, variant, 1, c2g_srgb_to_xyz_d65);
    p.stride = stride;
    c2g_global_estimate(img, w, h, &p);
    float *gray = malloc(sizeof(float) * w * h);
    c2g_global_apply(img, gray, (size_t)w * h, &p);
    const float dl = fabsf(c2g_lstar_from_y(gray[0]) - c2g_lstar_from_y(gray[w - 1]));
    CHECK(dl > 10.0f);
    free(gray);
  }
  free(img);
}

static void test_global_apply_weighted_sum(void)
{
  const float rgb[6] = { 0.1f, 0.5f, 0.9f, 0.7f, 0.2f, 0.05f };
  c2g_global_params_t p;
  c2g_global_params_init(&p, 0, 0, c2g_srgb_to_xyz_d65);
  p.stride = 3;
  p.weights[0] = 0.2f; p.weights[1] = 0.3f; p.weights[2] = 0.5f;
  float g[2];
  c2g_global_apply(rgb, g, 2, &p);
  CHECK_NEAR(g[0], 0.2 * 0.1 + 0.3 * 0.5 + 0.5 * 0.9, 1e-6);
  p.encoding = 1; /* perceptual: mix the encoded values, decode the result */
  c2g_global_apply(rgb, g, 2, &p);
  const float e = 0.2f * c2g_srgb_oetf(0.7f) + 0.3f * c2g_srgb_oetf(0.2f) + 0.5f * c2g_srgb_oetf(0.05f);
  CHECK_NEAR(g[1], c2g_srgb_eotf(e), 1e-6);
}

static void test_global_deterministic(void)
{
  const int w = 300, h = 200, stride = 3;
  float *img = malloc(sizeof(float) * stride * w * h);
  for(int k = 0; k < stride * w * h; k++) img[k] = (float)((k * 2654435761u) % 1000u) / 1000.0f;
  c2g_global_params_t p1, p2;
  c2g_global_params_init(&p1, 0, 1, c2g_srgb_to_xyz_d65);
  c2g_global_params_init(&p2, 0, 1, c2g_srgb_to_xyz_d65);
  p1.stride = p2.stride = stride;
  c2g_global_estimate(img, w, h, &p1);
  c2g_global_estimate(img, w, h, &p2);
  CHECK(memcmp(p1.weights, p2.weights, sizeof(p1.weights)) == 0);
  free(img);
}

static void test_poly_terms(void)
{
  /* OpenCV order: r outer, g, b inner, 0 < r+g+b <= 2 */
  int e[C2G_POLY_NTERMS][3];
  CHECK(c2g_poly_terms(e) == 9);
  const int expect[9][3] = { { 0, 0, 1 }, { 0, 0, 2 }, { 0, 1, 0 }, { 0, 1, 1 }, { 0, 2, 0 },
                             { 1, 0, 0 }, { 1, 0, 1 }, { 1, 1, 0 }, { 2, 0, 0 } };
  CHECK(memcmp(e, expect, sizeof(expect)) == 0);
}

static void test_poly_isoluminant_and_deterministic(void)
{
  const int w = 128, h = 64, stride = 3;
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  float *img = make_isoluminant(w, h, stride, &cs);
  c2g_poly_params_t p1, p2;
  c2g_poly_params_init(&p1, 1, c2g_srgb_to_xyz_d65);
  c2g_poly_params_init(&p2, 1, c2g_srgb_to_xyz_d65);
  c2g_poly_estimate(img, w, h, &p1);
  c2g_poly_estimate(img, w, h, &p2);
  CHECK(memcmp(p1.weights, p2.weights, sizeof(p1.weights)) == 0);
  CHECK(p1.iterations >= 1 && p1.iterations <= 16);
  float *gray = malloc(sizeof(float) * w * h);
  c2g_poly_apply(img, gray, (size_t)w * h, &p1, 1);
  /* min-max normalised (in the encoded domain): two colours -> 0 and 1 */
  CHECK_NEAR(fabsf(c2g_srgb_oetf(gray[0]) - c2g_srgb_oetf(gray[w - 1])), 1.0, 1e-5);
  free(gray);
  free(img);
}

/* ---------------------------------------------------------------- STRESS */

/* textured colour test image: smooth colour field plus hashed noise blocks */
static float *make_texture(int w, int h, int stride)
{
  float *img = malloc(sizeof(float) * stride * w * h);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float *p = img + stride * ((size_t)y * w + x);
      const uint64_t hb = c2g_hash4(7, (uint64_t)(x / 8), (uint64_t)(y / 8), 0);
      const float n = c2g_hash_to_unit(hb);
      p[0] = 0.15f + 0.6f * x / w * n;
      p[1] = 0.2f + 0.5f * (1.0f - n) * y / h;
      p[2] = 0.1f + 0.4f * n;
      for(int c = 3; c < stride; c++) p[c] = 1.0f;
    }
  return img;
}

static c2g_stress_params_t stress_defaults(float radius, int stride)
{
  c2g_stress_params_t p;
  c2g_stress_params_init(&p);
  p.radius = radius;
  p.stride = stride;
  return p;
}

static void test_stress_defaults(void)
{
  c2g_stress_params_t p;
  c2g_stress_params_init(&p);
  CHECK_NEAR(p.radius, 300.0, 0.0);
  CHECK(p.samples == 4);
  CHECK(p.iterations == 10);
  CHECK(p.enhance_shadows == 0);
}

static void test_stress_sample_stateless(void)
{
  /* same (pixel, attempt) -> same offset, independent of call order */
  float lut_c[C2G_STRESS_ANGLE_PRIME], lut_s[C2G_STRESS_ANGLE_PRIME];
  c2g_stress_luts(lut_c, lut_s);
  float a1[2], b1[2], a2[2], b2[2];
  c2g_stress_offset(99, 12, 34, 5, 100.0f, lut_c, lut_s, a1);
  c2g_stress_offset(99, 56, 78, 9, 100.0f, lut_c, lut_s, b1);
  c2g_stress_offset(99, 56, 78, 9, 100.0f, lut_c, lut_s, b2);
  c2g_stress_offset(99, 12, 34, 5, 100.0f, lut_c, lut_s, a2);
  CHECK(a1[0] == a2[0] && a1[1] == a2[1]);
  CHECK(b1[0] == b2[0] && b1[1] == b2[1]);
  CHECK(a1[0] != b1[0]);
  /* radius distribution: r = u^2 R, so mean r = R/3 */
  double sum = 0.0;
  for(int a = 0; a < 20000; a++)
  {
    float o[2];
    c2g_stress_offset(99, 1, 2, a, 100.0f, lut_c, lut_s, o);
    sum += sqrt(o[0] * o[0] + o[1] * o[1]);
  }
  CHECK_NEAR(sum / 20000.0, 100.0 / 3.0, 1.0);
}

static void test_stress_tiled_equals_whole(void)
{
  const int w = 160, h = 120, stride = 4;
  float *img = make_texture(w, h, stride);
  c2g_stress_params_t p = stress_defaults(20.0f, stride);
  float *whole = malloc(sizeof(float) * w * h);
  const c2g_roi_t roi = { w, h, 0.0f, 0.0f, 1.0f };
  c2g_stress(img, whole, roi, &p);

  const int m = c2g_stress_margin(&p, 1.0f);
  CHECK(m >= 21);
  int mismatches = 0;
  for(int ty = 0; ty < 2; ty++)
    for(int tx = 0; tx < 2; tx++)
    {
      /* output tile [ox0, ox1) x [oy0, oy1), input tile expanded by the margin, clamped */
      const int ox0 = tx * w / 2, ox1 = (tx + 1) * w / 2, oy0 = ty * h / 2, oy1 = (ty + 1) * h / 2;
      const int ix0 = ox0 - m < 0 ? 0 : ox0 - m, ix1 = ox1 + m > w ? w : ox1 + m;
      const int iy0 = oy0 - m < 0 ? 0 : oy0 - m, iy1 = oy1 + m > h ? h : oy1 + m;
      const int tw = ix1 - ix0, th = iy1 - iy0;
      float *tin = malloc(sizeof(float) * stride * tw * th), *tout = malloc(sizeof(float) * tw * th);
      for(int y = 0; y < th; y++)
        memcpy(tin + (size_t)stride * y * tw, img + (size_t)stride * ((iy0 + y) * w + ix0), sizeof(float) * stride * tw);
      const c2g_roi_t troi = { tw, th, (float)ix0, (float)iy0, 1.0f };
      c2g_stress(tin, tout, troi, &p);
      for(int y = oy0; y < oy1; y++)
        for(int x = ox0; x < ox1; x++)
          mismatches += tout[(y - iy0) * tw + (x - ix0)] != whole[y * w + x];
      free(tin);
      free(tout);
    }
  CHECK(mismatches == 0);
  free(whole);
  free(img);
}

static double corr(const float *a, const float *b, size_t n)
{
  double ma = 0, mb = 0, sab = 0, saa = 0, sbb = 0;
  for(size_t i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n;
  mb /= n;
  for(size_t i = 0; i < n; i++)
  {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) * (a[i] - ma);
    sbb += (b[i] - mb) * (b[i] - mb);
  }
  return sab / sqrt(saa * sbb);
}

/* box-downsample a single-channel or strided image by an integer factor f */
static float *box_down(const float *in, int w, int h, int stride, int f)
{
  const int ow = w / f, oh = h / f;
  float *out = malloc(sizeof(float) * stride * ow * oh);
  for(int y = 0; y < oh; y++)
    for(int x = 0; x < ow; x++)
      for(int c = 0; c < stride; c++)
      {
        double s = 0.0;
        for(int j = 0; j < f; j++)
          for(int i = 0; i < f; i++) s += in[stride * ((size_t)(y * f + j) * w + x * f + i) + c];
        out[stride * ((size_t)y * ow + x) + c] = (float)(s / (f * f));
      }
  return out;
}

static void test_stress_scale_consistency(void)
{
  const int w = 256, h = 256, stride = 4, f = 4;
  float *img = make_texture(w, h, stride);
  c2g_stress_params_t p = stress_defaults(40.0f, stride);
  p.iterations = 30; /* reduce sampling noise so the comparison measures the scale handling */
  float *full = malloc(sizeof(float) * w * h);
  c2g_stress(img, full, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
  float *full_small = box_down(full, w, h, 1, f);
  float *img_small = box_down(img, w, h, stride, f);
  float *small = malloc(sizeof(float) * (w / f) * (h / f));
  c2g_stress(img_small, small, (c2g_roi_t){ w / f, h / f, 0.0f, 0.0f, 1.0f / f }, &p);
  const double c = corr(full_small, small, (size_t)(w / f) * (h / f));
  CHECK(c > 0.98);
  /* using the full-res radius in the small image (the zoom bug) must be clearly worse */
  float *wrong = malloc(sizeof(float) * (w / f) * (h / f));
  c2g_stress(img_small, wrong, (c2g_roi_t){ w / f, h / f, 0.0f, 0.0f, 1.0f }, &p);
  CHECK(corr(full_small, wrong, (size_t)(w / f) * (h / f)) < c - 0.01);
  printf("  scale corr %.4f\n", c);
  free(wrong); free(small); free(img_small); free(full_small); free(full); free(img);
}

static void test_stress_uniform(void)
{
  const int w = 50, h = 40, stride = 3;
  float *img = malloc(sizeof(float) * stride * w * h);
  for(int k = 0; k < w * h; k++) { img[3 * k] = 0.6f; img[3 * k + 1] = 0.3f; img[3 * k + 2] = 0.1f; }
  float *g = malloc(sizeof(float) * w * h);
  for(int es = 0; es < 2; es++)
  {
    c2g_stress_params_t p = stress_defaults(30.0f, stride);
    p.enhance_shadows = es;
    p.encoding = 0;
    c2g_stress(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
    float mn = g[0], mx = g[0];
    for(int k = 0; k < w * h; k++) { mn = fminf(mn, g[k]); mx = fmaxf(mx, g[k]); }
    CHECK(mn == mx);
    /* GEGL: range 0 -> max envelope = pixel -> 1 (or 0.5 with enhance shadows) */
    CHECK_NEAR(mx, es ? 0.5 : 1.0, 1e-6);
  }
  free(g);
  free(img);
}

static void test_stress_gray_ramp(void)
{
  const int w = 256, h = 32, stride = 3;
  float *img = make_gray_ramp(w, h, stride);
  c2g_stress_params_t p = stress_defaults(300.0f, stride);
  float *g = malloc(sizeof(float) * w * h);
  c2g_stress(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
  /* STRESS remaps tones (local retinex), so not identity; but the column means
   * follow the ramp */
  float col[256], in[256];
  for(int x = 0; x < w; x++)
  {
    double s = 0.0;
    for(int y = 0; y < h; y++) s += g[y * w + x];
    col[x] = (float)(s / h);
    in[x] = img[stride * x];
  }
  /* monotone up to sampling noise: Kendall tau of the column means vs the input */
  long conc = 0, disc = 0;
  for(int a = 0; a < w; a++)
    for(int b = a + 1; b < w; b++)
    {
      const float s = (col[b] - col[a]) * (in[b] - in[a]);
      conc += s > 0.0f;
      disc += s < 0.0f;
    }
  const double tau = (double)(conc - disc) / (conc + disc);
  CHECK(tau > 0.9);
  for(int k = 0; k < w * h; k++) CHECK(g[k] >= 0.0f && g[k] <= 1.0f);
  free(g);
  free(img);
}

static void test_stress_enhance_and_deterministic(void)
{
  const int w = 96, h = 64, stride = 4;
  float *img = make_texture(w, h, stride);
  c2g_stress_params_t p = stress_defaults(25.0f, stride);
  float *a = malloc(sizeof(float) * w * h), *b = malloc(sizeof(float) * w * h);
  const c2g_roi_t roi = { w, h, 0.0f, 0.0f, 1.0f };
  c2g_stress(img, a, roi, &p);
  c2g_stress(img, b, roi, &p);
  CHECK(memcmp(a, b, sizeof(float) * w * h) == 0);
  p.enhance_shadows = 1;
  c2g_stress(img, b, roi, &p);
  double d = 0.0;
  int inrange = 1;
  for(int k = 0; k < w * h; k++)
  {
    d += fabs(a[k] - b[k]);
    inrange &= b[k] >= 0.0f && b[k] <= 1.0f;
  }
  CHECK(d / (w * h) > 0.01);
  CHECK(inrange);
  free(a); free(b); free(img);
}

int main(void)
{
  RUN(test_srgb_transfer);
  RUN(test_colorspace_white_and_luminance);
  RUN(test_colorspace_known_patch);
  RUN(test_colorspace_white_from_matrix);
  RUN(test_lstar_roundtrip);
  RUN(test_din99);
  RUN(test_global_candidates);
  RUN(test_downsample_constant);
  RUN(test_global_pairs);
  RUN(test_rtcpd_energy_hand);
  RUN(test_gcs_objective_hand);
  RUN(test_gcs_pair_filter);
  RUN(test_global_neutral_identity);
  RUN(test_global_isoluminant_not_flat);
  RUN(test_global_apply_weighted_sum);
  RUN(test_global_deterministic);
  RUN(test_poly_terms);
  RUN(test_poly_isoluminant_and_deterministic);
  RUN(test_stress_defaults);
  RUN(test_stress_sample_stateless);
  RUN(test_stress_tiled_equals_whole);
  RUN(test_stress_scale_consistency);
  RUN(test_stress_uniform);
  RUN(test_stress_gray_ramp);
  RUN(test_stress_enhance_and_deterministic);
  printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
