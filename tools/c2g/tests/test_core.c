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
static float *make_texture_bs(int w, int h, int stride, int bs)
{
  float *img = malloc(sizeof(float) * stride * w * h);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float *p = img + stride * ((size_t)y * w + x);
      const uint64_t hb = c2g_hash4(7, (uint64_t)(x / bs), (uint64_t)(y / bs), 0);
      const float n = c2g_hash_to_unit(hb);
      p[0] = 0.15f + 0.6f * x / w * n;
      p[1] = 0.2f + 0.5f * (1.0f - n) * y / h;
      p[2] = 0.1f + 0.4f * n;
      for(int c = 3; c < stride; c++) p[c] = 1.0f;
    }
  return img;
}

static float *make_texture(int w, int h, int stride)
{
  return make_texture_bs(w, h, stride, 8);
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

/* -------------------------------------------------------------- gradient */

static c2g_gradient_params_t grad_defaults(int stride)
{
  c2g_gradient_params_t p;
  c2g_gradient_params_init(&p, c2g_srgb_to_xyz_d65);
  p.stride = stride;
  return p;
}

static void test_gradient_defaults(void)
{
  c2g_gradient_params_t p = grad_defaults(3);
  CHECK_NEAR(p.strength, 1.0, 0.0);
  CHECK_NEAR(p.sigma, 2.0, 0.0);
  CHECK_NEAR(p.radius, 100.0, 0.0);
  CHECK(p.steps == 4);
  CHECK(p.metric == C2G_METRIC_DIN99);
  CHECK(p.magnitude == 0 && p.diffusion == 0 && p.dform == 0);
  CHECK(p.solver == C2G_SOLVER_IMPLICIT);
  CHECK_NEAR(p.kappa, 1e4, 0.0);
}

static void test_gauss_blur(void)
{
  const int w = 41, h = 31;
  float *in = calloc(w * h, sizeof(float)), *out = malloc(sizeof(float) * w * h);
  for(int k = 0; k < w * h; k++) in[k] = 0.37f;
  c2g__gauss_blur(in, out, w, h, 2.5f);
  float err = 0.0f;
  for(int k = 0; k < w * h; k++) err = fmaxf(err, fabsf(out[k] - 0.37f));
  CHECK(err < 1e-6f);
  /* impulse: mass 1, variance sigma^2 per axis */
  memset(in, 0, sizeof(float) * w * h);
  in[15 * w + 20] = 1.0f;
  c2g__gauss_blur(in, out, w, h, 2.0f);
  double m = 0.0, vx = 0.0;
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      m += out[y * w + x];
      vx += out[y * w + x] * (x - 20) * (x - 20);
    }
  CHECK_NEAR(m, 1.0, 1e-5);
  CHECK_NEAR(vx, 4.0, 0.05);
  /* sigma ~ 0: copy */
  c2g__gauss_blur(in, out, w, h, 0.0f);
  CHECK(memcmp(in, out, sizeof(float) * w * h) == 0);
  free(in);
  free(out);
}

static void test_grad_adjoint(void)
{
  const int w = 23, h = 17, n = w * h;
  float *g = malloc(sizeof(float) * n), *qx = malloc(sizeof(float) * n), *qy = malloc(sizeof(float) * n);
  float *gx = malloc(sizeof(float) * n), *gy = malloc(sizeof(float) * n), *gt = malloc(sizeof(float) * n);
  for(int k = 0; k < n; k++)
  {
    g[k] = c2g_hash_to_unit(c2g_hash4(1, k, 0, 0));
    qx[k] = c2g_hash_to_unit(c2g_hash4(2, k, 0, 0)) - 0.5f;
    qy[k] = c2g_hash_to_unit(c2g_hash4(3, k, 0, 0)) - 0.5f;
  }
  c2g__grad_fwd(g, w, h, gx, gy);
  c2g__grad_adj(qx, qy, w, h, gt);
  double lhs = 0.0, rhs = 0.0;
  for(int k = 0; k < n; k++)
  {
    lhs += (double)gx[k] * qx[k] + (double)gy[k] * qy[k];
    rhs += (double)g[k] * gt[k];
  }
  CHECK_NEAR(lhs, rhs, 1e-5);
  /* forward differences, zero on the last column / row */
  CHECK_NEAR(gx[3 * w + 5], g[3 * w + 6] - g[3 * w + 5], 1e-7);
  CHECK_NEAR(gy[3 * w + 5], g[4 * w + 5] - g[3 * w + 5], 1e-7);
  CHECK(gx[3 * w + w - 1] == 0.0f && gy[(h - 1) * w + 4] == 0.0f);
  free(g); free(qx); free(qy); free(gx); free(gy); free(gt);
}

static void test_dfun(void)
{
  CHECK_NEAR(c2g_dfun(0.0f, 1e4f, 0), 1.0, 0.0);
  CHECK_NEAR(c2g_dfun(0.01f, 1e4f, 0), 1.0 / 101.0, 1e-7); /* colourlab: 1/(1+lambda/1e-2^2) */
  CHECK_NEAR(c2g_dfun(0.01f, 1e4f, 1), 0.5, 1e-7);         /* paper Eq. 7: 1/(1+kappa lambda^2) */
}

static void test_tensor_neutral_ramp(void)
{
  const int w = 64, h = 16, stride = 3;
  float *img = make_gray_ramp(w, h, stride);
  for(int metric = 0; metric < 2; metric++)
  {
    c2g_gradient_params_t p = grad_defaults(stride);
    p.metric = metric;
    p.sigma = 0.0f;
    c2g_gradient_fields_t f;
    CHECK(c2g_gradient_fields(img, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, &f, 1) == 0);
    int bad = 0;
    for(int j = 0; j < h; j++)
      for(int i = 1; i < w - 2; i++)
      {
        const int k = j * w + i;
        /* lambda1 = |dL_m/dx|^2 (raw units), lambda2 = 0, e1 = +x */
        float m0[3], m1[3], lab0[3], lab1[3];
        c2g_rgb_to_lab(&p.cs, img + 3 * k, lab0);
        c2g_rgb_to_lab(&p.cs, img + 3 * (k + 1), lab1);
        if(metric) { c2g_lab_to_din99(lab0, m0); c2g_lab_to_din99(lab1, m1); }
        else { memcpy(m0, lab0, sizeof(m0)); memcpy(m1, lab1, sizeof(m1)); }
        const float dl = (m1[0] - m0[0]) / 100.0f; /* units where white = 1 */
        bad += fabsf(f.lam1[k] - dl * dl) > 1e-3f * dl * dl + 1e-10f;
        bad += fabsf(f.lam2[k]) > 1e-4f * dl * dl + 1e-10f;
        bad += f.e1x[k] < 0.999f;
        /* neutral: target gradient is the plain L* gradient */
        bad += fabsf(f.vx[k] - (f.c0[k + 1] - f.c0[k])) > 1e-5f;
        bad += fabsf(f.vy[k]) > 1e-6f;
      }
    CHECK(bad == 0);
    c2g_gradient_fields_free(&f);
  }
  free(img);
}

static void test_tensor_sign_alignment(void)
{
  /* isoluminant red -> green step, plus a small L* ramp going down: e1 must
   * follow -x where L* decreases */
  const int w = 32, h = 8, stride = 3;
  float *img = malloc(sizeof(float) * 3 * w * h);
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const float v = 0.5f - 0.01f * x;
      float *px = img + 3 * (y * w + x);
      px[0] = px[1] = px[2] = v;
    }
  c2g_gradient_params_t p = grad_defaults(stride);
  p.sigma = 0.0f;
  c2g_gradient_fields_t f;
  c2g_gradient_fields(img, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, &f, 1);
  int bad = 0;
  for(int k = 0; k < w * h; k++)
    if(k % w < w - 2) bad += f.e1x[k] > -0.999f || f.vx[k] >= 0.0f;
  CHECK(bad == 0);
  c2g_gradient_fields_free(&f);
  free(img);
}

static void test_solver_manufactured(void)
{
  /* random SPD diffusion tensors with strong contrast, b = A x*: PCG recovers x* */
  const int w = 97, h = 75, n = w * h;
  float *d11 = malloc(sizeof(float) * n), *d12 = malloc(sizeof(float) * n), *d22 = malloc(sizeof(float) * n);
  float *xs = malloc(sizeof(float) * n), *b = malloc(sizeof(float) * n), *x = calloc(n, sizeof(float));
  for(int k = 0; k < n; k++)
  {
    const int i = k % w, j = k / w;
    /* edge-stopping like the real D: small values along a few curves */
    const float edge = (abs(i - 40) < 2 || abs(j - 30 - i / 3) < 2) ? 1e-4f : 1.0f;
    const float th = 6.2832f * c2g_hash_to_unit(c2g_hash4(5, k, 0, 0));
    const float l1 = edge * (0.2f + 0.8f * c2g_hash_to_unit(c2g_hash4(6, k, 0, 0))), l2 = edge;
    const float c = cosf(th), s = sinf(th);
    d11[k] = l1 * c * c + l2 * s * s;
    d12[k] = (l1 - l2) * c * s;
    d22[k] = l1 * s * s + l2 * c * c;
    xs[k] = 0.5f + 0.3f * sinf(0.11f * i) * cosf(0.07f * j) + 0.1f * (i > 40);
  }
  c2g__op0_apply(d11, d12, d22, w, h, xs, b);
  int iters = 0;
  double res = 0.0;
  c2g__pcg_solve(d11, d12, d22, w, h, b, x, 500, 1e-6, &iters, &res);
  CHECK(res < 1e-6);
  CHECK(iters < 200);
  double mx = 0.0, ms = 0.0, err = 0.0;
  for(int k = 0; k < n; k++) { mx += x[k]; ms += xs[k]; }
  for(int k = 0; k < n; k++) err = fmax(err, fabs((x[k] - mx / n) - (xs[k] - ms / n)));
  CHECK(err < 1e-3);
  printf("  pcg iterations %d, residual %.2e, max err %.2e\n", iters, res, err);
  free(d11); free(d12); free(d22); free(xs); free(b); free(x);
}

static void test_solver_shifted(void)
{
  /* (I + tau A) x* = b, large tau, strong coefficient contrast */
  const int w = 120, h = 90, n = w * h;
  float *d11 = malloc(sizeof(float) * n), *d12 = malloc(sizeof(float) * n), *d22 = malloc(sizeof(float) * n);
  float *xs = malloc(sizeof(float) * n), *b = malloc(sizeof(float) * n), *x = calloc(n, sizeof(float));
  for(int k = 0; k < n; k++)
  {
    const int i = k % w, j = k / w;
    const float edge = (abs(i - 50) < 2 || abs(j - 20 - i / 2) < 2) ? 1e-4f : 1.0f;
    d11[k] = edge;
    d12[k] = 0.3f * edge;
    d22[k] = edge;
    xs[k] = 0.4f + 0.3f * sinf(0.05f * i) + 0.2f * (j > 40);
  }
  const c2g__op_t op = { d11, d12, d22, w, h, 1.0f, 5000.0f };
  c2g__op_apply(&op, xs, b);
  c2g__mg_t mg;
  c2g__mg_build(&mg, &op);
  int iters = 0;
  double res = 0.0;
  c2g__pcg_run(&mg, b, x, 500, 1e-6, &iters, &res);
  c2g__mg_free(&mg);
  double err = 0.0;
  for(int k = 0; k < n; k++) err = fmax(err, fabs(x[k] - xs[k]));
  CHECK(res < 1e-6);
  CHECK(err < 1e-3);
  printf("  shifted pcg iterations %d, residual %.2e, max err %.2e\n", iters, res, err);
  free(d11); free(d12); free(d22); free(xs); free(b); free(x);
}

static void test_gradient_radius_zero_is_lstar(void)
{
  const int w = 64, h = 48, stride = 3;
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  float *img = make_texture(w, h, stride), *g = malloc(sizeof(float) * w * h);
  c2g_gradient_params_t p = grad_defaults(stride);
  p.radius = 0.0f;
  c2g_gradient(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
  float err = 0.0f;
  for(int k = 0; k < w * h; k++)
  {
    float lab[3];
    c2g_rgb_to_lab(&cs, img + 3 * k, lab);
    err = fmaxf(err, fabsf(c2g_lstar_from_y(g[k]) - lab[0]));
  }
  CHECK(err < 1e-3f);
  free(g);
  free(img);
}

static void test_gradient_neutral_identity(void)
{
  const int w = 200, h = 24, stride = 4;
  float *img = make_gray_ramp(w, h, stride);
  float *g = malloc(sizeof(float) * w * h);
  for(int metric = 0; metric < 2; metric++)
    for(int mag = 0; mag < 2; mag++)
    {
      c2g_gradient_params_t p = grad_defaults(stride);
      p.metric = metric;
      p.magnitude = mag;
      c2g_gradient(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
      float err = 0.0f;
      for(int k = 0; k < w * h; k++) err = fmaxf(err, fabsf(g[k] - img[stride * k]));
      CHECK(err < 1e-3f);
    }
  free(g);
  free(img);
}

static void test_gradient_uniform(void)
{
  const int w = 40, h = 30, stride = 3;
  float *img = malloc(sizeof(float) * 3 * w * h), *g = malloc(sizeof(float) * w * h);
  for(int k = 0; k < w * h; k++) { img[3 * k] = 0.6f; img[3 * k + 1] = 0.3f; img[3 * k + 2] = 0.1f; }
  c2g_gradient_params_t p = grad_defaults(stride);
  c2g_gradient(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  const float Y = c2g_luminance(&cs, img);
  float err = 0.0f;
  for(int k = 0; k < w * h; k++) err = fmaxf(err, fabsf(g[k] - Y));
  CHECK(err < 1e-5f);
  free(g);
  free(img);
}

static void test_gradient_isoluminant_and_mean(void)
{
  const int w = 128, h = 64, stride = 3;
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, c2g_srgb_to_xyz_d65);
  float *img = make_isoluminant(w, h, stride, &cs), *g = malloc(sizeof(float) * w * h);
  for(int metric = 0; metric < 2; metric++)
  {
    c2g_gradient_params_t p = grad_defaults(stride);
    p.metric = metric;
    c2g_gradient(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
    const float l_left = c2g_lstar_from_y(g[h / 2 * w + 10]), l_right = c2g_lstar_from_y(g[h / 2 * w + w - 10]);
    CHECK(fabsf(l_left - l_right) > 5.0f);
    /* mean lightness is anchored to the mean L* (no clipping here) */
    double ml = 0.0, ml0 = 0.0;
    for(int k = 0; k < w * h; k++)
    {
      float lab[3];
      c2g_rgb_to_lab(&cs, img + 3 * k, lab);
      ml0 += lab[0];
      ml += c2g_lstar_from_y(g[k]);
    }
    CHECK_NEAR(ml / (w * h), ml0 / (w * h), 0.05);
    CHECK(p.iterations > 0 && p.residual <= p.tol);
    printf("  isoluminant metric %d: dL* %.1f, %d PCG iterations\n", metric, fabsf(l_left - l_right), p.iterations);
  }
  free(g);
  free(img);
}

static void test_gradient_scale_and_determinism(void)
{
  /* random colour blocks of 16 px (4 px at 1/4 scale): every block edge is a
   * hard colour edge, a worst case for resampling. Measured MAD: 0.0105 here,
   * 0.017 with 8 px blocks, 0.006 with 32 px; STRESS gives 0.009-0.010. */
  const int w = 256, h = 256, stride = 4, f = 4;
  float *img = make_texture_bs(w, h, stride, 16);
  c2g_gradient_params_t p = grad_defaults(stride);
  float *full = malloc(sizeof(float) * w * h), *again = malloc(sizeof(float) * w * h);
  c2g_gradient(img, full, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
  c2g_gradient(img, again, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p);
  CHECK(memcmp(full, again, sizeof(float) * w * h) == 0);
  float *full_small = box_down(full, w, h, 1, f), *img_small = box_down(img, w, h, stride, f);
  float *small = malloc(sizeof(float) * (w / f) * (h / f));
  c2g_gradient(img_small, small, (c2g_roi_t){ w / f, h / f, 0.0f, 0.0f, 1.0f / f }, &p);
  double mad = 0.0;
  for(int k = 0; k < (w / f) * (h / f); k++)
    mad += fabs(c2g_lstar_from_y(full_small[k]) - c2g_lstar_from_y(small[k])) / 100.0;
  mad /= (w / f) * (h / f);
  printf("  gradient full vs 1/4 MAD (L*/100) %.4f\n", mad);
  CHECK(mad < 0.015);
  free(small); free(img_small); free(full_small); free(again); free(full); free(img);
}

/* ---------------------------------------------------------------- STRESS-AD */

static c2g_stread_params_t stread_defaults(int stride)
{
  c2g_stread_params_t p;
  c2g_stread_params_init(&p);
  p.stride = stride;
  return p;
}

static void test_stread_defaults(void)
{
  c2g_stread_params_t p = stread_defaults(3);
  CHECK_NEAR(p.radius, 300.0, 0.0);
  CHECK_NEAR(p.attachment, 2.0, 1e-9);
  CHECK(p.steps == 4);
  CHECK_NEAR(p.kappa, 1e4, 0.0);
  CHECK_NEAR(p.sigma, 0.0, 0.0);
  CHECK(p.init == C2G_STREAD_INIT_BOUNDS);
  CHECK(p.solver == C2G_STREAD_IMPLICIT);
  CHECK(p.encoding == 1);
}

/* envelopes enclose the (encoded) signal and respect the conditional [0,1] cut */
static void test_stread_constraints(void)
{
  const int w = 96, h = 64, stride = 3, n = w * h;
  float *img = make_texture_bs(w, h, stride, 16);
  /* some scene-referred values above 1 */
  for(int k = 0; k < n; k += 7) img[3 * k] = 1.6f;
  for(int es = 0; es < 2; es++)
    for(int init = 0; init < 2; init++)
    {
      c2g_stread_params_t p = stread_defaults(stride);
      p.radius = 40.0f;
      p.enhance_shadows = es;
      p.init = init;
      float *g = malloc(sizeof(float) * n), *env = malloc(sizeof(float) * 6 * n);
      CHECK(c2g_stread(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, env) == 0);
      int bad = 0;
      for(int c = 0; c < 3; c++)
        for(int k = 0; k < n; k++)
        {
          const float u = c2g_encode(p.encoding, img[3 * k + c]);
          const float emax = env[c * n + k], emin = env[(3 + c) * n + k];
          bad += !(emax >= u && emax <= fmaxf(1.0f, u));
          bad += !(emin <= u && emin >= fminf(0.0f, u));
        }
      CHECK(bad == 0);
      for(int k = 0; k < n; k++) CHECK(isfinite(g[k]));
      CHECK(p.residual <= p.tol);
      free(env);
      free(g);
    }
  free(img);
}

static void test_stread_uniform(void)
{
  const int w = 50, h = 40, stride = 3, n = w * h;
  float *img = malloc(sizeof(float) * stride * n);
  for(int k = 0; k < n; k++) { img[3 * k] = 0.6f; img[3 * k + 1] = 0.3f; img[3 * k + 2] = 0.1f; }
  float *g = malloc(sizeof(float) * n);
  for(int es = 0; es < 2; es++)
  {
    c2g_stread_params_t p = stread_defaults(stride);
    p.radius = 30.0f;
    p.enhance_shadows = es;
    c2g_stread(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, NULL);
    float mn = g[0], mx = g[0];
    for(int k = 0; k < n; k++) { mn = fminf(mn, g[k]); mx = fmaxf(mx, g[k]); }
    CHECK(mx - mn < 1e-5f);
  }
  free(g);
  free(img);
}

static void test_stread_gray_ramp(void)
{
  const int w = 256, h = 32, stride = 3;
  float *img = make_gray_ramp(w, h, stride);
  c2g_stread_params_t p = stread_defaults(stride);
  p.radius = 100.0f;
  float *g = malloc(sizeof(float) * w * h);
  c2g_stread(img, g, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, NULL);
  float col[256], in[256];
  for(int x = 0; x < w; x++)
  {
    double s = 0.0;
    for(int y = 0; y < h; y++) s += g[y * w + x];
    col[x] = (float)(s / h);
    in[x] = img[stride * x];
  }
  long conc = 0, disc = 0;
  for(int a = 0; a < w; a++)
    for(int b = a + 1; b < w; b++)
    {
      const float s2 = (col[b] - col[a]) * (in[b] - in[a]);
      conc += s2 > 0.0f;
      disc += s2 < 0.0f;
    }
  const double tau = (double)(conc - disc) / (conc + disc);
  printf("  stread gray ramp Kendall tau %.4f\n", tau);
  CHECK(tau > 0.99);
  for(int k = 0; k < w * h; k++) CHECK(g[k] >= 0.0f && g[k] <= 1.0f);
  free(g);
  free(img);
}

/* the method is noise-free: a smooth input gives a smooth output, unlike
 * STRESS; and it is deterministic */
static void test_stread_smooth_and_deterministic(void)
{
  const int w = 128, h = 96, stride = 3, n = w * h;
  float *img = malloc(sizeof(float) * stride * n);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const int k = y * w + x;
      img[3 * k] = 0.2f + 0.6f * x / (w - 1);
      img[3 * k + 1] = 0.5f;
      img[3 * k + 2] = 0.2f + 0.6f * y / (h - 1);
    }
  c2g_stread_params_t p = stread_defaults(stride);
  p.radius = 50.0f;
  float *a = malloc(sizeof(float) * n), *b = malloc(sizeof(float) * n);
  c2g_stread(img, a, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, NULL);
  c2g_stread(img, b, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, NULL);
  CHECK(memcmp(a, b, sizeof(float) * n) == 0);
  /* second differences stay small (no speckle) */
  double lap = 0.0;
  int cnt = 0;
  for(int y = 1; y < h - 1; y++)
    for(int x = 1; x < w - 1; x++, cnt++)
    {
      const int k = y * w + x;
      lap += fabs(4 * a[k] - a[k - 1] - a[k + 1] - a[k - w] - a[k + w]);
    }
  lap /= cnt;
  printf("  stread smooth-input mean |laplacian| %.2e\n", lap);
  CHECK(lap < 1e-3);
  free(b); free(a); free(img);
}

static void test_stread_scale(void)
{
  const int w = 256, h = 256, stride = 4, f = 4;
  float *img = make_texture_bs(w, h, stride, 16);
  c2g_stread_params_t p = stread_defaults(stride);
  p.radius = 60.0f;
  float *full = malloc(sizeof(float) * w * h);
  c2g_stread(img, full, (c2g_roi_t){ w, h, 0.0f, 0.0f, 1.0f }, &p, NULL);
  float *full_small = box_down(full, w, h, 1, f), *img_small = box_down(img, w, h, stride, f);
  float *small = malloc(sizeof(float) * (w / f) * (h / f));
  c2g_stread(img_small, small, (c2g_roi_t){ w / f, h / f, 0.0f, 0.0f, 1.0f / f }, &p, NULL);
  double mad = 0.0;
  for(int k = 0; k < (w / f) * (h / f); k++)
    mad += fabs(c2g_lstar_from_y(full_small[k]) - c2g_lstar_from_y(small[k])) / 100.0;
  mad /= (w / f) * (h / f);
  printf("  stread full vs 1/4 MAD (L*/100) %.4f\n", mad);
  CHECK(mad < 0.015);
  free(small); free(img_small); free(full_small); free(full); free(img);
}

/* ---- black-box multigrid ------------------------------------------------ */

static void random_tensor(float *d11, float *d12, float *d22, int w, int h, int edges, uint64_t seed)
{
  for(int k = 0; k < w * h; k++)
  {
    const int i = k % w, j = k / w;
    const float edge = edges && (abs(i - w / 3) < 2 || abs(j - h / 4 - i / 2) < 2) ? 1e-4f : 1.0f;
    const float th = 6.2832f * c2g_hash_to_unit(c2g_hash4(seed, k, 0, 0));
    const float l1 = edge * (0.05f + 0.95f * c2g_hash_to_unit(c2g_hash4(seed, k, 1, 0))), l2 = 1.0f;
    const float c = cosf(th), sn = sinf(th);
    d11[k] = l1 * c * c + l2 * sn * sn;
    d12[k] = (l1 - l2) * c * sn;
    d22[k] = l1 * sn * sn + l2 * c * c;
  }
}

/* stencil of alpha I + tau G^T D G equals the operator applied to unit vectors;
 * the lumped stencil has no positive off-diagonal and the same row sums */
static void test_mg_op_stencil(void)
{
  const int w = 9, h = 7, n = w * h;
  float d11[63], d12[63], d22[63], e[63], y[63];
  random_tensor(d11, d12, d22, w, h, 0, 11);
  const c2g__op_t op = { d11, d12, d22, w, h, 1.5f, 3.0f };
  int bad = 0, badl = 0;
  for(int q = 0; q < n; q++)
  {
    memset(e, 0, sizeof(e));
    e[q] = 1.0f;
    c2g__op_apply(&op, e, y); /* column q = row q (symmetric) */
    const int qi = q % w, qj = q / w;
    float s[9], sl[9];
    c2g__op_stencil(&op, qi, qj, 0, s);
    c2g__op_stencil(&op, qi, qj, 1, sl);
    float rs = 0.0f, rsl = 0.0f;
    for(int dy = -1; dy <= 1; dy++)
      for(int dx = -1; dx <= 1; dx++)
      {
        const int i = qi + dx, j = qj + dy, t = (dy + 1) * 3 + dx + 1;
        const float expect = (i >= 0 && j >= 0 && i < w && j < h) ? y[j * w + i] : 0.0f;
        bad += fabsf(s[t] - expect) > 1e-5f;
        if(t != 4) badl += sl[t] > 0.0f;
        rs += s[t];
        rsl += sl[t];
      }
    bad += fabsf(rs - rsl) > 1e-5f;
    /* nothing outside the 3x3 stencil */
    for(int k = 0; k < n; k++)
      if(abs(k % w - qi) > 1 || abs(k / w - qj) > 1) bad += y[k] != 0.0f;
  }
  CHECK(bad == 0);
  CHECK(badl == 0);
}

/* coarse stencils = dense P^T A_lumped P, P from the stored weights */
static void test_mg_galerkin(void)
{
  const int sizes[2][2] = { { 13, 11 }, { 12, 10 } };
  for(int si = 0; si < 2; si++)
  {
    const int w = sizes[si][0], h = sizes[si][1], n = w * h;
    float *d11 = malloc(4 * n), *d12 = malloc(4 * n), *d22 = malloc(4 * n);
    random_tensor(d11, d12, d22, w, h, 1, 21 + si);
    const c2g__op_t op = { d11, d12, d22, w, h, 1.2f, 40.0f };
    c2g__mg_t mg;
    c2g__mg_build(&mg, &op);
    CHECK(mg.nlev >= 2);
    const int cw = mg.lev[1].w, ch = mg.lev[1].h, nc = cw * ch;
    CHECK(cw == (w + 1) / 2 && ch == (h + 1) / 2);
    /* dense P (n x nc) and lumped A */
    double *P = calloc((size_t)n * nc, sizeof(double)), *A = calloc((size_t)n * n, sizeof(double));
    for(int k = 0; k < n; k++)
      for(int q = 0; q < 4; q++)
      {
        const float wt = mg.lev[0].pw[4 * k + q];
        if(wt == 0.0f) continue;
        const int X = (k % w) / 2 + (q & 1), Y = (k / w) / 2 + (q >> 1);
        CHECK(X < cw && Y < ch);
        if(X < cw && Y < ch) P[(size_t)k * nc + Y * cw + X] = wt;
      }
    for(int k = 0; k < n; k++)
    {
      float sl[9];
      c2g__op_stencil(&op, k % w, k / w, 1, sl);
      for(int t = 0; t < 9; t++)
      {
        const int i = k % w + t % 3 - 1, j = k / w + t / 3 - 1;
        if(i >= 0 && j >= 0 && i < w && j < h) A[(size_t)k * n + j * w + i] = sl[t];
      }
    }
    double maxerr = 0.0, maxv = 0.0;
    for(int I = 0; I < nc; I++)
      for(int J = 0; J < nc; J++)
      {
        double v = 0.0;
        for(int k = 0; k < n; k++)
        {
          if(P[(size_t)k * nc + I] == 0.0) continue;
          for(int l = 0; l < n; l++) v += P[(size_t)k * nc + I] * A[(size_t)k * n + l] * P[(size_t)l * nc + J];
        }
        const int dx = J % cw - I % cw, dy = J / cw - I / cw;
        double got = 0.0;
        if(abs(dx) <= 1 && abs(dy) <= 1) got = mg.lev[1].st[9 * (size_t)I + (dy + 1) * 3 + dx + 1];
        maxerr = fmax(maxerr, fabs(got - v));
        maxv = fmax(maxv, fabs(v));
      }
    printf("  galerkin %dx%d: max |st - P^T A P| %.2e (max entry %.2e)\n", w, h, maxerr, maxv);
    CHECK(maxerr < 1e-5 * maxv);
    free(P); free(A);
    c2g__mg_free(&mg);
    free(d11); free(d12); free(d22);
  }
}

/* with D = I and alpha -> 0 the interpolation reproduces constants */
static void test_mg_constants(void)
{
  const int w = 33, h = 26, n = w * h;
  float *d11 = malloc(4 * n), *d12 = calloc(n, 4), *d22 = malloc(4 * n);
  for(int k = 0; k < n; k++) d11[k] = d22[k] = 1.0f;
  const c2g__op_t op = { d11, d12, d22, w, h, 1e-6f, 1.0f };
  c2g__mg_t mg;
  c2g__mg_build(&mg, &op);
  double maxdev = 0.0;
  for(int k = 0; k < n; k++)
  {
    double s = 0.0;
    for(int q = 0; q < 4; q++) s += mg.lev[0].pw[4 * k + q];
    maxdev = fmax(maxdev, fabs(s - 1.0));
  }
  CHECK(maxdev < 1e-4);
  c2g__mg_free(&mg);
  free(d11); free(d12); free(d22);
}

/* iteration counts: isotropic and edge-stopping, large tau */
static void test_mg_iterations(void)
{
  const int w = 257, h = 193, n = w * h;
  float *d11 = malloc(4 * n), *d12 = malloc(4 * n), *d22 = malloc(4 * n);
  float *xs = malloc(4 * n), *b = malloc(4 * n), *x = malloc(4 * n);
  for(int k = 0; k < n; k++) xs[k] = 0.5f + 0.3f * sinf(0.05f * (k % w)) * cosf(0.03f * (k / w));
  for(int edges = 0; edges < 2; edges++)
  {
    if(edges)
      random_tensor(d11, d12, d22, w, h, 1, 31);
    else
      for(int k = 0; k < n; k++) { d11[k] = d22[k] = 1.0f; d12[k] = 0.0f; }
    const c2g__op_t op = { d11, d12, d22, w, h, 1.5f, 10000.0f };
    c2g__op_apply(&op, xs, b);
    for(int k = 0; k < n; k++) x[k] = 0.0f;
    c2g__mg_t mg;
    c2g__mg_build(&mg, &op);
    int it = 0;
    double res = 0.0;
    c2g__pcg_run(&mg, b, x, 500, 1e-5, &it, &res);
    c2g__mg_free(&mg);
    printf("  %s: %d PCG iterations, residual %.2e\n", edges ? "edges" : "isotropic", it, res);
    CHECK(res <= 1e-5);
    CHECK(it <= (edges ? 25 : 8));
  }
  free(d11); free(d12); free(d22); free(xs); free(b); free(x);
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
  RUN(test_gradient_defaults);
  RUN(test_gauss_blur);
  RUN(test_grad_adjoint);
  RUN(test_dfun);
  RUN(test_tensor_neutral_ramp);
  RUN(test_tensor_sign_alignment);
  RUN(test_solver_manufactured);
  RUN(test_solver_shifted);
  RUN(test_mg_op_stencil);
  RUN(test_mg_galerkin);
  RUN(test_mg_constants);
  RUN(test_mg_iterations);
  RUN(test_gradient_radius_zero_is_lstar);
  RUN(test_gradient_neutral_identity);
  RUN(test_stread_defaults);
  RUN(test_stread_constraints);
  RUN(test_stread_uniform);
  RUN(test_stread_gray_ramp);
  RUN(test_stread_smooth_and_deterministic);
  RUN(test_stread_scale);
  RUN(test_gradient_uniform);
  RUN(test_gradient_isoluminant_and_mean);
  RUN(test_gradient_scale_and_determinism);
  printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
