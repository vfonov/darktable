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

int main(void)
{
  RUN(test_srgb_transfer);
  printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
