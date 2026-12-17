/*
  Synthetic tests of the depthfocus optics (src/iop/depthfocus_core.h).

    cc -O2 -std=c99 -I src/iop tools/depthfocus/test_optics.c -lm -o test_optics
    ./test_optics

  Each test prints its measured numbers and PASS/FAIL; the exit status is
  the number of failed tests.
*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "depthfocus_core.h"

static int failures = 0;

static void report(const char *name, const int ok, const char *detail)
{
  printf("%-4s %-52s %s\n", ok ? "PASS" : "FAIL", name, detail);
  if(!ok) failures++;
}

static double frand(unsigned *state, const double lo, const double hi)
{
  *state = *state * 1103515245u + 12345u;
  return lo + (hi - lo) * ((*state >> 8) & 0xffffff) / (double)0x1000000;
}

/* Sony A7C II with a 50 mm lens at f/2, 7008 x 4672 px */
static dt_depthfocus_lens_t default_lens(const double focus, const double tilt_deg, const double swing_deg)
{
  dt_depthfocus_lens_t L = { 0 };
  L.f = 0.050;
  L.N = 2.0;
  L.sensor_w = 0.0359;
  L.width_px = 7008;
  L.height_px = 4672;
  L.f_px = L.f / L.sensor_w * L.width_px;
  L.focus_inv = 1.0 / focus;
  L.tilt = tilt_deg * M_PI / 180.0;
  L.swing = swing_deg * M_PI / 180.0;
  dt_depthfocus_lens_setup(&L);
  return L;
}

/* ellipse by ray tracing: send rays from points on the aperture rim
   through P' to the sensor plane; each hit must satisfy
   (h - c)^T E^-1 (h - c) = 1 with c = chief-ray point + offset. Returns
   the largest |value - 1|. */
static double raytrace_check(const dt_depthfocus_lens_t *L, const double P[3], double *diam)
{
  double E[3], off[2];
  dt_depthfocus_blur(L, P, E, off);
  *diam = dt_depthfocus_equivalent_diameter(E);
  const double k = L->f / (_df_dot3(L->n, P) - L->f);
  const double Q[3] = { -P[0] * k, -P[1] * k, -P[2] * k };
  const double cx = -L->s * Q[0] / Q[2], cy = -L->s * Q[1] / Q[2];   // chief ray, sensor m
  const double det = E[0] * E[2] - E[1] * E[1];
  const double i00 = E[2] / det, i01 = -E[1] / det, i11 = E[0] / det;
  double worst = 0.0;
  for(int i = 0; i < 360; i++)
  {
    const double a = 2.0 * M_PI * i / 360.0;
    double A[3];
    for(int j = 0; j < 3; j++) A[j] = L->r * (cos(a) * L->e1[j] + sin(a) * L->e2[j]);
    const double t = (-L->s - A[2]) / (Q[2] - A[2]);
    const double hx = A[0] + t * (Q[0] - A[0]), hy = A[1] + t * (Q[1] - A[1]);
    // to pixels; point reflection of the sensor image
    const double dx = -(hx - cx) * L->px_per_m - off[0];
    const double dy = -(hy - cy) * L->px_per_m - off[1];
    const double v = dx * dx * i00 + 2.0 * dx * dy * i01 + dy * dy * i11;
    worst = fmax(worst, fabs(v - 1.0));
  }
  return worst;
}

int main(void)
{
  char buf[256];
  unsigned rng = 12345u;

  // 1. untilted: exact equality with the circle of confusion formula
  {
    const double focuses[] = { 0.8, 2.0, 5.0, 20.0 };
    double worst = 0.0, worst_aniso = 0.0;
    for(int fi = 0; fi < 4; fi++)
    {
      const dt_depthfocus_lens_t L = default_lens(focuses[fi], 0.0, 0.0);
      for(int i = 0; i < 20000; i++)
      {
        const double u = frand(&rng, 0, L.width_px), v = frand(&rng, 0, L.height_px);
        const double z = exp(frand(&rng, log(0.3), log(500.0)));
        double P[3], E[3];
        dt_depthfocus_backproject(&L, u, v, z, P);
        dt_depthfocus_blur(&L, P, E, NULL);
        const double d = dt_depthfocus_equivalent_diameter(E);
        // the formula from the specification, written out independently
        const double sf = focuses[fi], A = L.f / L.N;
        const double ref = A * fabs(z - sf) / z * L.f / (sf - L.f) * L.px_per_m;
        if(ref > 1e-6) worst = fmax(worst, fabs(d / ref - 1.0));
        worst_aniso = fmax(worst_aniso, (fabs(E[0] - E[2]) + 2.0 * fabs(E[1])) / fmax(E[0] + E[2], 1e-300));
      }
    }
    snprintf(buf, sizeof(buf), "max rel. diameter error %.2e, max anisotropy %.2e", worst, worst_aniso);
    report("tilt = swing = 0 equals untilted CoC formula", worst < 1e-9 && worst_aniso < 1e-9, buf);
  }

  // 2. fronto-parallel planes: diameter vs formula at several distances
  {
    const dt_depthfocus_lens_t L = default_lens(3.0, 0.0, 0.0);
    const double zs[] = { 1.0, 2.0, 3.0, 4.0, 8.0, 30.0 };
    double worst = 0.0;
    char *p = buf;
    p += sprintf(p, "diam px:");
    for(int i = 0; i < 6; i++)
    {
      double P[3], E[3];
      dt_depthfocus_backproject(&L, 1000.5, 4000.5, zs[i], P);
      dt_depthfocus_blur(&L, P, E, NULL);
      const double A = L.f / L.N;
      const double d = dt_depthfocus_equivalent_diameter(E);
      const double ref = A * fabs(zs[i] - 3.0) / zs[i] * L.f / (3.0 - L.f) * L.px_per_m;
      if(ref > 0) worst = fmax(worst, fabs(d / ref - 1.0));
      p += sprintf(p, " %.0fm=%.1f", zs[i], d);
    }
    sprintf(p, "; max rel. err %.1e", worst);
    report("fronto-parallel planes match formula (<1 %)", worst < 0.01, buf);
  }

  // 3. exact ellipse vs ray tracing, tilted and swung lens
  {
    double worst = 0.0, dmin = 1e30, dmax = 0.0;
    for(int c = 0; c < 200; c++)
    {
      const dt_depthfocus_lens_t L = default_lens(exp(frand(&rng, log(0.7), log(20.0))),
                                                  frand(&rng, -12, 12), frand(&rng, -12, 12));
      for(int i = 0; i < 20; i++)
      {
        double P[3], diam;
        dt_depthfocus_backproject(&L, frand(&rng, 0, L.width_px), frand(&rng, 0, L.height_px),
                                  exp(frand(&rng, log(0.5), log(200.0))), P);
        if(_df_dot3(L.n, P) <= 2.0 * L.f) continue;
        const double w = raytrace_check(&L, P, &diam);
        if(diam < 0.5) continue;   // relative test meaningless for points in focus
        worst = fmax(worst, w);
        dmin = fmin(dmin, diam);
        dmax = fmax(dmax, diam);
      }
    }
    snprintf(buf, sizeof(buf), "max |rho - 1| %.2e over diameters %.1f..%.0f px", worst, dmin, dmax);
    report("blur ellipse equals ray-traced aperture rim", worst < 1e-6, buf);
  }

  // 4. Scheimpflug geometry: hinge distance, sharp plane, on-axis focus
  {
    const dt_depthfocus_lens_t L = default_lens(4.0, 6.0, 0.0);
    const double J = L.f / sin(L.tilt);
    // the lens plane, sensor plane and focus plane share a line: a point
    // on lens and sensor planes (n.P = 0, z = -s) must satisfy the focus plane
    const double y = (-L.n[2] * -L.s) / L.n[1];   // x = 0: n_y y + n_z (-s) = 0
    const double Pl[3] = { 0.0, y, -L.s };
    const double resid = _df_dot3(L.plane_n, Pl) - L.plane_d;
    // hinge: focus plane at z = 0 meets x = 0 at y = J
    const double yh = L.plane_d / L.plane_n[1];
    // points on the focus plane are sharp
    double worst_blur = 0.0;
    for(int i = 0; i < 2000; i++)
    {
      const double px = frand(&rng, -5, 5), pz = frand(&rng, 0.5, 60);
      const double py = (L.plane_d - L.plane_n[0] * px - L.plane_n[2] * pz) / L.plane_n[1];
      const double P[3] = { px, py, pz };
      double E[3];
      if(_df_dot3(L.n, P) <= 2.0 * L.f) continue;
      dt_depthfocus_blur(&L, P, E, NULL);
      worst_blur = fmax(worst_blur, dt_depthfocus_equivalent_diameter(E));
    }
    double E0[3];
    const double Pa[3] = { 0, 0, 4.0 };
    dt_depthfocus_blur(&L, Pa, E0, NULL);
    snprintf(buf, sizeof(buf), "line resid %.1e, hinge %.4f m (f/sin t %.4f), plane blur max %.1e px, axis %.1e px",
             resid, yh, J, worst_blur, dt_depthfocus_equivalent_diameter(E0));
    report("Scheimpflug, hinge rule, on-axis focus", fabs(resid) < 1e-12 && fabs(yh - J) < 1e-9 * J
           && fabs(L.hinge - J) < 1e-12 && worst_blur < 1e-4 && dt_depthfocus_equivalent_diameter(E0) < 1e-6, buf);
  }

  // 5. ground plane: camera 1.5 m above a flat ground, axis horizontal
  {
    const double h = 1.5;
    dt_depthfocus_lens_t L = default_lens(10.0, 0.0, 0.0);
    // ground points y = h seen in the lower half of the frame
    const double P1[3] = { -1.0, h, 4.0 }, P2[3] = { 1.5, h, 6.0 }, P3[3] = { 0.0, h, 15.0 };
    const dt_depthfocus_status_t st = dt_depthfocus_solve_3points(&L, P1, P2, P3, 15.0 * M_PI / 180.0);
    double worst = 0.0;
    int sharp_untilted = 0, total = 0;
    dt_depthfocus_lens_t U = default_lens(10.0, 0.0, 0.0);
    for(int v = (int)L.cy + 50; v < (int)L.height_px; v += 37)
      for(int u = 0; u < (int)L.width_px; u += 41)
      {
        const double z = h * L.f_px / (v + 0.5 - L.cy);   // ground z-depth along this pixel row
        double P[3], E[3];
        dt_depthfocus_backproject(&L, u + 0.5, v + 0.5, z, P);
        dt_depthfocus_blur(&L, P, E, NULL);
        worst = fmax(worst, dt_depthfocus_equivalent_diameter(E));
        dt_depthfocus_blur(&U, P, E, NULL);
        sharp_untilted += dt_depthfocus_equivalent_diameter(E) < 2.0;
        total++;
      }
    snprintf(buf, sizeof(buf), "tilt %.3f deg (asin(f/h) %.3f), J %.3f m, 1/s_f %.1e, ground blur max %.1e px; "
             "untilted f/2 @10 m: %.0f %% of ground < 2 px",
             L.tilt * 180 / M_PI, asin(L.f / h) * 180 / M_PI, L.hinge, L.focus_inv, worst,
             100.0 * sharp_untilted / total);
    report("tilted ground plane entirely sharp", st == DT_DEPTHFOCUS_OK && worst < 1e-3
           && fabs(L.tilt - asin(L.f / h)) < 1e-9 && fabs(L.hinge - h) < 1e-9 && fabs(L.focus_inv) < 1e-12
           && sharp_untilted < total / 2, buf);
  }

  // 6. 3-point solve on random planes within range
  {
    int ok = 0, tried = 0;
    double worst = 0.0;
    for(int c = 0; c < 2000; c++)
    {
      dt_depthfocus_lens_t L = default_lens(5.0, 0.0, 0.0);
      double P[3][3];
      for(int i = 0; i < 3; i++)
        dt_depthfocus_backproject(&L, frand(&rng, 0, L.width_px), frand(&rng, 0, L.height_px),
                                  exp(frand(&rng, log(0.8), log(40.0))), P[i]);
      if(dt_depthfocus_solve_3points(&L, P[0], P[1], P[2], 15.0 * M_PI / 180.0) != DT_DEPTHFOCUS_OK) continue;
      tried++;
      double m = 0.0;
      for(int i = 0; i < 3; i++)
      {
        double E[3];
        dt_depthfocus_blur(&L, P[i], E, NULL);
        m = fmax(m, dt_depthfocus_equivalent_diameter(E));
      }
      ok += m < 0.5;
      worst = fmax(worst, m);
    }
    snprintf(buf, sizeof(buf), "%d solved of 2000 random triples; all < 0.5 px: %d; max blur %.1e px",
             tried, ok, worst);
    report("3-point solve: blur at the points < 0.5 px", tried > 100 && ok == tried, buf);
  }

  // 7. 3-point solve failure modes
  {
    dt_depthfocus_lens_t L = default_lens(5.0, 0.0, 0.0);
    const double lim = 15.0 * M_PI / 180.0;
    const double A[3] = { 0, 0, 3 }, B[3] = { 1, 0, 4 }, C[3] = { 2, 0, 5 };            // collinear
    const double D[3] = { 0, 1, 3 }, E2[3] = { 1, 1, 3 }, F[3] = { 0, 2, 6 };           // y = z/3: through O
    const double G[3] = { 0, 0.2, 1 }, H[3] = { 1, 0.2, 1 }, I[3] = { 0, 0.21, 20 };    // ground 0.2 m below: tilt 14.5 deg
    const double K[3] = { 0, 0.15, 1 }, M[3] = { 1, 0.15, 1 }, N[3] = { 0, 0.16, 20 };  // 0.15 m: needs 19.5 deg
    const double R[3] = { 0, 0.04, 1 }, S[3] = { 1, 0.04, 1 }, T[3] = { 0, 0.041, 20 }; // h < f: impossible
    const int s1 = dt_depthfocus_solve_3points(&L, A, B, C, lim);
    const int s2 = dt_depthfocus_solve_3points(&L, D, E2, F, lim);
    dt_depthfocus_lens_t L3 = default_lens(5.0, 0.0, 0.0);
    const int s3 = dt_depthfocus_solve_3points(&L3, G, H, I, lim);
    dt_depthfocus_lens_t L4 = default_lens(5.0, 0.0, 0.0);
    const int s4 = dt_depthfocus_solve_3points(&L4, K, M, N, lim);
    dt_depthfocus_lens_t L5 = default_lens(5.0, 0.0, 0.0);
    const int s5 = dt_depthfocus_solve_3points(&L5, R, S, T, 80.0 * M_PI / 180.0);
    snprintf(buf, sizeof(buf), "collinear %d, through lens centre %d, 14.5 deg %d, 19.5 deg %d, below f %d",
             s1, s2, s3, s4, s5);
    report("3-point solve reports impossible configurations",
           s1 == DT_DEPTHFOCUS_DEGENERATE && s2 == DT_DEPTHFOCUS_DEGENERATE && s3 == DT_DEPTHFOCUS_OK
           && s4 == DT_DEPTHFOCUS_TILT_RANGE && s5 == DT_DEPTHFOCUS_NO_SOLUTION, buf);
  }

  // 8. click-to-focus keeps tilt and makes the clicked point sharp
  {
    double worst = 0.0;
    for(int c = 0; c < 1000; c++)
    {
      dt_depthfocus_lens_t L = default_lens(5.0, frand(&rng, -8, 8), frand(&rng, -8, 8));
      double P[3], E[3];
      dt_depthfocus_backproject(&L, frand(&rng, 0, L.width_px), frand(&rng, 0, L.height_px),
                                exp(frand(&rng, log(0.7), log(50.0))), P);
      double inv;
      if(dt_depthfocus_focus_through(&L, P, &inv)) continue;
      L.focus_inv = inv;
      if(dt_depthfocus_lens_setup(&L) != DT_DEPTHFOCUS_OK) continue;
      dt_depthfocus_blur(&L, P, E, NULL);
      worst = fmax(worst, dt_depthfocus_equivalent_diameter(E));
    }
    snprintf(buf, sizeof(buf), "max blur at clicked point %.1e px", worst);
    report("click-to-focus with tilt and swing", worst < 1e-4, buf);
  }

  // 9. depth of field limits: blur equals the chosen CoC there
  {
    const dt_depthfocus_lens_t L = default_lens(3.0, 0.0, 0.0);
    double nearl, farl;
    dt_depthfocus_dof(&L, 6.0, &nearl, &farl);
    const double cn = dt_depthfocus_coc_untilted(&L, nearl), cf = dt_depthfocus_coc_untilted(&L, farl);
    snprintf(buf, sizeof(buf), "f/2 @3 m, CoC 6 px: near %.4f m (%.6f px), far %.4f m (%.6f px)",
             nearl, cn, farl, cf);
    report("depth of field limits", fabs(cn - 6.0) < 1e-9 && fabs(cf - 6.0) < 1e-9, buf);
  }

  // 10. side of the focus plane
  {
    const dt_depthfocus_lens_t L = default_lens(3.0, 5.0, 0.0);
    double Pn[3], Pf[3], E[3];
    dt_depthfocus_backproject(&L, 3504, 2336, 1.5, Pn);
    dt_depthfocus_backproject(&L, 3504, 2336, 9.0, Pf);
    const int sn = dt_depthfocus_blur(&L, Pn, E, NULL), sf = dt_depthfocus_blur(&L, Pf, E, NULL);
    snprintf(buf, sizeof(buf), "near side %d, far side %d", sn, sf);
    report("side of the focus plane", sn == -1 && sf == 1, buf);
  }

  printf("%d failure(s)\n", failures);
  return failures;
}
