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
  depthfocus optics core: thin lens with tilt and swing (Scheimpflug).

  Plain C99 with no darktable dependency. It is shared by the depthfocus
  module (src/iop/depthfocus.c) and the command line tool
  (tools/depthfocus/depthfocus_cli.c), so both compute identical blur.

  Coordinates: camera frame in metres, origin at the lens centre O, x right,
  y down, z forward along the camera axis. Image pixel (u, v), with pixel
  centres at integer + 0.5, back-projects through a pinhole with focal
  length f_px and principal point at the image centre; the depth input is
  z-depth. The image geometry comes from the photo; the lens focal length f
  and f-number N only set the amount of blur.

  Lens. Thin lens, focal length f, aperture diameter A = f / N, centred at
  O. The lens plane is rotated by tilt t (about the horizontal axis) and
  swing w (about the vertical axis); its unit normal is
      n = (sin w cos t, sin t, cos w cos t).
  Positive tilt turns the lens down (hinge line below the camera, focus
  plane leaning towards the ground); positive swing turns it right.
  A point P at distance p = n.P from the lens plane images at
      P' = -P f / (p - f)
  on its chief ray (thin-lens equation measured along the lens normal).

  Sensor. Fixed, perpendicular to the camera axis, in the plane z = -s. The
  sensor distance is set so the on-axis point (0, 0, s_f) is sharp:
      s = s_f f / (s_f n_z - f),   i.e.   1 / s = n_z / f - 1 / s_f.
  The focus is held as the inverse distance 1 / s_f. A tilted focus plane
  parallel to the camera axis (the usual "everything sharp along the
  ground") meets the axis at infinity, 1 / s_f = 0, and one sloping the
  other way meets it behind the camera, 1 / s_f < 0. Both are physical
  (s > 0) and the inverse form covers them continuously.

  Plane of sharp focus. P' lies on the sensor iff
      (s n - f z^) . P = s f.
  It contains the line where the lens plane (n.P = 0) meets the sensor plane
  (z = -s): Scheimpflug. Its intersection with the plane z = 0 through O is
  the line n.P = f, z = 0, at distance J = f / |n_xy| from O: the hinge
  line, J = f / sin(t) for tilt only.

  Blur. The light from P converges in a cone with base the aperture disc
  and apex P'. Its section by the sensor plane is computed exactly: the
  central projection from P' maps the lens plane to the sensor plane by a
  homography H, and the section is the image of the aperture circle under
  H. Using the dual conic C* = diag(r^2, r^2, -1), r = A / 2, the image
  dual conic is H C* H^T, from which centre and shape follow without
  inverting H. The section of a circular cone by a plane is an exact
  ellipse, so no linearisation is involved. The result is expressed
  relative to the chief-ray point (where the ray through O meets the
  sensor), which avoids cancellation when the blur is small.

  The ellipse is returned as the symmetric matrix E (pixels^2) of
      { d : d^T E^-1 d <= 1 },
  i.e. E = M M^T with M mapping the unit disc onto the blur. Its centre
  offset from the chief-ray point is returned too but not used by the
  renderer: applying it would warp the image geometry, which is fixed by the
  photo. The sensor image is inverted (point reflection), which leaves E
  unchanged and negates the offset.

  With t = w = 0 the blur is a circle of diameter
      c = A |z - s_f| / z * f / (s_f - f) = A f |1/s_f - 1/z| / (1 - f/s_f)
  (on the sensor), the usual circle of confusion, with z the z-depth.

  Three points. The plane through them, m . P = 1, is the focus plane iff
      n = f m + (f / s) z^,  |n| = 1,  n_z > 0,
  so n_xy = f m_xy, n_z = sqrt(1 - f^2 |m_xy|^2), 1 / s = (n_z - f m_z) / f,
  and 1 / s_f = m_z. This closed form replaces a numerical search; it
  fails only if f |m_xy| >= 1 or s <= 0, or when the limits on tilt and
  swing are exceeded.
*/

#pragma once

#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct dt_depthfocus_lens_t
{
  // inputs
  double f;            // lens focal length, m
  double N;            // f-number
  double sensor_w;     // sensor width along the image's long side, m
  double width_px;     // full image width, px
  double height_px;    // full image height, px
  double f_px;         // pinhole focal length of the image, px
  double focus_inv;    // 1 / s_f, s_f = focus distance along the camera axis, 1/m
  double tilt, swing;  // radians

  // derived
  double focus;        // s_f in m, INFINITY when focus_inv <= 0
  double r;            // aperture radius A / 2, m
  double n[3];         // lens plane normal
  double e1[3], e2[3]; // orthonormal basis of the lens plane
  double s;            // lens centre to sensor distance, m
  double px_per_m;     // sensor metres -> image pixels
  double cx, cy;       // principal point, px
  double hinge;        // hinge distance J, m (INFINITY without tilt or swing)
  double plane_angle;  // angle between the focus plane and the sensor plane, rad
  double plane_n[3];   // focus plane: plane_n . P = plane_d
  double plane_d;
} dt_depthfocus_lens_t;

typedef enum dt_depthfocus_status_t
{
  DT_DEPTHFOCUS_OK = 0,
  DT_DEPTHFOCUS_DEGENERATE,      // points (nearly) collinear, or plane through the lens centre
  DT_DEPTHFOCUS_NO_SOLUTION,     // no lens orientation images this plane on the sensor
  DT_DEPTHFOCUS_TILT_RANGE,      // solution exceeds the allowed tilt/swing
  DT_DEPTHFOCUS_FOCUS_RANGE,     // focus closer than the lens can image
} dt_depthfocus_status_t;

static inline double _df_dot3(const double a[3], const double b[3])
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void _df_normal(const double tilt, const double swing, double n[3])
{
  n[0] = sin(swing) * cos(tilt);
  n[1] = sin(tilt);
  n[2] = cos(swing) * cos(tilt);
}

/* the sensor distance that makes the on-axis point at 1 / focus_inv sharp;
   <= 0 when no real image exists */
static inline double _df_sensor_distance(const double f, const double nz, const double focus_inv)
{
  const double inv_s = nz / f - focus_inv;
  return inv_s > 0.0 ? 1.0 / inv_s : -1.0;
}

/* fill the derived fields; returns DT_DEPTHFOCUS_FOCUS_RANGE if the focus
   distance has no real image */
static inline dt_depthfocus_status_t dt_depthfocus_lens_setup(dt_depthfocus_lens_t *L)
{
  L->r = 0.5 * L->f / L->N;
  _df_normal(L->tilt, L->swing, L->n);
  // e1 = normalize(y^ x n) lies in the lens plane and in the xz plane;
  // e2 = n x e1. Any orthonormal basis works: the aperture is a disc.
  const double ax = L->n[2], az = -L->n[0];
  const double al = sqrt(ax * ax + az * az);
  L->e1[0] = ax / al; L->e1[1] = 0.0; L->e1[2] = az / al;
  L->e2[0] = L->n[1] * L->e1[2] - L->n[2] * L->e1[1];
  L->e2[1] = L->n[2] * L->e1[0] - L->n[0] * L->e1[2];
  L->e2[2] = L->n[0] * L->e1[1] - L->n[1] * L->e1[0];
  L->px_per_m = fmax(L->width_px, L->height_px) / L->sensor_w;
  L->cx = 0.5 * L->width_px;
  L->cy = 0.5 * L->height_px;
  L->focus = L->focus_inv > 0.0 ? 1.0 / L->focus_inv : INFINITY;
  L->s = _df_sensor_distance(L->f, L->n[2], L->focus_inv);

  const double nxy = sqrt(L->n[0] * L->n[0] + L->n[1] * L->n[1]);
  L->hinge = nxy > 0.0 ? L->f / nxy : INFINITY;
  for(int k = 0; k < 3; k++) L->plane_n[k] = L->s * L->n[k] - (k == 2 ? L->f : 0.0);
  L->plane_d = L->s * L->f;
  const double pl = sqrt(_df_dot3(L->plane_n, L->plane_n));
  L->plane_angle = acos(fmin(1.0, fabs(L->plane_n[2]) / pl));
  return L->s > 0.0 ? DT_DEPTHFOCUS_OK : DT_DEPTHFOCUS_FOCUS_RANGE;
}

/* pixel (u, v) of the full image with z-depth z -> camera-frame point */
static inline void dt_depthfocus_backproject(const dt_depthfocus_lens_t *L,
                                             const double u, const double v, const double z,
                                             double P[3])
{
  P[0] = (u - L->cx) * z / L->f_px;
  P[1] = (v - L->cy) * z / L->f_px;
  P[2] = z;
}

/* exact blur ellipse of point P on the sensor.
   E:      ellipse matrix in px^2 (E[0] = xx, E[1] = xy, E[2] = yy)
   offset: ellipse centre minus chief-ray point, px (may be NULL)
   returns the side of the focus plane: +1 beyond it, -1 in front of it,
   0 exactly on it. Points closer than one focal length to the lens plane
   have no real image; they get side -1 and E = (inf, 0, inf). */
static inline int dt_depthfocus_blur(const dt_depthfocus_lens_t *L, const double P[3],
                                     double E[3], double offset[2])
{
  const double p = _df_dot3(L->n, P);
  if(p <= L->f)
  {
    E[0] = E[2] = INFINITY; E[1] = 0.0;
    if(offset) offset[0] = offset[1] = 0.0;
    return -1;
  }
  const double k = L->f / (p - L->f);
  const double Q[3] = { -P[0] * k, -P[1] * k, -P[2] * k };   // image point P'

  // homography (lens-plane coordinates (a, b, 1) -> sensor, homogeneous):
  // rows of T * [e1 e2 -P'] with T = [[-(s+Qz), 0, Qx], [0, -(s+Qz), Qy], [0, 0, 1]]
  const double g = -(L->s + Q[2]);
  double h1[3] = { g * L->e1[0] + Q[0] * L->e1[2], g * L->e2[0] + Q[0] * L->e2[2],
                   -g * Q[0] - Q[0] * Q[2] };
  double h2[3] = { g * L->e1[1] + Q[1] * L->e1[2], g * L->e2[1] + Q[1] * L->e2[2],
                   -g * Q[1] - Q[1] * Q[2] };
  const double h3[3] = { L->e1[2], L->e2[2], -Q[2] };

  // move the origin to the chief-ray point S0 = -s Q_xy / Q_z
  const double s0x = -L->s * Q[0] / Q[2];
  const double s0y = -L->s * Q[1] / Q[2];
  for(int j = 0; j < 3; j++)
  {
    h1[j] -= s0x * h3[j];
    h2[j] -= s0y * h3[j];
  }

  // dual conic H diag(r^2, r^2, -1) H^T
  const double r2 = L->r * L->r;
#define _DF_DUAL(a, b) (r2 * ((a)[0] * (b)[0] + (a)[1] * (b)[1]) - (a)[2] * (b)[2])
  const double c11 = _DF_DUAL(h1, h1), c12 = _DF_DUAL(h1, h2), c22 = _DF_DUAL(h2, h2);
  const double c13 = _DF_DUAL(h1, h3), c23 = _DF_DUAL(h2, h3), c33 = _DF_DUAL(h3, h3);
#undef _DF_DUAL
  const double x0 = c13 / c33, y0 = c23 / c33;
  const double pp = L->px_per_m * L->px_per_m;
  E[0] = (x0 * x0 - c11 / c33) * pp;
  E[1] = (x0 * y0 - c12 / c33) * pp;
  E[2] = (y0 * y0 - c22 / c33) * pp;
  // the sensor image is a point reflection of the scene: E is unchanged
  if(offset)
  {
    offset[0] = -x0 * L->px_per_m;
    offset[1] = -y0 * L->px_per_m;
  }
  // P' in front of the sensor (closer to the lens) means P lies beyond the
  // focus plane
  return (L->s + Q[2] > 0.0) - (L->s + Q[2] < 0.0);
}

/* ellipse semi-axes (px) and the angle of the major axis (rad) */
static inline void dt_depthfocus_ellipse_axes(const double E[3], double *major, double *minor,
                                              double *angle)
{
  const double tr = 0.5 * (E[0] + E[2]);
  const double dd = sqrt(fmax(0.0, 0.25 * (E[0] - E[2]) * (E[0] - E[2]) + E[1] * E[1]));
  *major = sqrt(fmax(0.0, tr + dd));
  *minor = sqrt(fmax(0.0, tr - dd));
  *angle = 0.5 * atan2(2.0 * E[1], E[0] - E[2]);
}

/* diameter (px) of the circle with the same area as the ellipse */
static inline double dt_depthfocus_equivalent_diameter(const double E[3])
{
  const double det = E[0] * E[2] - E[1] * E[1];
  return 2.0 * sqrt(sqrt(fmax(0.0, det)));
}

/* untilted circle of confusion (px) for z-depth z, ignoring tilt and swing */
static inline double dt_depthfocus_coc_untilted(const dt_depthfocus_lens_t *L, const double z)
{
  const double A = L->f / L->N;
  return A * L->f * fabs(L->focus_inv - 1.0 / z) / (1.0 - L->f * L->focus_inv) * L->px_per_m;
}

/* inverse focus distance that puts P on the focus plane with the current
   tilt and swing (click-to-focus); returns 0 on success */
static inline int dt_depthfocus_focus_through(const dt_depthfocus_lens_t *L, const double P[3],
                                              double *focus_inv)
{
  const double den = _df_dot3(L->n, P) - L->f;
  if(den <= 0.0 || P[2] <= 0.0) return 1;
  // sensor distance that images P sharply: s = f P_z / (n.P - f)
  *focus_inv = L->n[2] / L->f - den / (L->f * P[2]);
  return 0;
}

/* lens orientation and focus distance whose plane of sharp focus passes
   through P1, P2, P3 (closed form, see above). On success sets L->focus,
   L->tilt, L->swing and the derived fields. max_angle limits |tilt| and
   |swing| (rad). The caller should verify with dt_depthfocus_blur(). */
static inline dt_depthfocus_status_t dt_depthfocus_solve_3points(dt_depthfocus_lens_t *L,
                                                                 const double P1[3],
                                                                 const double P2[3],
                                                                 const double P3[3],
                                                                 const double max_angle)
{
  // plane through the points: c = (P2-P1) x (P3-P1), c . P = c . P1 =: d
  const double a[3] = { P2[0] - P1[0], P2[1] - P1[1], P2[2] - P1[2] };
  const double b[3] = { P3[0] - P1[0], P3[1] - P1[1], P3[2] - P1[2] };
  const double c[3] = { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
  const double cl = sqrt(_df_dot3(c, c));
  const double scale = sqrt(_df_dot3(a, a) * _df_dot3(b, b));
  if(cl <= 1e-9 * scale) return DT_DEPTHFOCUS_DEGENERATE;
  const double d = _df_dot3(c, P1);
  // distance of the plane from the lens centre, relative to the point spread
  if(fabs(d) / cl <= 1e-9 * sqrt(scale)) return DT_DEPTHFOCUS_DEGENERATE;
  const double m[3] = { c[0] / d, c[1] / d, c[2] / d };   // plane: m . P = 1

  // focus plane (s n - f z^) . P = s f  <=>  (n / f - z^ / s) . P = 1, so
  // n = f m + (f / s) z^ with |n| = 1 and n_z > 0
  const double fx = L->f * m[0], fy = L->f * m[1];
  const double q = 1.0 - fx * fx - fy * fy;
  if(q <= 0.0) return DT_DEPTHFOCUS_NO_SOLUTION;
  const double nz = sqrt(q);
  if(nz - L->f * m[2] <= 0.0) return DT_DEPTHFOCUS_NO_SOLUTION;   // f / s <= 0
  // n = (sin w cos t, sin t, cos w cos t)
  const double tilt = asin(fy);
  const double swing = atan2(fx, nz);
  if(fabs(tilt) > max_angle || fabs(swing) > max_angle) return DT_DEPTHFOCUS_TILT_RANGE;
  L->tilt = tilt;
  L->swing = swing;
  L->focus_inv = m[2];
  return dt_depthfocus_lens_setup(L);
}

/* untilted depth of field around the focus distance for a circle of
   confusion of c_px pixels; near and far limits in m (far may be INFINITY).
   From the CoC formula: |1/s_f - 1/z| = c (1 - f/s_f) / (A f). */
static inline void dt_depthfocus_dof(const dt_depthfocus_lens_t *L, const double c_px,
                                     double *near, double *far)
{
  const double c = c_px / L->px_per_m;
  const double A = L->f / L->N;
  const double delta = c * (1.0 - L->f * L->focus_inv) / (A * L->f);
  const double inv_near = L->focus_inv + delta, inv_far = L->focus_inv - delta;
  *near = inv_near > 0.0 ? 1.0 / inv_near : INFINITY;
  *far = inv_far > 0.0 ? 1.0 / inv_far : INFINITY;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs: on; indent-mode c; remove-trailing-spaces: modified;
// clang-format on
