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

/* ------------------------------------------------------------------------
   Renderer

   Input: linear scene-referred RGBA (alpha ignored), z-depth and the blur
   ellipse of every pixel, all at buffer resolution. Output: linear RGBA.

   Layers. The inverse depth range [inv_far, inv_near] of the whole image is
   split into `layers` layers. A pixel at layer coordinate t (0 = farthest)
   is opaque in layer floor(t) and has coverage frac(t) in layer floor(t)+1.
   Compositing back to front with premultiplied "over" then reproduces every
   pixel exactly where nothing is blurred, and changes continuously with
   depth. Every pixel is blurred with its own ellipse whichever layer it
   is in, so the blur size never steps at layer boundaries; layers only
   order occlusion.

   Hidden background. Before layer k is blurred, the area covered by nearer
   layers is filled by pull-push from the pixels of layer k and everything
   farther (colour and blur ellipse). A blurred foreground edge then reveals
   plausible background instead of black, and a sharp foreground never
   leaks into the background behind it. Empty layers are skipped.

   Blur. Scatter: each source pixel spreads its premultiplied value over its
   kernel with unit total weight. The kernel is the unit disc, or a regular
   polygon with `blades` sides, optionally intersected with a disc shifted
   towards the frame centre (cat's eye), and mapped onto the ellipse by the
   symmetric square root of E. It is drawn row by row: a prefix-sum
   difference buffer for the inner pixels plus fractional coverage at both
   ends, and vertical antialiasing with about 32 sample heights per
   kernel, so the weights change continuously with the ellipse. Kernels above 32 px are split between
   pyramid levels by log2(diameter) and drawn at 1/2, 1/4, ... resolution,
   then upsampled; the split is linear, so nothing steps.

   Normalisation. Kernels have unit mass; the alpha of the composite is 1
   except where kernel mass left the buffer, and the result is divided by
   it, so there are no dark borders.
   ------------------------------------------------------------------------ */

#include <stdlib.h>
#include <string.h>

#ifndef DF_ALLOC
#define DF_ALLOC(bytes) malloc(bytes)
#define DF_FREE(ptr) free(ptr)
#endif

#if defined(DT_OMP_PRAGMA)
#define _DF_OMP(...) DT_OMP_PRAGMA(__VA_ARGS__)
#elif defined(_OPENMP)
#define _DF_OMP_STR(...) #__VA_ARGS__
#define _DF_OMP(...) _Pragma(_DF_OMP_STR(omp __VA_ARGS__))
#else
#define _DF_OMP(...)
#endif

#define DF_LEVEL0_DIAMETER 32.0f   // kernels above this go to coarser levels
#define DF_MAX_LEVELS 8
#define DF_MAX_SPANS 1024

typedef struct dt_depthfocus_render_t
{
  int width, height;        // buffer size, px
  int layers;               // >= 1
  float inv_near, inv_far;  // inverse depth range of the layers, 1/m (whole image)
  int blades;               // < 3: circular aperture
  float blade_rotation;     // rad
  float cat_eye;            // 0..1
  // full-frame position of buffer pixel (x, y): (frame_x0 + (x + 0.5) * frame_step, ...)
  float frame_x0, frame_y0, frame_step;
  float frame_cx, frame_cy, frame_half_diag;
  float highlight_boost;    // 0 = off
  float highlight_threshold;
  float max_diameter;       // kernels are clamped to this, px
} dt_depthfocus_render_t;

typedef struct _df_kernel_t
{
  double a[2], b[2];        // unit-disc coordinates p = a * dx + b * dy
  double ry;                // vertical half extent, px
  int nq;                   // polygon sides (0 = disc)
  double q[16][2], qh;      // half-planes q . p <= qh
  int cat;                  // intersect with the shifted disc |p - s| <= 1
  double s[2];
} _df_kernel_t;

static inline float _df_major_diameter(const float *E)
{
  const float tr = 0.5f * (E[0] + E[2]);
  const float dd = sqrtf(fmaxf(0.0f, 0.25f * (E[0] - E[2]) * (E[0] - E[2]) + E[1] * E[1]));
  return 2.0f * sqrtf(fmaxf(0.0f, tr + dd));
}

/* kernel for ellipse E (px^2) at full-frame normalised position rho
   (frame centre 0, corners |rho| = 1) */
static inline void _df_kernel_setup(_df_kernel_t *k, const double E[3], const dt_depthfocus_render_t *R,
                                    const double rho[2])
{
  // keep M invertible: in-focus pixels get a 0.05 px radius
  const double e0 = E[0] + 0.0025, e1 = E[1], e2 = E[2] + 0.0025;
  // symmetric square root M of E and its inverse
  const double det = e0 * e2 - e1 * e1;
  const double sd = sqrt(fmax(det, 1e-30));
  const double t = sqrt(e0 + e2 + 2.0 * sd);
  const double m0 = (e0 + sd) / t, m1 = e1 / t, m2 = (e2 + sd) / t;
  const double mdet = m0 * m2 - m1 * m1;
  const double i0 = m2 / mdet, i1 = -m1 / mdet, i2 = m0 / mdet;
  k->a[0] = i0; k->a[1] = i1;
  k->b[0] = i1; k->b[1] = i2;
  k->ry = sqrt(e2);
  k->nq = 0;
  if(R->blades >= 3)
  {
    k->nq = R->blades > 16 ? 16 : R->blades;
    for(int j = 0; j < k->nq; j++)
    {
      const double ang = R->blade_rotation + (j + 0.5) * 2.0 * M_PI / k->nq;
      k->q[j][0] = cos(ang);
      k->q[j][1] = sin(ang);
    }
    k->qh = cos(M_PI / k->nq);
  }
  k->cat = 0;
  const double rl = sqrt(rho[0] * rho[0] + rho[1] * rho[1]);
  if(R->cat_eye > 0.0f && rl > 1e-6)
  {
    // shift along the radial direction expressed in unit-disc coordinates
    const double ux = i0 * rho[0] + i1 * rho[1], uy = i1 * rho[0] + i2 * rho[1];
    const double ul = sqrt(ux * ux + uy * uy);
    const double amount = 2.0 * R->cat_eye * fmin(1.0, rl);
    k->s[0] = -amount * ux / ul;
    k->s[1] = -amount * uy / ul;
    k->cat = 1;
  }
}

/* x interval of the kernel at row offset dy; returns 0 if empty */
static inline int _df_kernel_span(const _df_kernel_t *k, const double dy, double *xl, double *xr)
{
  const double bx = k->b[0] * dy, by = k->b[1] * dy;
  const double aa = k->a[0] * k->a[0] + k->a[1] * k->a[1];
  double lo, hi;
  if(k->nq == 0)
  {
    const double ab = k->a[0] * bx + k->a[1] * by;
    const double disc = ab * ab - aa * (bx * bx + by * by - 1.0);
    if(disc <= 0.0) return 0;
    const double r = sqrt(disc);
    lo = (-ab - r) / aa;
    hi = (-ab + r) / aa;
  }
  else
  {
    lo = -INFINITY;
    hi = INFINITY;
    for(int j = 0; j < k->nq; j++)
    {
      const double qa = k->q[j][0] * k->a[0] + k->q[j][1] * k->a[1];
      const double rhs = k->qh - (k->q[j][0] * bx + k->q[j][1] * by);
      if(fabs(qa) < 1e-12)
      {
        if(rhs < 0.0) return 0;
      }
      else if(qa > 0.0) hi = fmin(hi, rhs / qa);
      else lo = fmax(lo, rhs / qa);
    }
    if(hi <= lo) return 0;
  }
  if(k->cat)
  {
    const double cx = bx - k->s[0], cy = by - k->s[1];
    const double ab = k->a[0] * cx + k->a[1] * cy;
    const double disc = ab * ab - aa * (cx * cx + cy * cy - 1.0);
    if(disc <= 0.0) return 0;
    const double r = sqrt(disc);
    lo = fmax(lo, (-ab - r) / aa);
    hi = fmin(hi, (-ab + r) / aa);
    if(hi <= lo) return 0;
  }
  *xl = lo;
  *xr = hi;
  return 1;
}

/* scatter one level: src is premultiplied RGBA, ell the ellipses (px^2 at
   this level), rho_* map level pixels to the normalised frame position.
   out (RGBA) is overwritten. */
static inline void _df_scatter_level(const float *const restrict src, const float *const restrict ell,
                              const int w, const int h, const dt_depthfocus_render_t *R,
                              const double level_step, float *const restrict out)
{
  float max_ry = 0.0f;
  for(size_t i = 0; i < (size_t)w * h; i++)
    if(src[4 * i + 3] > 0.0f) max_ry = fmaxf(max_ry, sqrtf(fmaxf(0.0f, ell[3 * i + 2])));
  const int reach = (int)ceilf(max_ry) + 2;
  const int band = reach * 2 > 32 ? reach * 2 : 32;
  const int nbands = (h + band - 1) / band;

  _DF_OMP(parallel for schedule(dynamic, 1))
  for(int bi = 0; bi < nbands; bi++)
  {
    const int y0 = bi * band, y1 = y0 + band < h ? y0 + band : h;
    const int bh = y1 - y0;
    float *diff = calloc((size_t)bh * (w + 1) * 4, sizeof(float));
    float *direct = calloc((size_t)bh * w * 4, sizeof(float));
    double *spans = malloc(sizeof(double) * 3 * DF_MAX_SPANS);
    const int sy0 = y0 - reach > 0 ? y0 - reach : 0, sy1 = y1 + reach < h ? y1 + reach : h;
    for(int sy = sy0; sy < sy1; sy++)
      for(int sx = 0; sx < w; sx++)
      {
        const size_t si = (size_t)sy * w + sx;
        const float *v = src + 4 * si;
        if(!(v[3] > 0.0f)) continue;
        const double E[3] = { ell[3 * si], ell[3 * si + 1], ell[3 * si + 2] };
        const double ry = sqrt(fmax(0.0, E[2] + 0.0025));
        const double cy = sy + 0.5, cx = sx + 0.5;
        if(cy + ry < y0 || cy - ry > y1) continue;
        // frame position for the cat's eye
        const double fx = R->frame_x0 + cx * level_step * R->frame_step;
        const double fy = R->frame_y0 + cy * level_step * R->frame_step;
        const double rho[2] = { (fx - R->frame_cx) / R->frame_half_diag, (fy - R->frame_cy) / R->frame_half_diag };
        _df_kernel_t k;
        _df_kernel_setup(&k, E, R, rho);
        const double dmaj = 2.0 * sqrt(fmax(E[0], E[2]) + fabs(E[1]));
        // sub-rows: about 32 sample heights per kernel (2 per sub-row), so
        // the quadrature changes in small steps as the kernel grows
        const int nsub = dmaj >= 16.0 ? 1 : dmaj < 2.0 ? 8 : (int)ceil(16.0 / dmaj);
        // all spans first: the total area normalises the kernel
        int ns = 0;
        double total = 0.0;
        const int r0 = (int)floor(cy - k.ry - 1.0), r1 = (int)ceil(cy + k.ry + 1.0);
        for(int r = r0; r <= r1 && ns < DF_MAX_SPANS; r++)
          for(int s = 0; s < nsub && ns < DF_MAX_SPANS; s++)
          {
            // vertical antialiasing: average the span over 2 heights within
            // the sub-row and shrink it by the share of heights inside the
            // shape, so rows at the top and bottom fade in continuously
            double sl = 0.0, sr = 0.0;
            int inside = 0;
            for(int q = 0; q < 2; q++)
            {
              const double dy = r + (s + (q + 0.5) / 2.0) / nsub - cy;
              double xl, xr;
              if(!_df_kernel_span(&k, dy, &xl, &xr)) continue;
              sl += xl;
              sr += xr;
              inside++;
            }
            if(!inside) continue;
            const double mid = 0.5 * (sl + sr) / inside;
            const double half = 0.25 * (sr - sl);   // mean half width times inside / 2
            spans[3 * ns] = r;
            spans[3 * ns + 1] = cx + mid - half;
            spans[3 * ns + 2] = cx + mid + half;
            total += 2.0 * half / nsub;
            ns++;
          }
        if(total <= 0.0)
        {
          // degenerate: keep the value in place
          spans[0] = sy; spans[1] = sx; spans[2] = sx + 1.0;
          ns = 1;
          total = 1.0 / nsub;
        }
        const float wgt = (float)(1.0 / (total * nsub));
        const float val[4] = { v[0] * wgt, v[1] * wgt, v[2] * wgt, v[3] * wgt };
        for(int j = 0; j < ns; j++)
        {
          const int r = (int)spans[3 * j];
          if(r < y0 || r >= y1) continue;
          double X0 = spans[3 * j + 1], X1 = spans[3 * j + 2];
          if(X1 <= 0.0 || X0 >= w) continue;
          X0 = fmax(X0, 0.0);
          X1 = fmin(X1, (double)w);
          const int c0 = (int)floor(X0), c1 = (int)floor(X1);
          float *drow = direct + (size_t)(r - y0) * w * 4;
          if(c0 == c1)
          {
            const float cov = (float)(X1 - X0);
            for(int c = 0; c < 4; c++) drow[4 * c0 + c] += cov * val[c];
            continue;
          }
          // partial first and last columns, full columns c0+1 .. c1-1 via diff
          const float cov0 = (float)(c0 + 1 - X0), cov1 = (float)(X1 - c1);
          for(int c = 0; c < 4; c++) drow[4 * c0 + c] += cov0 * val[c];
          if(c1 < w)
            for(int c = 0; c < 4; c++) drow[4 * c1 + c] += cov1 * val[c];
          if(c1 > c0 + 1)
          {
            float *frow = diff + (size_t)(r - y0) * (w + 1) * 4;
            for(int c = 0; c < 4; c++)
            {
              frow[4 * (c0 + 1) + c] += val[c];
              frow[4 * c1 + c] -= val[c];
            }
          }
        }
      }
    for(int r = 0; r < bh; r++)
    {
      float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      const float *frow = diff + (size_t)r * (w + 1) * 4;
      const float *drow = direct + (size_t)r * w * 4;
      float *orow = out + (size_t)(y0 + r) * w * 4;
      for(int x = 0; x < w; x++)
        for(int c = 0; c < 4; c++)
        {
          acc[c] += frow[4 * x + c];
          orow[4 * x + c] = acc[c] + drow[4 * x + c];
        }
    }
    free(diff);
    free(direct);
    free(spans);
  }
}

/* blur premultiplied RGBA `src` with per-pixel ellipses `ell` (px^2);
   result added to `out` */
static inline void _df_blur_layer(const float *const restrict src, const float *const restrict ell, const int w,
                           const int h, const dt_depthfocus_render_t *R, float *const restrict out)
{
  const size_t n = (size_t)w * h;
  // pyramid level weights from the major diameter
  int maxlev = 0;
  float *lw = DF_ALLOC(sizeof(float) * n * 2);   // per pixel: level index (as float), weight of the upper level
  for(size_t i = 0; i < n; i++)
  {
    float d = _df_major_diameter(ell + 3 * i);
    if(!(src[4 * i + 3] > 0.0f)) d = 0.0f;
    const float u = d > DF_LEVEL0_DIAMETER ? fminf(log2f(d / DF_LEVEL0_DIAMETER), DF_MAX_LEVELS - 1.001f) : 0.0f;
    const int l = (int)u;
    lw[2 * i] = (float)l;
    lw[2 * i + 1] = u - l;
    if(src[4 * i + 3] > 0.0f && l + (u > l) > maxlev) maxlev = l + (u > l);
  }
  float *lsrc = DF_ALLOC(sizeof(float) * 4 * n);
  float *lell = DF_ALLOC(sizeof(float) * 3 * n);
  float *lout = DF_ALLOC(sizeof(float) * 4 * n);
  for(int lev = 0; lev <= maxlev; lev++)
  {
    const int step = 1 << lev;
    const int lwid = (w + step - 1) / step, lhei = (h + step - 1) / step;
    const float inv_area = 1.0f / (float)(step * step), e_scale = 1.0f / (float)(step * step);
    int any = 0;
    // box-downsample the share of this level
    _DF_OMP(parallel for schedule(static) reduction(|:any))
    for(int ly = 0; ly < lhei; ly++)
      for(int lx = 0; lx < lwid; lx++)
      {
        float acc[4] = { 0 }, eacc[3] = { 0 }, ew = 0.0f;
        for(int y = ly * step; y < (ly + 1) * step && y < h; y++)
          for(int x = lx * step; x < (lx + 1) * step && x < w; x++)
          {
            const size_t i = (size_t)y * w + x;
            const int l = (int)lw[2 * i];
            const float f = lw[2 * i + 1];
            const float share = l == lev ? 1.0f - f : l + 1 == lev ? f : 0.0f;
            if(share <= 0.0f || !(src[4 * i + 3] > 0.0f)) continue;
            for(int c = 0; c < 4; c++) acc[c] += share * src[4 * i + c];
            const float ww = share * src[4 * i + 3];
            for(int c = 0; c < 3; c++) eacc[c] += ww * ell[3 * i + c];
            ew += ww;
          }
        const size_t li = (size_t)ly * lwid + lx;
        for(int c = 0; c < 4; c++) lsrc[4 * li + c] = acc[c] * inv_area;
        for(int c = 0; c < 3; c++) lell[3 * li + c] = ew > 0.0f ? eacc[c] / ew * e_scale : 0.0f;
        any |= acc[3] > 0.0f;
      }
    if(!any) continue;
    _df_scatter_level(lsrc, lell, lwid, lhei, R, (double)step, lout);
    if(lev == 0)
    {
      for(size_t i = 0; i < 4 * n; i++) out[i] += lout[i];
      continue;
    }
    // bilinear upsampling to the buffer
    _DF_OMP(parallel for schedule(static))
    for(int y = 0; y < h; y++)
    {
      const float fy = (y + 0.5f) / step - 0.5f;
      const int y0 = (int)floorf(fy);
      const float wy = fy - y0;
      const int ya = y0 < 0 ? 0 : y0 >= lhei ? lhei - 1 : y0;
      const int yb = y0 + 1 < 0 ? 0 : y0 + 1 >= lhei ? lhei - 1 : y0 + 1;
      for(int x = 0; x < w; x++)
      {
        const float fx = (x + 0.5f) / step - 0.5f;
        const int x0 = (int)floorf(fx);
        const float wx = fx - x0;
        const int xa = x0 < 0 ? 0 : x0 >= lwid ? lwid - 1 : x0;
        const int xb = x0 + 1 < 0 ? 0 : x0 + 1 >= lwid ? lwid - 1 : x0 + 1;
        for(int c = 0; c < 4; c++)
          out[4 * ((size_t)y * w + x) + c]
              += (1 - wy) * ((1 - wx) * lout[4 * ((size_t)ya * lwid + xa) + c] + wx * lout[4 * ((size_t)ya * lwid + xb) + c])
                 + wy * ((1 - wx) * lout[4 * ((size_t)yb * lwid + xa) + c] + wx * lout[4 * ((size_t)yb * lwid + xb) + c]);
      }
    }
  }
  DF_FREE(lw);
  DF_FREE(lsrc);
  DF_FREE(lell);
  DF_FREE(lout);
}

/* pull-push fill of `nc` channels stored premultiplied by the weight in
   channel nc (so nc + 1 floats per pixel). Pixels with weight 0 receive the
   extrapolation of their surroundings; on return every pixel has weight 1
   and its channels are plain (not premultiplied) values. */
static inline void _df_pull_push(float *const restrict buf, const int w, const int h, const int nc)
{
  const int st = nc + 1;
  if(w <= 1 && h <= 1)
  {
    const float wt = buf[nc];
    for(int c = 0; c < nc; c++) buf[c] = wt > 0.0f ? buf[c] / wt : 0.0f;
    buf[nc] = 1.0f;
    return;
  }
  const int cw = (w + 1) / 2, ch = (h + 1) / 2;
  float *coarse = DF_ALLOC(sizeof(float) * st * cw * ch);
  // pull: 2x2 sums, weights capped at 1
  _DF_OMP(parallel for schedule(static))
  for(int y = 0; y < ch; y++)
    for(int x = 0; x < cw; x++)
    {
      float acc[8] = { 0 };
      for(int j = 0; j < 2; j++)
        for(int i = 0; i < 2; i++)
        {
          const int xx = 2 * x + i, yy = 2 * y + j;
          if(xx >= w || yy >= h) continue;
          const float *p = buf + (size_t)st * ((size_t)yy * w + xx);
          for(int c = 0; c < st; c++) acc[c] += p[c];
        }
      const float s = acc[nc] > 1.0f ? 1.0f / acc[nc] : 1.0f;
      float *q = coarse + (size_t)st * ((size_t)y * cw + x);
      for(int c = 0; c < st; c++) q[c] = acc[c] * s;
    }
  _df_pull_push(coarse, cw, ch, nc);
  // push: fill the missing weight with the bilinear upsampled coarse level
  _DF_OMP(parallel for schedule(static))
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float *p = buf + (size_t)st * ((size_t)y * w + x);
      const float wt = fminf(p[nc], 1.0f);
      const float fy = (y + 0.5f) * 0.5f - 0.5f, fx = (x + 0.5f) * 0.5f - 0.5f;
      const int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
      const float wy = fy - y0, wx = fx - x0;
      float up[7] = { 0 };
      for(int j = 0; j < 2; j++)
        for(int i = 0; i < 2; i++)
        {
          const int yy = y0 + j < 0 ? 0 : y0 + j >= ch ? ch - 1 : y0 + j;
          const int xx = x0 + i < 0 ? 0 : x0 + i >= cw ? cw - 1 : x0 + i;
          const float k = (j ? wy : 1 - wy) * (i ? wx : 1 - wx);
          const float *q = coarse + (size_t)st * ((size_t)yy * cw + xx);
          for(int c = 0; c < nc; c++) up[c] += k * q[c];
        }
      const float sum = p[nc];
      for(int c = 0; c < nc; c++)
      {
        const float own = sum > 0.0f ? p[c] / sum : 0.0f;
        p[c] = wt * own + (1.0f - wt) * up[c];
      }
      p[nc] = 1.0f;
    }
  DF_FREE(coarse);
}

/* exact Euclidean distance transform (Meijster, Roerdink and Hesselink, "A
   general algorithm for computing distance transforms in linear time",
   2000), in integers so that the OpenCL version (depthfocus.cl) gives the
   same result. zero[i] != 0 marks the pixels the distance is measured to;
   d receives the distance (px), 1e30 where there is none. g (int, w x h)
   and st (int, 2 x w per thread) are scratch. */
static inline int _df_floordiv(const int a, const int b)
{
  const int q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

static inline void _df_edt_row(const int *const restrict g, const int m, const int inf, int *const restrict s,
                               int *const restrict t, float *const restrict d)
{
#define _DF_F(x, i) (((x) - (i)) * ((x) - (i)) + g[i] * g[i])
  int q = 0;
  s[0] = 0;
  t[0] = 0;
  for(int u = 1; u < m; u++)
  {
    while(q >= 0 && _DF_F(t[q], s[q]) > _DF_F(t[q], u)) q--;
    if(q < 0)
    {
      q = 0;
      s[0] = u;
    }
    else
    {
      const int wv = 1 + _df_floordiv(u * u - s[q] * s[q] + g[u] * g[u] - g[s[q]] * g[s[q]], 2 * (u - s[q]));
      if(wv < m)
      {
        q++;
        s[q] = u;
        t[q] = wv;
      }
    }
  }
  for(int u = m - 1; u >= 0; u--)
  {
    const int D = _DF_F(u, s[q]);
    d[u] = D >= inf * inf ? 1e30f : sqrtf((float)D);
    if(u == t[q]) q--;
  }
#undef _DF_F
}

static inline void _df_distance(const unsigned char *const restrict zero, const int w, const int h,
                                int *const restrict g, float *const restrict d)
{
  // larger than any distance in the image; inf^2 + w^2 still fits an int
  const int inf = w + h;
  _DF_OMP(parallel for schedule(static))
  for(int x = 0; x < w; x++)
  {
    // distance to the nearest zero in the column, two sweeps
    int *gc = g + x;
    gc[0] = zero[x] ? 0 : inf;
    for(int y = 1; y < h; y++)
      gc[(size_t)y * w] = zero[(size_t)y * w + x] ? 0 : (gc[(size_t)(y - 1) * w] >= inf ? inf : gc[(size_t)(y - 1) * w] + 1);
    for(int y = h - 2; y >= 0; y--)
      if(gc[(size_t)(y + 1) * w] < gc[(size_t)y * w]) gc[(size_t)y * w] = gc[(size_t)(y + 1) * w] + 1;
  }
  _DF_OMP(parallel)
  {
    int *st = malloc(sizeof(int) * 2 * w);
    _DF_OMP(for schedule(static))
    for(int y = 0; y < h; y++)
      _df_edt_row(g + (size_t)y * w, w, inf, st, st + w, d + (size_t)y * w);
    free(st);
  }
}

/* render: in (RGBA), depth (z-depth, m), ell (px^2, 3 per pixel), out (RGBA) */
static inline void dt_depthfocus_render(const float *const restrict in, const float *const restrict depth,
                                 const float *const restrict ell, const dt_depthfocus_render_t *R,
                                 float *const restrict out)
{
  const int w = R->width, h = R->height;
  const size_t n = (size_t)w * h;
  const int K = R->layers < 1 ? 1 : R->layers;
  float *t = DF_ALLOC(sizeof(float) * n);           // layer coordinate
  float *col = DF_ALLOC(sizeof(float) * 4 * n);     // highlight-boosted colour
  float *E = DF_ALLOC(sizeof(float) * 3 * n);       // clamped ellipses
  int *count = calloc(K + 1, sizeof(int));
  const float span = R->inv_near - R->inv_far;
  const float maxd2 = 0.25f * R->max_diameter * R->max_diameter;

  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++)
  {
    const float inv = 1.0f / fmaxf(depth[i], 1e-6f);
    float u = K > 1 && span > 0.0f ? (inv - R->inv_far) / span * (K - 1) : 0.0f;
    t[i] = fminf(fmaxf(u, 0.0f), (float)(K - 1));
    // clamp the major semi-axis to max_diameter / 2, keeping the shape
    float e0 = ell[3 * i], e1 = ell[3 * i + 1], e2 = ell[3 * i + 2];
    if(!(e0 >= 0.0f) || !(e2 >= 0.0f) || !isfinite(e0) || !isfinite(e2)) { e0 = e2 = maxd2; e1 = 0.0f; }
    const float dmaj = _df_major_diameter((const float[3]){ e0, e1, e2 });
    if(dmaj > R->max_diameter)
    {
      const float s = (R->max_diameter * R->max_diameter) / (dmaj * dmaj);
      e0 *= s; e1 *= s; e2 *= s;
    }
    E[3 * i] = e0; E[3 * i + 1] = e1; E[3 * i + 2] = e2;
    // highlight boost: clipped highlights stand for more light than their
    // value. It only brightens their bokeh: it fades in between 1 and 4 px
    // of blur, so highlights in focus are unchanged.
    const float *p = in + 4 * i;
    float boost = 1.0f;
    if(R->highlight_boost > 0.0f)
    {
      const float m = fmaxf(p[0], fmaxf(p[1], p[2]));
      const float fade = fminf(fmaxf((fminf(dmaj, R->max_diameter) - 1.0f) / 3.0f, 0.0f), 1.0f);
      if(m > R->highlight_threshold)
        boost = 1.0f + fade * R->highlight_boost * (m - R->highlight_threshold)
                               / fmaxf(R->highlight_threshold, 1e-6f);
    }
    for(int c = 0; c < 3; c++) col[4 * i + c] = p[c] * boost;
    col[4 * i + 3] = 1.0f;
  }
  for(size_t i = 0; i < n; i++)
  {
    const int lo = (int)t[i];
    count[lo]++;
    if(t[i] > lo) count[lo + 1]++;
  }

  float *acc = DF_ALLOC(sizeof(float) * 4 * n);      // composite, premultiplied
  float *src = DF_ALLOC(sizeof(float) * 4 * n);
  float *sell = DF_ALLOC(sizeof(float) * 3 * n);
  float *fill = DF_ALLOC(sizeof(float) * 7 * n);     // pull-push: rgb, ellipse, weight
  float *blur = DF_ALLOC(sizeof(float) * 4 * n);
  float *dist = DF_ALLOC(sizeof(float) * n);
  unsigned char *zero = DF_ALLOC(n);
  int *gcol = DF_ALLOC(sizeof(int) * n);
  memset(acc, 0, sizeof(float) * 4 * n);
  float rmax = 0.0f;
  for(size_t i = 0; i < n; i++) rmax = fmaxf(rmax, 0.5f * _df_major_diameter(E + 3 * i));

  for(int k = 0; k < K; k++)
  {
    if(count[k] == 0) continue;
    // fill sources: everything at or beyond this layer
    int holes = 0;
    _DF_OMP(parallel for schedule(static) reduction(|:holes))
    for(size_t i = 0; i < n; i++)
    {
      const int lo = (int)t[i];
      float *f = fill + 7 * i;
      if(lo <= k)
      {
        for(int c = 0; c < 3; c++) f[c] = col[4 * i + c];
        for(int c = 0; c < 3; c++) f[3 + c] = E[3 * i + c];
        f[6] = 1.0f;
      }
      else
      {
        for(int c = 0; c < 7; c++) f[c] = 0.0f;
        holes = 1;
      }
    }
    if(holes)
    {
      _df_pull_push(fill, w, h, 6);
      // the layers in front stay opaque after blurring except within their
      // blur radius of the hole's edge, so filled pixels farther in than
      // that plus their own radius cannot show
      for(size_t i = 0; i < n; i++) zero[i] = (int)t[i] <= k;
      _df_distance(zero, w, h, gcol, dist);
    }

    _DF_OMP(parallel for schedule(static))
    for(size_t i = 0; i < n; i++)
    {
      const int lo = (int)t[i];
      const float fr = t[i] - lo;
      float a;
      const float *c3, *e3;
      if(lo == k) { a = 1.0f; c3 = col + 4 * i; e3 = E + 3 * i; }
      else if(lo == k - 1 && fr > 0.0f) { a = fr; c3 = col + 4 * i; e3 = E + 3 * i; }
      else if(lo > k)
      {
        e3 = fill + 7 * i + 3;
        a = dist[i] <= rmax + 0.5f * _df_major_diameter(e3) + 2.0f ? 1.0f : 0.0f;
        c3 = fill + 7 * i;
      }
      else { a = 0.0f; c3 = col + 4 * i; e3 = E + 3 * i; }
      for(int c = 0; c < 3; c++) src[4 * i + c] = a * c3[c];
      src[4 * i + 3] = a;
      for(int c = 0; c < 3; c++) sell[3 * i + c] = e3[c];
    }
    memset(blur, 0, sizeof(float) * 4 * n);
    _df_blur_layer(src, sell, w, h, R, blur);
    // over: acc = blur + (1 - alpha_blur) acc
    _DF_OMP(parallel for schedule(static))
    for(size_t i = 0; i < n; i++)
    {
      const float ia = 1.0f - fminf(blur[4 * i + 3], 1.0f);
      for(int c = 0; c < 4; c++) acc[4 * i + c] = blur[4 * i + c] + ia * acc[4 * i + c];
    }
  }

  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++)
  {
    const float a = acc[4 * i + 3];
    const float s = a > 1e-6f ? 1.0f / a : 0.0f;
    for(int c = 0; c < 3; c++) out[4 * i + c] = acc[4 * i + c] * s;
    out[4 * i + 3] = in[4 * i + 3];
  }
  DF_FREE(t);
  DF_FREE(col);
  DF_FREE(E);
  free(count);
  DF_FREE(acc);
  DF_FREE(src);
  DF_FREE(sell);
  DF_FREE(fill);
  DF_FREE(blur);
  DF_FREE(dist);
  DF_FREE(zero);
  DF_FREE(gcol);
}

/* ------------------------------------------------------------------------
   Depth upsampling and edge refinement

   The depth grid is sampled bilinearly in inverse depth, then refined by a
   confidence-weighted guided filter (He et al., "Guided Image Filtering")
   on log depth with the image's encoded luminance as the guide. Weighting
   the local regressions by the model's confidence makes low-confidence
   pixels follow the image edges and their reliable neighbours more than
   their own raw depth. strength 0 disables the refinement.
   ------------------------------------------------------------------------ */

/* sample the depth grid (gw x gh, z-depth) for buffer pixels: buffer pixel
   (x, y) sits at full-image position (frame_x0 + (x + 0.5) * frame_step, ...),
   the grid covers the full image (full_w x full_h) */
static inline void dt_depthfocus_sample_grid(const float *const restrict grid, const int gw, const int gh,
                                      const float full_w, const float full_h, const float frame_x0,
                                      const float frame_y0, const float frame_step, const int w, const int h,
                                      const int inverse, float *const restrict out)
{
  _DF_OMP(parallel for schedule(static))
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const float u = frame_x0 + (x + 0.5f) * frame_step, v = frame_y0 + (y + 0.5f) * frame_step;
      const float gx = u * gw / full_w - 0.5f, gy = v * gh / full_h - 0.5f;
      const int x0 = (int)floorf(gx), y0 = (int)floorf(gy);
      const float fx = gx - x0, fy = gy - y0;
      float acc = 0.0f;
      for(int j = 0; j < 2; j++)
        for(int i = 0; i < 2; i++)
        {
          const int xx = x0 + i < 0 ? 0 : x0 + i >= gw ? gw - 1 : x0 + i;
          const int yy = y0 + j < 0 ? 0 : y0 + j >= gh ? gh - 1 : y0 + j;
          const float g = grid[(size_t)yy * gw + xx];
          acc += (i ? fx : 1 - fx) * (j ? fy : 1 - fy) * (inverse ? 1.0f / fmaxf(g, 1e-6f) : g);
        }
      out[(size_t)y * w + x] = inverse ? 1.0f / fmaxf(acc, 1e-9f) : acc;
    }
}

/* separable box mean with radius r (clamped window at the borders) */
static inline void _df_box_mean(const float *const restrict in, float *const restrict out, float *const restrict tmp,
                         const int w, const int h, const int r)
{
  _DF_OMP(parallel for schedule(static))
  for(int y = 0; y < h; y++)
  {
    const float *row = in + (size_t)y * w;
    double s = 0.0;
    int n = 0;
    for(int x = 0; x <= r && x < w; x++) { s += row[x]; n++; }
    for(int x = 0; x < w; x++)
    {
      tmp[(size_t)y * w + x] = (float)(s / n);
      if(x + r + 1 < w) { s += row[x + r + 1]; n++; }
      if(x - r >= 0) { s -= row[x - r]; n--; }
    }
  }
  _DF_OMP(parallel for schedule(static))
  for(int x = 0; x < w; x++)
  {
    double s = 0.0;
    int n = 0;
    for(int y = 0; y <= r && y < h; y++) { s += tmp[(size_t)y * w + x]; n++; }
    for(int y = 0; y < h; y++)
    {
      out[(size_t)y * w + x] = (float)(s / n);
      if(y + r + 1 < h) { s += tmp[(size_t)(y + r + 1) * w + x]; n++; }
      if(y - r >= 0) { s -= tmp[(size_t)(y - r) * w + x]; n--; }
    }
  }
}

/* refine depth in place. rgba: guide image (linear), conf: confidence in
   (0, 1] or NULL, radius in px, eps: regularisation on the guide scale
   (0..1 encoded luminance) */
static inline void dt_depthfocus_refine_depth(const float *const restrict rgba, const float *const restrict conf,
                                       const int w, const int h, const int radius, const float eps,
                                       float *const restrict depth)
{
  if(radius < 1) return;
  const size_t n = (size_t)w * h;
  float *buf = DF_ALLOC(sizeof(float) * n * 9);
  float *I = buf, *p = buf + n, *wt = buf + 2 * n, *m1 = buf + 3 * n, *m2 = buf + 4 * n, *m3 = buf + 5 * n,
        *m4 = buf + 6 * n, *m5 = buf + 7 * n, *tmp = buf + 8 * n;
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++)
  {
    const float Y = 0.2126f * rgba[4 * i] + 0.7152f * rgba[4 * i + 1] + 0.0722f * rgba[4 * i + 2];
    I[i] = sqrtf(fmaxf(Y, 0.0f));       // rough perceptual encoding of the guide
    p[i] = logf(fmaxf(depth[i], 1e-4f));
    wt[i] = conf ? fmaxf(conf[i], 1e-3f) : 1.0f;
  }
  // weighted means: m1 = <w>, m2 = <w I>, m3 = <w p>, m4 = <w I I>, m5 = <w I p>
  _df_box_mean(wt, m1, tmp, w, h, radius);
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++) depth[i] = wt[i] * I[i];
  _df_box_mean(depth, m2, tmp, w, h, radius);
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++) depth[i] = wt[i] * p[i];
  _df_box_mean(depth, m3, tmp, w, h, radius);
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++) depth[i] = wt[i] * I[i] * I[i];
  _df_box_mean(depth, m4, tmp, w, h, radius);
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++) depth[i] = wt[i] * I[i] * p[i];
  _df_box_mean(depth, m5, tmp, w, h, radius);
  // per-window linear model p = a I + b, then averaged coefficients
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++)
  {
    const float mw = fmaxf(m1[i], 1e-9f);
    const float mI = m2[i] / mw, mp = m3[i] / mw;
    const float var = m4[i] / mw - mI * mI, cov = m5[i] / mw - mI * mp;
    const float a = cov / (var + eps);
    m2[i] = a;
    m3[i] = mp - a * mI;
  }
  _df_box_mean(m2, m4, tmp, w, h, radius);
  _df_box_mean(m3, m5, tmp, w, h, radius);
  _DF_OMP(parallel for schedule(static))
  for(size_t i = 0; i < n; i++) depth[i] = expf(m4[i] * I[i] + m5[i]);
  DF_FREE(buf);
}

/* per-pixel blur ellipses for the buffer: E in buffer px^2 and the signed
   equivalent diameter (negative in front of the focus plane) if sd != NULL */
static inline void dt_depthfocus_blur_map(const dt_depthfocus_lens_t *L, const float *const restrict depth,
                                   const float depth_scale, const int w, const int h, const float frame_x0,
                                   const float frame_y0, const float frame_step, float *const restrict ell,
                                   float *const restrict sd)
{
  const double s2 = 1.0 / ((double)frame_step * frame_step);
  _DF_OMP(parallel for schedule(static))
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t i = (size_t)y * w + x;
      double P[3], E[3];
      dt_depthfocus_backproject(L, frame_x0 + (x + 0.5) * frame_step, frame_y0 + (y + 0.5) * frame_step,
                                (double)depth[i] * depth_scale, P);
      const int side = dt_depthfocus_blur(L, P, E, NULL);
      for(int c = 0; c < 3; c++) ell[3 * i + c] = (float)(E[c] * s2);
      if(sd) sd[i] = (float)(side * dt_depthfocus_equivalent_diameter(E) / frame_step);
    }
}

/* inverse depth range for the layers: 0.5 % and 99.5 % quantiles of the
   inverse depth of the whole depth grid (so every view of the image uses
   the same layers), times 1 / depth_scale */
static inline int _df_cmp_float(const void *a, const void *b)
{
  const float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

static inline void dt_depthfocus_layer_range(const float *const grid, const size_t n, const float depth_scale,
                                             float *inv_near, float *inv_far)
{
  float *v = malloc(sizeof(float) * n);
  for(size_t i = 0; i < n; i++) v[i] = 1.0f / fmaxf(grid[i] * depth_scale, 1e-6f);
  qsort(v, n, sizeof(float), _df_cmp_float);
  *inv_far = v[(size_t)(0.005 * (n - 1))];
  *inv_near = v[(size_t)(0.995 * (n - 1))];
  free(v);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs: on; indent-mode c; remove-trailing-spaces: modified;
// clang-format on
