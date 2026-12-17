/*
  depthfocus command line tool: the optics (and later the renderer) of
  src/iop/depthfocus_core.h outside darktable.

    depthfocus_cli blurmap --depth D.pfm --size W H --fpx F [lens] --out B.pfm [--ellipse E.pfm]
    depthfocus_cli solve3  --depth D.pfm --size W H --fpx F [lens] --points u1 v1 u2 v2 u3 v3

  lens options:
    --focal-mm 50  --fnumber 2  --sensor-mm 35.9  --focus 3 (m; 0 or inf = infinity)
    --focus-inv X (1/m, overrides --focus; negative: focus plane meets the axis behind the camera)
    --tilt 0 --swing 0 (degrees)  --depth-scale 1  --max-tilt 15 (degrees, solve3)

  D.pfm is z-depth in metres on the depth grid (depth_infer.py). W H is the
  full image size and F its pinhole focal length in pixels. Points for
  solve3 are full-image pixel coordinates.

  blurmap writes the signed area-equivalent blur diameter in full-image
  pixels on the depth grid (negative in front of the focus plane) and,
  with --ellipse, the ellipse matrix (xx, xy, yy, px^2) as a 3-channel PFM.

  build:  cc -O2 -std=c99 -I src/iop tools/depthfocus/depthfocus_cli.c -lm -o depthfocus_cli
*/

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "depthfocus_core.h"

typedef struct image_t
{
  int w, h, c;
  float *data;   // top row first, channels interleaved
} image_t;

static void die(const char *msg, const char *arg)
{
  fprintf(stderr, "depthfocus_cli: %s%s%s\n", msg, arg ? ": " : "", arg ? arg : "");
  exit(2);
}

/* PFM: rows bottom-to-top, little-endian if the scale is negative */
static image_t read_pfm(const char *path)
{
  FILE *f = fopen(path, "rb");
  if(!f) die("cannot open", path);
  char kind[3] = { 0 };
  int w, h;
  double scale;
  if(fscanf(f, "%2s %d %d %lf", kind, &w, &h, &scale) != 4 || fgetc(f) == EOF) die("bad PFM header", path);
  const int c = strcmp(kind, "PF") == 0 ? 3 : strcmp(kind, "Pf") == 0 ? 1 : 0;
  if(!c || w <= 0 || h <= 0) die("bad PFM header", path);
  if(scale > 0) die("big-endian PFM not supported", path);
  image_t im = { w, h, c, malloc(sizeof(float) * (size_t)w * h * c) };
  for(int y = h - 1; y >= 0; y--)
    if(fread(im.data + (size_t)y * w * c, sizeof(float), (size_t)w * c, f) != (size_t)w * c)
      die("short PFM", path);
  fclose(f);
  return im;
}

static void write_pfm(const char *path, const image_t *im)
{
  FILE *f = fopen(path, "wb");
  if(!f) die("cannot write", path);
  fprintf(f, "%s\n%d %d\n-1.0\n", im->c == 3 ? "PF" : "Pf", im->w, im->h);
  for(int y = im->h - 1; y >= 0; y--)
    fwrite(im->data + (size_t)y * im->w * im->c, sizeof(float), (size_t)im->w * im->c, f);
  fclose(f);
}

typedef struct options_t
{
  const char *depth, *out, *ellipse;
  double width, height, fpx;
  double focal_mm, fnumber, sensor_mm, focus, focus_inv, tilt, swing, depth_scale, max_tilt;
  int have_focus_inv;
  double pts[6];
  int have_pts;
} options_t;

static double num(const char *s)
{
  if(!strcmp(s, "inf")) return INFINITY;
  char *end;
  errno = 0;
  const double v = strtod(s, &end);
  if(errno || *end) die("not a number", s);
  return v;
}

static options_t parse(int argc, char **argv)
{
  options_t o = { .focal_mm = 50, .fnumber = 2, .sensor_mm = 35.9, .focus = 3, .depth_scale = 1,
                  .max_tilt = 15 };
  for(int i = 2; i < argc; i++)
  {
    const char *a = argv[i];
#define NEXT (i + 1 < argc ? argv[++i] : (die("missing value for", a), ""))
    if(!strcmp(a, "--depth")) o.depth = NEXT;
    else if(!strcmp(a, "--out")) o.out = NEXT;
    else if(!strcmp(a, "--ellipse")) o.ellipse = NEXT;
    else if(!strcmp(a, "--size")) { o.width = num(NEXT); o.height = num(NEXT); }
    else if(!strcmp(a, "--fpx")) o.fpx = num(NEXT);
    else if(!strcmp(a, "--focal-mm")) o.focal_mm = num(NEXT);
    else if(!strcmp(a, "--fnumber")) o.fnumber = num(NEXT);
    else if(!strcmp(a, "--sensor-mm")) o.sensor_mm = num(NEXT);
    else if(!strcmp(a, "--focus")) o.focus = num(NEXT);
    else if(!strcmp(a, "--focus-inv")) { o.focus_inv = num(NEXT); o.have_focus_inv = 1; }
    else if(!strcmp(a, "--tilt")) o.tilt = num(NEXT);
    else if(!strcmp(a, "--swing")) o.swing = num(NEXT);
    else if(!strcmp(a, "--depth-scale")) o.depth_scale = num(NEXT);
    else if(!strcmp(a, "--max-tilt")) o.max_tilt = num(NEXT);
    else if(!strcmp(a, "--points"))
    {
      for(int k = 0; k < 6; k++) o.pts[k] = num(NEXT);
      o.have_pts = 1;
    }
    else die("unknown option", a);
#undef NEXT
  }
  if(!o.depth) die("--depth is required", NULL);
  if(o.width <= 0 || o.height <= 0 || o.fpx <= 0) die("--size and --fpx are required", NULL);
  return o;
}

static dt_depthfocus_lens_t make_lens(const options_t *o)
{
  dt_depthfocus_lens_t L = { 0 };
  L.f = o->focal_mm * 1e-3;
  L.N = o->fnumber;
  L.sensor_w = o->sensor_mm * 1e-3;
  L.width_px = o->width;
  L.height_px = o->height;
  L.f_px = o->fpx;
  L.focus_inv = o->have_focus_inv ? o->focus_inv : (o->focus > 0 && isfinite(o->focus)) ? 1.0 / o->focus : 0.0;
  L.tilt = o->tilt * M_PI / 180.0;
  L.swing = o->swing * M_PI / 180.0;
  if(dt_depthfocus_lens_setup(&L) != DT_DEPTHFOCUS_OK) die("focus distance too close for this lens", NULL);
  return L;
}

/* bilinear depth lookup at full-image pixel (u, v) */
static double sample_depth(const image_t *d, const options_t *o, const double u, const double v)
{
  const double x = u * d->w / o->width - 0.5, y = v * d->h / o->height - 0.5;
  const int x0 = (int)floor(x), y0 = (int)floor(y);
  const double fx = x - x0, fy = y - y0;
  double acc = 0.0;
  for(int j = 0; j < 2; j++)
    for(int i = 0; i < 2; i++)
    {
      const int xi = x0 + i < 0 ? 0 : x0 + i >= d->w ? d->w - 1 : x0 + i;
      const int yj = y0 + j < 0 ? 0 : y0 + j >= d->h ? d->h - 1 : y0 + j;
      acc += (i ? fx : 1 - fx) * (j ? fy : 1 - fy) * d->data[(size_t)yj * d->w + xi];
    }
  return acc * o->depth_scale;
}

static void print_lens(const dt_depthfocus_lens_t *L)
{
  printf("focus %.4g m (1/s_f %.5f), tilt %.3f deg, swing %.3f deg, hinge J %.4g m, "
         "focus plane vs sensor %.2f deg\n",
         L->focus, L->focus_inv, L->tilt * 180 / M_PI, L->swing * 180 / M_PI, L->hinge,
         L->plane_angle * 180 / M_PI);
}

static int cmd_blurmap(const options_t *o)
{
  if(!o->out) die("--out is required", NULL);
  image_t d = read_pfm(o->depth);
  if(d.c != 1) die("depth must be single-channel", o->depth);
  const dt_depthfocus_lens_t L = make_lens(o);
  image_t b = { d.w, d.h, 1, malloc(sizeof(float) * (size_t)d.w * d.h) };
  image_t e = { d.w, d.h, 3, o->ellipse ? malloc(sizeof(float) * 3 * (size_t)d.w * d.h) : NULL };
  for(int y = 0; y < d.h; y++)
    for(int x = 0; x < d.w; x++)
    {
      const size_t k = (size_t)y * d.w + x;
      // depth grid pixel centre in full-image pixels
      const double u = (x + 0.5) * o->width / d.w, v = (y + 0.5) * o->height / d.h;
      double P[3], E[3];
      dt_depthfocus_backproject(&L, u, v, d.data[k] * o->depth_scale, P);
      const int side = dt_depthfocus_blur(&L, P, E, NULL);
      b.data[k] = (float)(side * dt_depthfocus_equivalent_diameter(E));
      if(e.data)
        for(int c = 0; c < 3; c++) e.data[3 * k + c] = (float)E[c];
    }
  write_pfm(o->out, &b);
  if(e.data) write_pfm(o->ellipse, &e);
  print_lens(&L);
  return 0;
}

static int cmd_solve3(const options_t *o)
{
  if(!o->have_pts) die("--points is required", NULL);
  image_t d = read_pfm(o->depth);
  dt_depthfocus_lens_t L = make_lens(o);
  double P[3][3];
  for(int k = 0; k < 3; k++)
    dt_depthfocus_backproject(&L, o->pts[2 * k], o->pts[2 * k + 1],
                              sample_depth(&d, o, o->pts[2 * k], o->pts[2 * k + 1]), P[k]);
  static const char *names[] = { "ok", "degenerate (collinear points or plane through the lens)",
                                 "no lens orientation focuses this plane",
                                 "solution exceeds the tilt/swing limit", "focus too close" };
  const dt_depthfocus_status_t st = dt_depthfocus_solve_3points(&L, P[0], P[1], P[2], o->max_tilt * M_PI / 180.0);
  printf("status: %s\n", names[st]);
  if(st != DT_DEPTHFOCUS_OK) return 1;
  print_lens(&L);
  for(int k = 0; k < 3; k++)
  {
    double E[3];
    dt_depthfocus_blur(&L, P[k], E, NULL);
    printf("point %d (%.0f, %.0f) at %.3f m: blur %.2e px\n", k + 1, o->pts[2 * k], o->pts[2 * k + 1], P[k][2],
           dt_depthfocus_equivalent_diameter(E));
  }
  return 0;
}

int main(int argc, char **argv)
{
  if(argc < 2) die("usage: depthfocus_cli blurmap|solve3 [options] (see the source header)", NULL);
  const options_t o = parse(argc, argv);
  if(!strcmp(argv[1], "blurmap")) return cmd_blurmap(&o);
  if(!strcmp(argv[1], "solve3")) return cmd_solve3(&o);
  die("unknown command", argv[1]);
  return 2;
}
