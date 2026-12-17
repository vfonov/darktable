/*
  depthfocus command line tool: the optics and renderer of
  src/iop/depthfocus_core.h outside darktable.

    depthfocus_cli blurmap --depth D.pfm --size W H --fpx F [lens] --out B.pfm [--ellipse E.pfm]
    depthfocus_cli solve3  --depth D.pfm --size W H --fpx F [lens] --points u1 v1 u2 v2 u3 v3
    depthfocus_cli focus   --depth D.pfm --size W H --fpx F [lens] --point u v
    depthfocus_cli render  --image IN.tif --depth D.pfm [--conf C.pfm] --fpx F [lens] [render] --out OUT.tif

  lens options:
    --focal-mm 50  --fnumber 2  --sensor-mm 35.9  --focus 3 (m; 0 or inf = infinity)
    --focus-inv X (1/m, overrides --focus; negative: focus plane meets the axis behind the camera)
    --tilt 0 --swing 0 (degrees)  --depth-scale 1  --max-tilt 15 (degrees, solve3)

  D.pfm is z-depth in metres on the depth grid (depth_infer.py). W H is the
  full image size and F its pinhole focal length in pixels. Points for
  solve3 and focus are full-image pixel coordinates.

  focus keeps tilt and swing and moves the focus plane through the point
  (the module's click-to-focus).

  blurmap writes the signed area-equivalent blur diameter in full-image
  pixels on the depth grid (negative in front of the focus plane) and,
  with --ellipse, the ellipse matrix (xx, xy, yy, px^2) as a 3-channel PFM.

  render takes linear scene-referred RGB (float32 or 16-bit TIFF); the image
  defines the full frame (W H). Render options:
    --scale 1            render at this fraction of full size (preview test)
    --layers 12  --edge-refine 0.5 (0..1)  --blades 0  --blade-rotation 0 (deg)
    --cat-eye 0 (0..1)  --highlight-boost 0  --highlight-threshold 1
    --max-blur 0.08 (fraction of the long side)
    --out-depth R.pfm (refined depth at render size)  --out-blur B.pfm (signed diameter)
    --ellipses 1 (0: circles of the same area, the v1 renderer)

  build:  cc -O2 -std=c99 -fopenmp -I src/iop tools/depthfocus/depthfocus_cli.c -ltiff -lm \
            -o tools/depthfocus/work/bin/depthfocus_cli
*/

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tiffio.h>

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

/* RGB(A) TIFF, float32 or 16-bit unsigned, to float RGBA */
static image_t read_tiff(const char *path)
{
  TIFF *t = TIFFOpen(path, "r");
  if(!t) die("cannot open", path);
  uint32_t w, h;
  uint16_t spp, bps, fmt = SAMPLEFORMAT_UINT, planar = PLANARCONFIG_CONTIG;
  TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w);
  TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
  TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &spp);
  TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bps);
  TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &fmt);
  TIFFGetFieldDefaulted(t, TIFFTAG_PLANARCONFIG, &planar);
  if(spp < 3 || planar != PLANARCONFIG_CONTIG || !((bps == 32 && fmt == SAMPLEFORMAT_IEEEFP) || bps == 16))
    die("need contiguous RGB float32 or 16-bit TIFF", path);
  image_t im = { (int)w, (int)h, 4, malloc(sizeof(float) * 4 * (size_t)w * h) };
  tdata_t line = _TIFFmalloc(TIFFScanlineSize(t));
  for(uint32_t y = 0; y < h; y++)
  {
    if(TIFFReadScanline(t, line, y, 0) < 0) die("read error", path);
    for(uint32_t x = 0; x < w; x++)
      for(int c = 0; c < 4; c++)
      {
        float v = 1.0f;
        if(c < 3)
          v = bps == 32 ? ((float *)line)[(size_t)x * spp + c] : ((uint16_t *)line)[(size_t)x * spp + c] / 65535.0f;
        im.data[4 * ((size_t)y * w + x) + c] = v;
      }
  }
  _TIFFfree(line);
  TIFFClose(t);
  return im;
}

static void write_tiff(const char *path, const image_t *im)
{
  TIFF *t = TIFFOpen(path, "w");
  if(!t) die("cannot write", path);
  TIFFSetField(t, TIFFTAG_IMAGEWIDTH, im->w);
  TIFFSetField(t, TIFFTAG_IMAGELENGTH, im->h);
  TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 3);
  TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 32);
  TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
  TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
  TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
  TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 16);
  float *line = malloc(sizeof(float) * 3 * im->w);
  for(int y = 0; y < im->h; y++)
  {
    for(int x = 0; x < im->w; x++)
      for(int c = 0; c < 3; c++) line[3 * x + c] = im->data[(size_t)im->c * ((size_t)y * im->w + x) + c];
    if(TIFFWriteScanline(t, line, y, 0) < 0) die("write error", path);
  }
  free(line);
  TIFFClose(t);
}

/* area downsampling of RGBA by a real factor */
static image_t downscale(const image_t *in, const double scale)
{
  const int w = (int)lround(in->w * scale), h = (int)lround(in->h * scale);
  image_t o = { w, h, 4, calloc((size_t)w * h * 4, sizeof(float)) };
  const double step = (double)in->w / w, stepy = (double)in->h / h;
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const double x0 = x * step, x1 = (x + 1) * step, y0 = y * stepy, y1 = (y + 1) * stepy;
      double acc[4] = { 0 }, wsum = 0.0;
      for(int yy = (int)y0; yy < (int)ceil(y1) && yy < in->h; yy++)
        for(int xx = (int)x0; xx < (int)ceil(x1) && xx < in->w; xx++)
        {
          const double wx = fmin(xx + 1, x1) - fmax(xx, x0), wy = fmin(yy + 1, y1) - fmax(yy, y0);
          if(wx <= 0 || wy <= 0) continue;
          for(int c = 0; c < 4; c++) acc[c] += wx * wy * in->data[4 * ((size_t)yy * in->w + xx) + c];
          wsum += wx * wy;
        }
      for(int c = 0; c < 4; c++) o.data[4 * ((size_t)y * w + x) + c] = (float)(acc[c] / wsum);
    }
  return o;
}

typedef struct options_t
{
  const char *depth, *out, *ellipse, *image, *conf, *out_depth, *out_blur;
  double scale, edge_refine, blade_rotation, cat_eye, highlight_boost, highlight_threshold, max_blur;
  int layers, blades, ellipses;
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
                  .max_tilt = 15, .scale = 1, .edge_refine = 0.5, .highlight_threshold = 1,
                  .max_blur = 0.08, .layers = 12, .ellipses = 1 };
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
    else if(!strcmp(a, "--image")) o.image = NEXT;
    else if(!strcmp(a, "--conf")) o.conf = NEXT;
    else if(!strcmp(a, "--out-depth")) o.out_depth = NEXT;
    else if(!strcmp(a, "--out-blur")) o.out_blur = NEXT;
    else if(!strcmp(a, "--scale")) o.scale = num(NEXT);
    else if(!strcmp(a, "--layers")) o.layers = (int)num(NEXT);
    else if(!strcmp(a, "--edge-refine")) o.edge_refine = num(NEXT);
    else if(!strcmp(a, "--blades")) o.blades = (int)num(NEXT);
    else if(!strcmp(a, "--blade-rotation")) o.blade_rotation = num(NEXT);
    else if(!strcmp(a, "--cat-eye")) o.cat_eye = num(NEXT);
    else if(!strcmp(a, "--highlight-boost")) o.highlight_boost = num(NEXT);
    else if(!strcmp(a, "--highlight-threshold")) o.highlight_threshold = num(NEXT);
    else if(!strcmp(a, "--max-blur")) o.max_blur = num(NEXT);
    else if(!strcmp(a, "--ellipses")) o.ellipses = (int)num(NEXT);
    else if(!strcmp(a, "--point"))
    {
      for(int k = 0; k < 2; k++) o.pts[k] = num(NEXT);
      o.have_pts = 1;
    }
    else if(!strcmp(a, "--points"))
    {
      for(int k = 0; k < 6; k++) o.pts[k] = num(NEXT);
      o.have_pts = 1;
    }
    else die("unknown option", a);
#undef NEXT
  }
  if(!o.depth) die("--depth is required", NULL);
  if(!o.image && (o.width <= 0 || o.height <= 0)) die("--size is required", NULL);
  if(o.fpx <= 0) die("--fpx is required", NULL);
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

static int cmd_focus(const options_t *o)
{
  if(!o->have_pts) die("--point is required", NULL);
  image_t d = read_pfm(o->depth);
  dt_depthfocus_lens_t L = make_lens(o);
  double P[3], focus_inv;
  dt_depthfocus_backproject(&L, o->pts[0], o->pts[1], sample_depth(&d, o, o->pts[0], o->pts[1]), P);
  if(dt_depthfocus_focus_through(&L, P, &focus_inv)) die("the point cannot be focused", NULL);
  L.focus_inv = focus_inv;
  if(dt_depthfocus_lens_setup(&L) != DT_DEPTHFOCUS_OK) die("focus out of range", NULL);
  print_lens(&L);
  return 0;
}

static int cmd_render(options_t *o)
{
  if(!o->image || !o->out) die("--image and --out are required", NULL);
  image_t full = read_tiff(o->image);
  o->width = full.w;
  o->height = full.h;
  image_t im = o->scale < 1.0 ? downscale(&full, o->scale) : full;
  const int w = im.w, h = im.h;
  const size_t n = (size_t)w * h;
  const float step = (float)full.w / w;   // full-image px per buffer px
  image_t grid = read_pfm(o->depth);
  if(grid.c != 1) die("depth must be single-channel", o->depth);
  const dt_depthfocus_lens_t L = make_lens(o);

  float *depth = malloc(sizeof(float) * n), *conf = NULL;
  dt_depthfocus_sample_grid(grid.data, grid.w, grid.h, full.w, full.h, 0.0f, 0.0f, step, w, h, 1, depth);
  if(o->conf)
  {
    image_t cg = read_pfm(o->conf);
    conf = malloc(sizeof(float) * n);
    dt_depthfocus_sample_grid(cg.data, cg.w, cg.h, full.w, full.h, 0.0f, 0.0f, step, w, h, 0, conf);
  }
  // refinement radius: a fraction of the long side, so it is zoom invariant
  const int radius = (int)lround(o->edge_refine * 0.004 * fmax(full.w, full.h) / step);
  dt_depthfocus_refine_depth(im.data, conf, w, h, radius, 1e-3f, depth);

  float *ell = malloc(sizeof(float) * 3 * n), *sd = malloc(sizeof(float) * n);
  dt_depthfocus_blur_map(&L, depth, (float)o->depth_scale, w, h, 0.0f, 0.0f, step, ell, sd);
  if(!o->ellipses)
    for(size_t i = 0; i < n; i++)
    {
      // circle of the same area
      const float r2 = sqrtf(fmaxf(0.0f, ell[3 * i] * ell[3 * i + 2] - ell[3 * i + 1] * ell[3 * i + 1]));
      ell[3 * i] = ell[3 * i + 2] = r2;
      ell[3 * i + 1] = 0.0f;
    }

  dt_depthfocus_render_t R = { 0 };
  R.width = w;
  R.height = h;
  R.layers = o->layers;
  dt_depthfocus_layer_range(grid.data, (size_t)grid.w * grid.h, (float)o->depth_scale, &R.inv_near, &R.inv_far);
  R.blades = o->blades;
  R.blade_rotation = (float)(o->blade_rotation * M_PI / 180.0);
  R.cat_eye = (float)o->cat_eye;
  R.frame_x0 = R.frame_y0 = 0.0f;
  R.frame_step = step;
  R.frame_cx = 0.5f * full.w;
  R.frame_cy = 0.5f * full.h;
  R.frame_half_diag = 0.5f * hypotf(full.w, full.h);
  R.highlight_boost = (float)o->highlight_boost;
  R.highlight_threshold = (float)o->highlight_threshold;
  R.max_diameter = (float)(o->max_blur * fmax(full.w, full.h) / step);
  // depth for the layers, with the depth scale applied
  for(size_t i = 0; i < n; i++) depth[i] *= (float)o->depth_scale;

  image_t out = { w, h, 4, malloc(sizeof(float) * 4 * n) };
  dt_depthfocus_render(im.data, depth, ell, &R, out.data);
  write_tiff(o->out, &out);
  if(o->out_depth)
  {
    image_t d = { w, h, 1, depth };
    write_pfm(o->out_depth, &d);
  }
  if(o->out_blur)
  {
    image_t b = { w, h, 1, sd };
    write_pfm(o->out_blur, &b);
  }
  print_lens(&L);
  printf("render %dx%d, %d layers, inverse depth %.4f..%.4f 1/m, refine radius %d px\n", w, h, R.layers,
         R.inv_far, R.inv_near, radius);
  return 0;
}

int main(int argc, char **argv)
{
  if(argc < 2) die("usage: depthfocus_cli blurmap|solve3|focus|render [options] (see the source header)", NULL);
  options_t o = parse(argc, argv);
  if(!strcmp(argv[1], "render")) return cmd_render(&o);
  if(!strcmp(argv[1], "blurmap")) return cmd_blurmap(&o);
  if(!strcmp(argv[1], "solve3")) return cmd_solve3(&o);
  if(!strcmp(argv[1], "focus")) return cmd_focus(&o);
  die("unknown command", argv[1]);
  return 2;
}
