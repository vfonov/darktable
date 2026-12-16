/*
 * c2g_cli: standalone driver for src/iop/c2g_core.h.
 *
 *   c2g_cli --method none|luminance|... [options] in.tif out.tif
 *
 * Input: 8/16-bit integer TIFF (assumed sRGB-encoded) or 32-bit float TIFF
 * (assumed linear), 1-4 samples per pixel; primaries are linear sRGB/Rec.709.
 * Output: 32-bit float linear RGB TIFF, or 16-bit sRGB-encoded with --out16.
 *
 * Copyright (C) 2026 darktable developers. GPL-3.0-or-later.
 */
#include "c2g_core.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tiffio.h>

typedef enum { XFER_AUTO, XFER_LINEAR, XFER_SRGB } transfer_t;

typedef struct image_t
{
  int width, height;
  float *rgb; /* 3 floats per pixel, linear */
} image_t;

static void die(const char *msg, const char *arg)
{
  fprintf(stderr, "c2g_cli: %s%s%s\n", msg, arg ? ": " : "", arg ? arg : "");
  exit(2);
}

static int read_tiff(const char *path, transfer_t xfer, image_t *img)
{
  TIFF *tif = TIFFOpen(path, "r");
  if(!tif) return -1;
  uint32_t w = 0, h = 0;
  uint16_t spp = 1, bps = 8, fmt = SAMPLEFORMAT_UINT, planar = PLANARCONFIG_CONTIG;
  TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
  TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
  TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
  TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps);
  TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
  TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar);
  if(planar != PLANARCONFIG_CONTIG || spp < 1 || spp > 4) { TIFFClose(tif); return -2; }
  const int is_float = (fmt == SAMPLEFORMAT_IEEEFP && bps == 32);
  if(!is_float && bps != 8 && bps != 16) { TIFFClose(tif); return -3; }
  const int srgb = xfer == XFER_SRGB || (xfer == XFER_AUTO && !is_float);

  img->width = (int)w;
  img->height = (int)h;
  img->rgb = malloc(sizeof(float) * 3 * (size_t)w * h);
  void *line = _TIFFmalloc(TIFFScanlineSize(tif));
  for(uint32_t y = 0; y < h; y++)
  {
    if(TIFFReadScanline(tif, line, y, 0) < 0) { _TIFFfree(line); TIFFClose(tif); return -4; }
    for(uint32_t x = 0; x < w; x++)
    {
      float px[4];
      for(int c = 0; c < spp; c++)
      {
        const size_t i = (size_t)x * spp + c;
        if(is_float) px[c] = ((float *)line)[i];
        else if(bps == 16) px[c] = ((uint16_t *)line)[i] / 65535.0f;
        else px[c] = ((uint8_t *)line)[i] / 255.0f;
      }
      float *o = img->rgb + 3 * ((size_t)y * w + x);
      for(int c = 0; c < 3; c++)
      {
        const float v = spp >= 3 ? px[c] : px[0]; /* gray (+alpha) -> replicate */
        o[c] = srgb ? c2g_srgb_eotf(v) : v;
      }
    }
  }
  _TIFFfree(line);
  TIFFClose(tif);
  return 0;
}

static int write_tiff(const char *path, const image_t *img, int out16)
{
  TIFF *tif = TIFFOpen(path, "w");
  if(!tif) return -1;
  const int w = img->width, h = img->height;
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, out16 ? 16 : 32);
  TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, out16 ? SAMPLEFORMAT_UINT : SAMPLEFORMAT_IEEEFP);
  TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
  TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 16);
  TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_NONE);
  void *line = _TIFFmalloc((tmsize_t)w * 3 * (out16 ? 2 : 4));
  for(int y = 0; y < h; y++)
  {
    const float *in = img->rgb + 3 * (size_t)y * w;
    for(int i = 0; i < 3 * w; i++)
    {
      if(out16)
      {
        float v = c2g_srgb_oetf(in[i]);
        v = v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
        ((uint16_t *)line)[i] = (uint16_t)(v * 65535.0f + 0.5f);
      }
      else
        ((float *)line)[i] = in[i];
    }
    if(TIFFWriteScanline(tif, line, y, 0) < 0) { _TIFFfree(line); TIFFClose(tif); return -2; }
  }
  _TIFFfree(line);
  TIFFClose(tif);
  return 0;
}

static double now_ms(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

/* darktable's linear Rec.2020 working profile: Rec.2020 primaries, D65 white,
 * Bradford-adapted to the D50 PCS (as LittleCMS builds it) */
static const float rec2020_to_xyz_d50[3][3] = { { 0.6734241f, 0.1656411f, 0.1251286f },
                                                { 0.2790177f, 0.6753402f, 0.0456377f },
                                                { -0.0019300f, 0.0299784f, 0.7973330f } };

static void usage(void)
{
  fprintf(stderr,
          "usage: c2g_cli --method none|luminance|global|gcs|poly|stress|gradient|stread [options] in.tif out.tif\n"
          "  global (= rtcpd): Lu/Xu/Jia real-time bimodal energy; gcs: GcsDecolor2\n"
          "  poly: 9-term polynomial model as in OpenCV cv::decolor (min-max normalised)\n"
          "  --strength S         blend luminance (0) -> method (1), default 1\n"
          "  --encoding E         linear|perceptual, default perceptual\n"
          "  --input-transfer T   auto|linear|srgb (auto: float=linear, int=srgb)\n"
          "  --rgb-space S        srgb|rec2020: primaries of the input (rec2020 = darktable's\n"
          "                       linear Rec.2020 working profile, D50 PCS), default srgb\n"
          "  --pair-threshold T   drop estimation pairs with RGB distance < T\n"
          "                       (default 0 for global, 0.07 for gcs)\n"
          "  --scale S            input is the full image downscaled by S (radius/sigma scale)\n"
          "  --origin X0,Y0       full-image coordinates of the input's top-left pixel\n"
          "  stress: --radius R (300, full-res px) --samples N (4) --iterations N (10)\n"
          "          --enhance-shadows; GEGL works on linear data: use --encoding linear\n"
          "  gradient (Farup 2018 anisotropic diffusion of the colour gradient):\n"
          "          --grad-strength S (1) --sigma S (2, full-res px) --grad-radius R (100, full-res px)\n"
          "          --steps N (4) --metric lab|din99 (din99) --magnitude eq2|eq3 (eq2)\n"
          "          --diffusion aniso|iso --kappa K (1e4) --dform code|paper (code)\n"
          "          --solver implicit|steady|explicit --max-iter N (200) --tol T (1e-5) --dt T (0.25)\n"
          "  stread (STRESS-AD: STRESS envelopes by constrained anisotropic diffusion):\n"
          "          --radius R (300, full-res px: T = R^2/2) --attachment A (0.125 = lambda T)\n"
          "          --steps N (4) --kappa K (1e4) --sigma S (0, full-res px) --diffusion aniso|iso\n"
          "          --enhance-shadows --init bounds|image (bounds: E_max = 1, E_min = 0)\n"
          "          --solver implicit|explicit; explicit (paper scheme, buffer px): --nit N (500)\n"
          "          --dt T (0.25) --lambda L (0.001); --dump-envelopes F (raw float32, 6 planes:\n"
          "          E_max R,G,B then E_min R,G,B)\n"
          "  --out16              write 16-bit sRGB-encoded instead of float linear\n"
          "  --time               print time_ms=<processing time>\n");
}

int main(int argc, char **argv)
{
  const char *method = NULL, *in_path = NULL, *out_path = NULL;
  float strength = 1.0f;
  int encoding = 1, out16 = 0, show_time = 0;
  transfer_t xfer = XFER_AUTO;
  float pair_threshold = -1.0f; /* < 0: variant default */
  float scale = 1.0f, x0 = 0.0f, y0 = 0.0f;
  const float(*M)[3] = c2g_srgb_to_xyz_d65;
  c2g_stress_params_t sp;
  c2g_stress_params_init(&sp);
  c2g_gradient_params_t gp;
  c2g_gradient_params_init(&gp, c2g_srgb_to_xyz_d65);
  c2g_stread_params_t tp;
  c2g_stread_params_init(&tp);
  int sigma_set = 0;
  const char *dump_env = NULL;

  for(int i = 1; i < argc; i++)
  {
    const char *a = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (die("missing value for", a), (char *)NULL))
    if(!strcmp(a, "--method")) method = NEXT();
    else if(!strcmp(a, "--strength")) strength = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--encoding"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "linear")) encoding = 0;
      else if(!strcmp(v, "perceptual")) encoding = 1;
      else die("unknown encoding", v);
    }
    else if(!strcmp(a, "--input-transfer"))
    {
      const char *v = NEXT();
      xfer = !strcmp(v, "linear") ? XFER_LINEAR : !strcmp(v, "srgb") ? XFER_SRGB : XFER_AUTO;
    }
    else if(!strcmp(a, "--rgb-space"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "srgb")) M = c2g_srgb_to_xyz_d65;
      else if(!strcmp(v, "rec2020")) M = rec2020_to_xyz_d50;
      else die("unknown rgb space", v);
    }
    else if(!strcmp(a, "--pair-threshold")) pair_threshold = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--scale")) scale = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--origin"))
    {
      const char *v = NEXT();
      if(sscanf(v, "%f,%f", &x0, &y0) != 2) die("--origin expects x0,y0", v);
    }
    else if(!strcmp(a, "--radius")) sp.radius = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--samples")) sp.samples = atoi(NEXT());
    else if(!strcmp(a, "--iterations")) sp.iterations = atoi(NEXT());
    else if(!strcmp(a, "--enhance-shadows")) sp.enhance_shadows = 1;
    else if(!strcmp(a, "--grad-strength")) gp.strength = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--sigma")) gp.sigma = strtof(NEXT(), NULL), sigma_set = 1;
    else if(!strcmp(a, "--attachment")) tp.attachment = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--nit")) tp.nit = atoi(NEXT());
    else if(!strcmp(a, "--lambda")) tp.lambda = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--dump-envelopes")) dump_env = NEXT();
    else if(!strcmp(a, "--init"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "bounds")) tp.init = C2G_STREAD_INIT_BOUNDS;
      else if(!strcmp(v, "image")) tp.init = C2G_STREAD_INIT_IMAGE;
      else die("unknown init", v);
    }
    else if(!strcmp(a, "--grad-radius")) gp.radius = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--steps")) gp.steps = atoi(NEXT());
    else if(!strcmp(a, "--metric"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "lab")) gp.metric = C2G_METRIC_LAB;
      else if(!strcmp(v, "din99")) gp.metric = C2G_METRIC_DIN99;
      else die("unknown metric", v);
    }
    else if(!strcmp(a, "--magnitude"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "eq2")) gp.magnitude = 0;
      else if(!strcmp(v, "eq3")) gp.magnitude = 1;
      else die("unknown magnitude", v);
    }
    else if(!strcmp(a, "--diffusion"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "aniso")) gp.diffusion = 0;
      else if(!strcmp(v, "iso")) gp.diffusion = 1;
      else die("unknown diffusion", v);
    }
    else if(!strcmp(a, "--kappa")) gp.kappa = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--dform"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "code")) gp.dform = 0;
      else if(!strcmp(v, "paper")) gp.dform = 1;
      else die("unknown dform", v);
    }
    else if(!strcmp(a, "--solver"))
    {
      const char *v = NEXT();
      if(!strcmp(v, "implicit")) gp.solver = C2G_SOLVER_IMPLICIT;
      else if(!strcmp(v, "steady")) gp.solver = C2G_SOLVER_STEADY;
      else if(!strcmp(v, "explicit")) gp.solver = C2G_SOLVER_EXPLICIT;
      else die("unknown solver", v);
    }
    else if(!strcmp(a, "--max-iter")) gp.max_iter = atoi(NEXT());
    else if(!strcmp(a, "--tol")) gp.tol = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--dt")) gp.dt = strtof(NEXT(), NULL);
    else if(!strcmp(a, "--out16")) out16 = 1;
    else if(!strcmp(a, "--time")) show_time = 1;
    else if(!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(); return 0; }
    else if(a[0] == '-' && a[1] == '-') die("unknown option", a);
    else if(!in_path) in_path = a;
    else if(!out_path) out_path = a;
    else die("too many arguments", a);
#undef NEXT
  }
  if(!method || !in_path || !out_path) { usage(); return 2; }

  image_t img = { 0 };
  if(read_tiff(in_path, xfer, &img)) die("cannot read TIFF", in_path);
  const size_t npix = (size_t)img.width * img.height;
  c2g_colorspace_t cs;
  c2g_colorspace_init(&cs, M);
  c2g_colorspace_init(&gp.cs, M);

  float *Y = malloc(sizeof(float) * npix);
  float *gray = malloc(sizeof(float) * npix);
  const double t0 = now_ms();
  c2g_luminance_buf(&cs, img.rgb, 3, npix, Y);

  if(!strcmp(method, "none"))
  {
    /* pass-through: I/O check only */
  }
  else if(!strcmp(method, "luminance"))
  {
    memcpy(gray, Y, sizeof(float) * npix);
    c2g_output_gray(img.rgb, 3, npix, gray, Y, strength);
  }
  else if(!strcmp(method, "global") || !strcmp(method, "rtcpd") || !strcmp(method, "gcs"))
  {
    c2g_global_params_t gp;
    c2g_global_params_init(&gp, !strcmp(method, "gcs") ? C2G_VARIANT_GCS : C2G_VARIANT_RTCPD, encoding,
                           M);
    gp.stride = 3;
    if(pair_threshold >= 0.0f) gp.pair_threshold = pair_threshold;
    c2g_global_estimate(img.rgb, img.width, img.height, &gp);
    c2g_global_apply(img.rgb, gray, npix, &gp);
    c2g_output_gray(img.rgb, 3, npix, gray, Y, strength);
    printf("weights=%.6f,%.6f,%.6f objective=%.9g npairs=%d\n", gp.weights[0], gp.weights[1], gp.weights[2],
           gp.objective, gp.npairs);
  }
  else if(!strcmp(method, "poly"))
  {
    c2g_poly_params_t pp;
    c2g_poly_params_init(&pp, encoding, M);
    pp.stride = 3;
    c2g_poly_estimate(img.rgb, img.width, img.height, &pp);
    c2g_poly_apply(img.rgb, gray, npix, &pp, 1);
    c2g_output_gray(img.rgb, 3, npix, gray, Y, strength);
    printf("poly_weights=");
    for(int t = 0; t < C2G_POLY_NTERMS; t++) printf("%s%.6g", t ? "," : "", pp.weights[t]);
    printf(" iterations=%d\n", pp.iterations);
  }
  else if(!strcmp(method, "stress"))
  {
    sp.encoding = encoding;
    sp.stride = 3;
    const c2g_roi_t roi = { img.width, img.height, x0, y0, scale };
    c2g_stress(img.rgb, gray, roi, &sp);
    c2g_output_gray(img.rgb, 3, npix, gray, Y, strength);
  }
  else if(!strcmp(method, "gradient"))
  {
    gp.stride = 3;
    const c2g_roi_t roi = { img.width, img.height, x0, y0, scale };
    if(c2g_gradient(img.rgb, gray, roi, &gp)) die("out of memory", method);
    c2g_output_gray(img.rgb, 3, npix, gray, Y, strength);
    printf("pcg_iterations=%d residual=%.3g\n", gp.iterations, gp.residual);
  }
  else if(!strcmp(method, "stread"))
  {
    if(gp.solver == C2G_SOLVER_STEADY) die("stread has no steady solver", "--solver steady");
    tp.radius = sp.radius;
    tp.enhance_shadows = sp.enhance_shadows;
    tp.encoding = encoding;
    tp.steps = gp.steps;
    tp.kappa = gp.kappa;
    tp.diffusion = gp.diffusion;
    tp.max_iter = gp.max_iter;
    tp.tol = gp.tol;
    tp.dt = gp.dt;
    if(sigma_set) tp.sigma = gp.sigma;
    tp.solver = gp.solver == C2G_SOLVER_EXPLICIT ? C2G_STREAD_EXPLICIT : C2G_STREAD_IMPLICIT;
    tp.stride = 3;
    float *env = dump_env ? malloc(sizeof(float) * 6 * npix) : NULL;
    const c2g_roi_t roi = { img.width, img.height, x0, y0, scale };
    if(c2g_stread(img.rgb, gray, roi, &tp, env)) die("out of memory", method);
    c2g_output_gray(img.rgb, 3, npix, gray, Y, strength);
    printf("pcg_iterations=%d residual=%.3g\n", tp.iterations, tp.residual);
    if(env)
    {
      FILE *f = fopen(dump_env, "wb");
      if(!f || fwrite(env, sizeof(float), 6 * npix, f) != 6 * npix) die("cannot write", dump_env);
      fclose(f);
      free(env);
    }
  }
  else
    die("unknown method", method);

  const double t1 = now_ms();
  if(show_time) printf("time_ms=%.3f\n", t1 - t0);
  if(write_tiff(out_path, &img, out16)) die("cannot write TIFF", out_path);
  free(gray);
  free(Y);
  free(img.rgb);
  return 0;
}
