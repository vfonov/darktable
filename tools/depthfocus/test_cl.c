/*
  depthfocus OpenCL test: runs the renderer's layer blur on the CPU
  (src/iop/depthfocus_core.h) and through data/kernels/depthfocus.cl with
  the host code of src/iop/depthfocus_cl.h, on any OpenCL platform, and
  compares the results.

    test_cl --image IN.tif --depth D.pfm [--scale 0.256] [--platform nvidia]
            [--kernels data/kernels] [--mode blur|render] [--alpha full|partial] [--repeat 3]
            [--out-diff D.pfm]
            [lens and render options of depthfocus_cli]

  IN.tif is linear RGB (any TIFF depthfocus_cli reads), D.pfm the z-depth
  grid. --mode render compares the whole renderer (dt_depthfocus_render()
  against dt_depthfocus_cl_render()); --mode blur, the default, one layer
  blur. The layer is the whole image (--alpha full) or a soft depth band
  around the focus distance (partial), premultiplied; the ellipses are those
  of depthfocus_cli render, clamped as dt_depthfocus_render() clamps them.
  Prints the difference (max and mean, relative to the largest output
  value) and both timings.

  build (from the top of the source tree):
    cc -O2 -std=gnu99 -fopenmp -I src/iop -I tools/depthfocus tools/depthfocus/test_cl.c \
       -ltiff -lOpenCL -lm -o tools/depthfocus/work/bin/test_cl
*/

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <ctype.h>
#include <omp.h>

#define main depthfocus_cli_main
#include "depthfocus_cli.c"
#undef main

#include "depthfocus_cl.h"

typedef struct cl_env_t
{
  cl_context ctx;
  cl_command_queue q;
  cl_kernel k[DT_DEPTHFOCUS_CL_COUNT];
} cl_env_t;

static void *_alloc(void *c, size_t bytes)
{
  cl_int err;
  cl_mem m = clCreateBuffer(((cl_env_t *)c)->ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
  return err == CL_SUCCESS ? m : NULL;
}

static void _release(void *c, void *mem)
{
  (void)c;
  clReleaseMemObject(mem);
}

static int _write(void *c, void *mem, const void *host, size_t bytes)
{
  return clEnqueueWriteBuffer(((cl_env_t *)c)->q, mem, CL_TRUE, 0, bytes, host, 0, NULL, NULL);
}

static int _read(void *c, void *mem, void *host, size_t bytes)
{
  return clEnqueueReadBuffer(((cl_env_t *)c)->q, mem, CL_TRUE, 0, bytes, host, 0, NULL, NULL);
}

static int _run(void *c, int kernel, size_t gx, size_t gy, const size_t *local, int nargs,
                const dt_depthfocus_cl_arg_t *args)
{
  cl_env_t *e = c;
  for(int i = 0; i < nargs; i++)
  {
    const cl_int err = clSetKernelArg(e->k[kernel], i, args[i].size, args[i].ptr);
    if(err != CL_SUCCESS)
    {
      fprintf(stderr, "test_cl: argument %d of %s: %d\n", i, dt_depthfocus_cl_kernel_names[kernel], err);
      return err;
    }
  }
  size_t g[2] = { gx, gy };
  if(!local)
  {
    // round up to 16 x 16 for 2D, 256 for 1D; the kernels check bounds
    const size_t lx = gy > 1 ? 16 : 256, ly = gy > 1 ? 16 : 1;
    g[0] = (gx + lx - 1) / lx * lx;
    g[1] = (gy + ly - 1) / ly * ly;
  }
  const cl_int err = clEnqueueNDRangeKernel(e->q, e->k[kernel], 2, NULL, g, local, 0, NULL, NULL);
  if(err != CL_SUCCESS) fprintf(stderr, "test_cl: %s: %d\n", dt_depthfocus_cl_kernel_names[kernel], err);
  return err;
}

static char *_slurp(const char *path)
{
  FILE *f = fopen(path, "rb");
  if(!f) die("cannot open", path);
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *s = malloc(n + 1);
  if(fread(s, 1, n, f) != (size_t)n) die("cannot read", path);
  s[n] = 0;
  fclose(f);
  return s;
}

static void _cl_init(cl_env_t *e, const char *want, const char *kdir)
{
  cl_platform_id plats[8];
  cl_uint np = 0;
  clGetPlatformIDs(8, plats, &np);
  cl_platform_id plat = NULL;
  char name[256];
  for(cl_uint i = 0; i < np && !plat; i++)
  {
    clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(name), name, NULL);
    char lower[256];
    for(int c = 0; c < 256; c++) lower[c] = (char)tolower((unsigned char)name[c]);
    if(!want || strstr(lower, want)) plat = plats[i];
  }
  if(!plat) die("no OpenCL platform matches", want);
  cl_device_id dev;
  if(clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, NULL) != CL_SUCCESS) die("no device on", name);
  char dname[256];
  clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
  printf("platform %s, device %s\n", name, dname);
  cl_int err;
  e->ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
  e->q = clCreateCommandQueue(e->ctx, dev, 0, &err);
  char path[1024];
  snprintf(path, sizeof(path), "%s/depthfocus.cl", kdir);
  char *src = _slurp(path);
  cl_program prog = clCreateProgramWithSource(e->ctx, 1, (const char **)&src, NULL, &err);
  char opts[1100];
  snprintf(opts, sizeof(opts), "-w -I%s", kdir);
  err = clBuildProgram(prog, 1, &dev, opts, NULL, NULL);
  if(err != CL_SUCCESS)
  {
    size_t len = 0;
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &len);
    char *log = malloc(len + 1);
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log, NULL);
    log[len] = 0;
    fprintf(stderr, "%s\n", log);
    die("build failed", path);
  }
  for(int k = 0; k < DT_DEPTHFOCUS_CL_COUNT; k++)
  {
    e->k[k] = clCreateKernel(prog, dt_depthfocus_cl_kernel_names[k], &err);
    if(err != CL_SUCCESS) die("no kernel", dt_depthfocus_cl_kernel_names[k]);
  }
  free(src);
}

static void _report(const float *cpu, const float *gpu, const int w, const int h, const char *what,
                    const dt_depthfocus_render_t *Rp, const char *out_diff)
{
  const size_t n = (size_t)w * h;
  const dt_depthfocus_render_t R = *Rp;
  const char *alpha = what;
  double maxv = 0.0, maxd = 0.0, sumd = 0.0;
  size_t imax = 0, over = 0;
  for(size_t i = 0; i < 4 * n; i++) maxv = fmax(maxv, fabs(cpu[i]));
  for(size_t i = 0; i < 4 * n; i++)
  {
    const double d = fabs((double)cpu[i] - gpu[i]);
    sumd += d;
    if(d > maxd) { maxd = d; imax = i; }
    if(d > 1e-3 * maxv) over++;
  }
  printf("%dx%d, %s, blades %d, cat eye %.2f: max diff %.3g (%.3g of max %.3g) at (%zu, %zu) c%zu "
         "cpu %.4g gpu %.4g; mean %.3g; values off by > 1e-3 of max: %zu of %zu\n",
         w, h, alpha, R.blades, R.cat_eye, maxd, maxd / maxv, maxv, (imax / 4) % w, (imax / 4) / w, imax % 4,
         cpu[imax], gpu[imax], sumd / (4.0 * n), over, 4 * n);
  if(out_diff)
  {
    // largest channel difference per pixel
    image_t d = { w, h, 1, malloc(sizeof(float) * n) };
    for(size_t i = 0; i < n; i++)
    {
      float m = 0.0f;
      for(int c = 0; c < 4; c++) m = fmaxf(m, fabsf(cpu[4 * i + c] - gpu[4 * i + c]));
      d.data[i] = m;
    }
    write_pfm(out_diff, &d);
  }
}

int main(int argc, char **argv)
{
  // own options first, the rest go to the depthfocus_cli parser
  const char *platform = NULL, *kdir = "data/kernels", *alpha = "full", *out_diff = NULL, *mode = "blur";
  int repeat = 3;
  char **rest = malloc(sizeof(char *) * (argc + 2));
  int nrest = 0;
  rest[nrest++] = argv[0];
  rest[nrest++] = "render";
  for(int i = 1; i < argc; i++)
  {
    if(!strcmp(argv[i], "--platform") && i + 1 < argc) platform = argv[++i];
    else if(!strcmp(argv[i], "--kernels") && i + 1 < argc) kdir = argv[++i];
    else if(!strcmp(argv[i], "--alpha") && i + 1 < argc) alpha = argv[++i];
    else if(!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else if(!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
    else if(!strcmp(argv[i], "--out-diff") && i + 1 < argc) out_diff = argv[++i];
    else rest[nrest++] = argv[i];
  }
  options_t o = parse(nrest, rest);
  if(!o.image || !o.depth) die("--image and --depth are required", NULL);

  image_t full = read_tiff(o.image);
  o.width = full.w;
  o.height = full.h;
  image_t im = o.scale < 1.0 ? downscale(&full, o.scale) : full;
  const int w = im.w, h = im.h;
  const size_t n = (size_t)w * h;
  const float step = (float)full.w / w;
  image_t grid = read_pfm(o.depth);
  const dt_depthfocus_lens_t L = make_lens(&o);

  float *depth = malloc(sizeof(float) * n), *ell = malloc(sizeof(float) * 3 * n), *sd = malloc(sizeof(float) * n);
  dt_depthfocus_sample_grid(grid.data, grid.w, grid.h, full.w, full.h, 0.0f, 0.0f, step, w, h, 1, depth);
  dt_depthfocus_blur_map(&L, depth, (float)o.depth_scale, w, h, 0.0f, 0.0f, step, ell, sd);

  dt_depthfocus_render_t R = { 0 };
  R.width = w;
  R.height = h;
  R.blades = o.blades;
  R.blade_rotation = (float)(o.blade_rotation * M_PI / 180.0);
  R.cat_eye = (float)o.cat_eye;
  R.frame_step = step;
  R.frame_cx = 0.5f * full.w;
  R.frame_cy = 0.5f * full.h;
  R.frame_half_diag = 0.5f * hypotf(full.w, full.h);
  R.max_diameter = (float)(o.max_blur * fmax(full.w, full.h) / step);

  if(!strcmp(mode, "render"))
  {
    // the whole renderer: dt_depthfocus_render() against dt_depthfocus_cl_render()
    R.layers = o.layers;
    dt_depthfocus_layer_range(grid.data, (size_t)grid.w * grid.h, (float)o.depth_scale, &R.inv_near, &R.inv_far);
    R.highlight_boost = (float)o.highlight_boost;
    R.highlight_threshold = (float)o.highlight_threshold;
    for(size_t i = 0; i < n; i++) depth[i] *= (float)o.depth_scale;
    float *cpu = malloc(sizeof(float) * 4 * n), *gpu = malloc(sizeof(float) * 4 * n);
    float *ell4 = malloc(sizeof(float) * 4 * n);
    for(size_t i = 0; i < n; i++)
    {
      for(int c = 0; c < 3; c++) ell4[4 * i + c] = ell[3 * i + c];
      ell4[4 * i + 3] = 0.0f;
    }
    double tcpu = 1e30, tgpu = 1e30;
    for(int r = 0; r < repeat; r++)
    {
      const double t0 = omp_get_wtime();
      dt_depthfocus_render(im.data, depth, ell, &R, cpu);
      tcpu = fmin(tcpu, omp_get_wtime() - t0);
    }
    cl_env_t e;
    _cl_init(&e, platform, kdir);
    const dt_depthfocus_cl_backend_t B = { &e, _alloc, _release, _write, _read, _run };
    void *din = _alloc(&e, sizeof(float) * 4 * n), *ddepth = _alloc(&e, sizeof(float) * n);
    void *dell = _alloc(&e, sizeof(float) * 4 * n), *dout = _alloc(&e, sizeof(float) * 4 * n);
    _write(&e, din, im.data, sizeof(float) * 4 * n);
    _write(&e, ddepth, depth, sizeof(float) * n);
    for(int r = 0; r < repeat; r++)
    {
      _write(&e, dell, ell4, sizeof(float) * 4 * n);
      clFinish(e.q);
      const double t0 = omp_get_wtime();
      const int err = dt_depthfocus_cl_render(&B, din, ddepth, dell, &R, dout, w, h, 0, 0);
      clFinish(e.q);
      tgpu = fmin(tgpu, omp_get_wtime() - t0);
      if(err) die("OpenCL render failed", NULL);
    }
    _read(&e, dout, gpu, sizeof(float) * 4 * n);
    char what[64];
    snprintf(what, sizeof(what), "render, %d layers", R.layers);
    _report(cpu, gpu, w, h, what, &R, out_diff);
    printf("time: cpu %.3f s, gpu %.3f s (best of %d)\n", tcpu, tgpu, repeat);
    return 0;
  }

  // clamp as dt_depthfocus_render(), layer alpha, premultiply
  const float maxd2 = 0.25f * R.max_diameter * R.max_diameter;
  float *src = malloc(sizeof(float) * 4 * n), *ell4 = malloc(sizeof(float) * 4 * n);
  const float zf = 1.0f / (float)L.focus_inv;
  for(size_t i = 0; i < n; i++)
  {
    float e0 = ell[3 * i], e1 = ell[3 * i + 1], e2 = ell[3 * i + 2];
    if(!(e0 >= 0.0f) || !(e2 >= 0.0f) || !isfinite(e0) || !isfinite(e2)) { e0 = e2 = maxd2; e1 = 0.0f; }
    const float dmaj = _df_major_diameter((const float[3]){ e0, e1, e2 });
    if(dmaj > R.max_diameter)
    {
      const float s = (R.max_diameter * R.max_diameter) / (dmaj * dmaj);
      e0 *= s; e1 *= s; e2 *= s;
    }
    ell[3 * i] = ell4[4 * i] = e0;
    ell[3 * i + 1] = ell4[4 * i + 1] = e1;
    ell[3 * i + 2] = ell4[4 * i + 2] = e2;
    ell4[4 * i + 3] = 0.0f;
    float a = 1.0f;
    if(!strcmp(alpha, "partial"))
    {
      // soft band: 1 within 20 % of the focus distance, fading over 20 %
      const float r = fabsf(logf(depth[i] / zf));
      a = fminf(fmaxf((0.36f - r) / 0.18f, 0.0f), 1.0f);
    }
    for(int c = 0; c < 3; c++) src[4 * i + c] = a * im.data[4 * i + c];
    src[4 * i + 3] = a;
  }

  float *cpu = calloc(4 * n, sizeof(float)), *gpu = calloc(4 * n, sizeof(float));
  double tcpu = 1e30, tgpu = 1e30;
  for(int r = 0; r < repeat; r++)
  {
    memset(cpu, 0, sizeof(float) * 4 * n);
    const double t0 = omp_get_wtime();
    _df_blur_layer(src, ell, w, h, &R, cpu);
    tcpu = fmin(tcpu, omp_get_wtime() - t0);
  }

  cl_env_t e;
  _cl_init(&e, platform, kdir);
  const dt_depthfocus_cl_backend_t B = { &e, _alloc, _release, _write, _read, _run };
  void *dsrc = _alloc(&e, sizeof(float) * 4 * n), *dell = _alloc(&e, sizeof(float) * 4 * n);
  void *dout = _alloc(&e, sizeof(float) * 4 * n), *dP = _alloc(&e, sizeof(float) * DF_CL_NPARAMS);
  float P[DF_CL_NPARAMS];
  dt_depthfocus_cl_params(&R, P);
  _write(&e, dsrc, src, sizeof(float) * 4 * n);
  _write(&e, dell, ell4, sizeof(float) * 4 * n);
  _write(&e, dP, P, sizeof(P));
  dt_depthfocus_cl_blur_t s;
  if(dt_depthfocus_cl_blur_alloc(&B, w, h, &s)) die("device allocation failed", NULL);
  for(int r = 0; r < repeat; r++)
  {
    const float zero[4] = { 0 };
    const int nn = (int)n;
    int err = 0;
    DF_CL_RUN(&B, DT_DEPTHFOCUS_CL_FILL, n, 1, NULL, DF_CL_ARG(dout), DF_CL_ARG(nn), DF_CL_ARG(zero));
    clFinish(e.q);
    const double t0 = omp_get_wtime();
    err = dt_depthfocus_cl_blur_layer(&B, &s, dsrc, dell, w, h, dP, dout);
    clFinish(e.q);
    tgpu = fmin(tgpu, omp_get_wtime() - t0);
  done:
    if(err) die("OpenCL blur failed", NULL);
  }
  _read(&e, dout, gpu, sizeof(float) * 4 * n);

  _report(cpu, gpu, w, h, alpha, &R, out_diff);
  printf("time: cpu %.3f s, gpu %.3f s (best of %d)\n", tcpu, tgpu, repeat);
  return 0;
}
