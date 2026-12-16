/* c2g_clrun: run the c2g OpenCL kernels (data/kernels/c2g.cl) on a chosen
 * OpenCL platform, or the CPU core (src/iop/c2g_core.h), with the same
 * arguments as src/iop/c2g.c. Used to compare CPU, pocl and the GPU on the
 * kernels themselves, since darktable cannot use the pocl device on this
 * machine (see README).
 *
 * usage: c2g_clrun PLATFORM METHOD in.raw out.raw [key=value ...]
 *   PLATFORM  cpu | substring of the OpenCL platform name (e.g. "Portable", "NVIDIA")
 *   METHOD    global | stress | gradient | gfields | gop | gmg | gvcycle | stread | senv | stensor
 *   raw files: int32 width, int32 height, then float32 RGBA rows; the g*
 *   stage dumps write the same header followed by float32 planes:
 *     gfields  c0 vx vy d11 d12 d22 b
 *     gop      (I + tau G^T D G) x, then dot(x, x) and dot(x, Ax)
 *     gmg      level-0 diagonal, the 9-coefficient stencils of levels 1.., then the
 *              4 interpolation weights per node of levels 0..nlev-2
 *     gvcycle  one V-cycle applied to a fixed right-hand side
 *     senv     STRESS-AD envelopes E_max R G B, E_min R G B
 *     stensor  STRESS-AD diffusion tensor d11 d12 d22
 *   gop, gmg and gvcycle use the CPU fields on every platform.
 *   keys: enc, strength, w0 w1 w2 (global); radius samples iterations enhance scale (stress);
 *         metric sigma gstrength gradius steps eq3 iso kappa dform scale (gradient);
 *         attachment ssteps ssigma sinit siso skappa, with radius enhance enc scale (stread);
 *         y0 y1 y2 (luminance row, default Rec.709 D65 Y)
 */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "c2g_core.h"
#include "c2g_cl_gradient.h"

#include <stdio.h>

#ifndef C2G_KERNEL_DIR
#define C2G_KERNEL_DIR "../../data/kernels"
#endif

static void die(const char *m, int e)
{
  fprintf(stderr, "c2g_clrun: %s (%d)\n", m, e);
  exit(1);
}

#define CK(x)                                                                                                     \
  do                                                                                                              \
  {                                                                                                               \
    cl_int _e = (x);                                                                                              \
    if(_e != CL_SUCCESS) die(#x, _e);                                                                             \
  } while(0)

static float *read_raw(const char *p, int *w, int *h)
{
  FILE *f = fopen(p, "rb");
  if(!f || fread(w, 4, 1, f) != 1 || fread(h, 4, 1, f) != 1) die("cannot read input", 0);
  const size_t n = (size_t)4 * *w * *h;
  float *b = malloc(sizeof(float) * n);
  if(fread(b, sizeof(float), n, f) != n) die("short input", 0);
  fclose(f);
  return b;
}

static void write_raw(const char *p, const float *b, int w, int h)
{
  FILE *f = fopen(p, "wb");
  if(!f) die("cannot write output", 0);
  fwrite(&w, 4, 1, f);
  fwrite(&h, 4, 1, f);
  fwrite(b, sizeof(float), (size_t)4 * w * h, f);
  fclose(f);
}

static char *read_text(const char *p)
{
  FILE *f = fopen(p, "rb");
  if(!f) die("cannot read kernel source", 0);
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *s = malloc(n + 1);
  if(fread(s, 1, n, f) != (size_t)n) die("short kernel source", 0);
  s[n] = 0;
  fclose(f);
  return s;
}

typedef struct opts_t
{
  int enc, samples, iterations, enhance;
  float strength, w[3], radius, scale, yrow[3];
  c2g_gradient_params_t gp;
  c2g_stread_params_t tp;
} opts_t;

static void write_flat(const char *p, const float *b, int w, int h, size_t count)
{
  FILE *f = fopen(p, "wb");
  if(!f) die("cannot write output", 0);
  fwrite(&w, 4, 1, f);
  fwrite(&h, 4, 1, f);
  fwrite(b, sizeof(float), count, f);
  fclose(f);
}

static int is_stread(const char *method)
{
  return !strcmp(method, "stread") || !strcmp(method, "senv") || !strcmp(method, "stensor");
}

/* STRESS-AD parameters from the shared keys */
static c2g_stread_params_t stread_params(const opts_t *o)
{
  c2g_stread_params_t tp = o->tp;
  tp.radius = o->radius;
  tp.enhance_shadows = o->enhance;
  tp.encoding = o->enc;
  tp.stride = 4;
  return tp;
}

/* CPU STRESS-AD dumps: senv (6 planes) or stensor (3 planes) */
static size_t cpu_stread_dump(const char *method, const float *in, float *out, int W, int H, const opts_t *o)
{
  const size_t n = (size_t)W * H;
  c2g_stread_params_t tp = stread_params(o);
  if(!strcmp(method, "senv"))
  {
    float *gray = malloc(sizeof(float) * n);
    if(c2g_stread(in, gray, (c2g_roi_t){ W, H, 0.0f, 0.0f, o->scale }, &tp, out)) die("stread", 0);
    printf("pcg_iterations=%d residual=%.3g\n", tp.iterations, tp.residual);
    free(gray);
    return 6 * n;
  }
  /* stensor: as c2g_stread computes D */
  float *u = malloc(sizeof(float) * 3 * n);
  for(size_t k = 0; k < n; k++)
    for(int c = 0; c < 3; c++) u[c * n + k] = c2g_encode(tp.encoding, in[4 * k + c]);
  const float sigma_px = tp.sigma * o->scale;
  if(sigma_px > 0.1f)
    for(int c = 0; c < 3; c++) c2g__gauss_blur(u + c * n, u + c * n, W, H, sigma_px);
  c2g__stread_tensor(u, 3, W, H, 0, o->scale * o->scale, tp.kappa, tp.diffusion, out, out + n, out + 2 * n);
  free(u);
  return 3 * n;
}

static int is_stage(const char *method)
{
  return !strcmp(method, "gfields") || !strcmp(method, "gop") || !strcmp(method, "gmg")
         || !strcmp(method, "gvcycle");
}

/* fixed test vector in [-0.5, 0.5) */
static float pattern(const size_t k, const unsigned salt)
{
  return (float)((k * 2654435761u + salt * 40503u) % 1000003u) / 1000003.0f - 0.5f;
}

/* CPU fields and b = G^T D V, as c2g_gradient computes them */
static void cpu_fields(const float *in, int W, int H, const opts_t *o, c2g_gradient_fields_t *F, float *b)
{
  const size_t n = (size_t)W * H;
  if(c2g_gradient_fields(in, (c2g_roi_t){ W, H, 0.0f, 0.0f, o->scale }, &o->gp, F, 0)) die("fields", 0);
  float *t1 = malloc(sizeof(float) * n), *t2 = malloc(sizeof(float) * n);
  for(size_t k = 0; k < n; k++)
  {
    t1[k] = F->d11[k] * F->vx[k] + F->d12[k] * F->vy[k];
    t2[k] = F->d12[k] * F->vx[k] + F->d22[k] * F->vy[k];
  }
  c2g__grad_adj(t1, t2, W, H, b);
  free(t1);
  free(t2);
}

static float grad_tau(int W, int H, const opts_t *o)
{
  (void)W;
  (void)H;
  const int steps = o->gp.steps > 0 ? o->gp.steps : 1;
  const double rb = (double)o->gp.radius * o->scale;
  return (float)(0.5 * rb * rb / steps);
}

/* number of floats of the gmg dump */
static size_t mg_count(int W, int H)
{
  size_t c = (size_t)W * H;
  int lw = W, lh = H, nl = 1;
  while(nl < C2G_MG_MAX_LEVELS && lw > 8 && lh > 8)
  {
    c += (size_t)4 * lw * lh;
    lw = (lw + 1) / 2;
    lh = (lh + 1) / 2;
    c += (size_t)9 * lw * lh;
    nl++;
  }
  return c;
}

/* CPU stage dumps; returns the number of floats written to out */
static size_t cpu_stage(const char *method, const float *in, float *out, int W, int H, const opts_t *o)
{
  const size_t n = (size_t)W * H;
  c2g_gradient_fields_t F;
  float *b = malloc(sizeof(float) * n);
  cpu_fields(in, W, H, o, &F, b);
  size_t count = 0;
  if(!strcmp(method, "gfields"))
  {
    const float *pl[7] = { F.c0, F.vx, F.vy, F.d11, F.d12, F.d22, b };
    for(int t = 0; t < 7; t++) memcpy(out + t * n, pl[t], sizeof(float) * n);
    count = 7 * n;
  }
  else
  {
    const c2g__op_t op = { F.d11, F.d12, F.d22, W, H, 1.0f, grad_tau(W, H, o) };
    if(!strcmp(method, "gop"))
    {
      float *x = malloc(sizeof(float) * n);
      double *rows = malloc(sizeof(double) * H);
      for(size_t k = 0; k < n; k++) x[k] = pattern(k, 1);
      c2g__op_apply(&op, x, out);
      out[n] = (float)c2g__dot(x, x, W, H, rows);
      out[n + 1] = (float)c2g__dot(x, out, W, H, rows);
      count = n + 2;
      free(x);
      free(rows);
    }
    else
    {
      c2g__mg_t mg;
      c2g__mg_build(&mg, &op);
      if(!strcmp(method, "gmg"))
      {
        memcpy(out, mg.diag0, sizeof(float) * n);
        count = n;
        for(int l = 1; l < mg.nlev; l++)
        {
          const size_t ln = (size_t)9 * mg.lev[l].w * mg.lev[l].h;
          memcpy(out + count, mg.lev[l].st, sizeof(float) * ln);
          count += ln;
        }
        for(int l = 0; l + 1 < mg.nlev; l++)
        {
          const size_t ln = (size_t)4 * mg.lev[l].w * mg.lev[l].h;
          memcpy(out + count, mg.lev[l].pw, sizeof(float) * ln);
          count += ln;
        }
      }
      else
      {
        for(size_t k = 0; k < n; k++) mg.lev[0].b[k] = pattern(k, 2);
        c2g__mg_vcycle(&mg, 0);
        memcpy(out, mg.lev[0].x, sizeof(float) * n);
        count = n;
      }
      c2g__mg_free(&mg);
    }
  }
  free(b);
  c2g_gradient_fields_free(&F);
  return count;
}

static void cpu_run(const char *method, const float *in, float *out, int W, int H, const opts_t *o)
{
  const size_t n = (size_t)W * H;
  float *gray = malloc(sizeof(float) * n);
  if(!strcmp(method, "global"))
  {
    c2g_global_params_t gp;
    c2g_global_params_init(&gp, C2G_VARIANT_RTCPD, o->enc, c2g_srgb_to_xyz_d65);
    gp.stride = 4;
    memcpy(gp.weights, o->w, sizeof(gp.weights));
    c2g_global_apply(in, gray, n, &gp);
  }
  else if(!strcmp(method, "gradient"))
  {
    c2g_gradient_params_t gp = o->gp;
    if(c2g_gradient(in, gray, (c2g_roi_t){ W, H, 0.0f, 0.0f, o->scale }, &gp)) die("gradient", 0);
    printf("pcg_iterations=%d residual=%.3g\n", gp.iterations, gp.residual);
  }
  else if(!strcmp(method, "stread"))
  {
    c2g_stread_params_t tp = stread_params(o);
    if(c2g_stread(in, gray, (c2g_roi_t){ W, H, 0.0f, 0.0f, o->scale }, &tp, NULL)) die("stread", 0);
    printf("pcg_iterations=%d residual=%.3g\n", tp.iterations, tp.residual);
  }
  else
  {
    c2g_stress_params_t sp;
    c2g_stress_params_init(&sp);
    sp.radius = o->radius;
    sp.samples = o->samples;
    sp.iterations = o->iterations;
    sp.enhance_shadows = o->enhance;
    sp.encoding = o->enc;
    sp.stride = 4;
    c2g_stress(in, gray, (c2g_roi_t){ W, H, 0.0f, 0.0f, o->scale }, &sp);
  }
  for(size_t k = 0; k < n; k++)
  {
    const float *px = in + 4 * k;
    const float Y = o->yrow[0] * px[0] + o->yrow[1] * px[1] + o->yrow[2] * px[2];
    const float v = Y + o->strength * (gray[k] - Y);
    out[4 * k] = out[4 * k + 1] = out[4 * k + 2] = v;
    out[4 * k + 3] = px[3];
  }
  free(gray);
}

/* ---- OpenCL backend of src/iop/c2g_cl_gradient.h ------------------------ */

typedef struct clb_t
{
  cl_context ctx;
  cl_command_queue q;
  cl_kernel k[C2G_K_COUNT];
} clb_t;

static void *clb_alloc(void *c, size_t bytes)
{
  cl_int err;
  cl_mem m = clCreateBuffer(((clb_t *)c)->ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
  return err == CL_SUCCESS ? m : NULL;
}

static void clb_release(void *c, void *mem)
{
  (void)c;
  clReleaseMemObject((cl_mem)mem);
}

static int clb_write(void *c, void *mem, const void *host, size_t bytes)
{
  return clEnqueueWriteBuffer(((clb_t *)c)->q, (cl_mem)mem, CL_TRUE, 0, bytes, host, 0, NULL, NULL);
}

static int clb_read(void *c, void *mem, void *host, size_t bytes)
{
  return clEnqueueReadBuffer(((clb_t *)c)->q, (cl_mem)mem, CL_TRUE, 0, bytes, host, 0, NULL, NULL);
}

static int clb_run(void *c, int kernel, size_t gx, size_t gy, const size_t *local, int nargs,
                   const c2g_cl_arg_t *args)
{
  clb_t *b = c;
  cl_kernel k = b->k[kernel];
  for(int i = 0; i < nargs; i++)
  {
    const cl_int e = clSetKernelArg(k, i, args[i].size, args[i].ptr);
    if(e != CL_SUCCESS)
    {
      fprintf(stderr, "c2g_clrun: %s arg %d: %d\n", c2g_cl_kernel_names[kernel], i, e);
      return e;
    }
  }
  /* as darktable: round the global size up, the kernels check bounds */
  const size_t lx = local ? local[0] : 32, ly = local ? local[1] : 8;
  const size_t g[2] = { (gx + lx - 1) / lx * lx, (gy + ly - 1) / ly * ly };
  const cl_int e = clEnqueueNDRangeKernel(b->q, k, 2, NULL, g, local, 0, NULL, NULL);
  if(e != CL_SUCCESS) fprintf(stderr, "c2g_clrun: %s: %d\n", c2g_cl_kernel_names[kernel], e);
  return e;
}

/* OpenCL stage dumps (gop, gmg, gvcycle on the CPU fields); returns the
 * number of floats written to out */
static size_t cl_stage(const c2g_cl_backend_t *B, cl_mem dev_in, const char *method, const float *in, float *out,
                       int W, int H, const opts_t *o)
{
  const size_t n = (size_t)W * H;
  size_t count = 0;
  c2g_cl_fields_t F;
  if(!strcmp(method, "gfields"))
  {
    if(c2g_cl_fields(B, dev_in, W, H, o->scale, &o->gp, &F, 1)) die("c2g_cl_fields", 0);
    void *pl[7] = { F.c0, F.vx, F.vy, F.d11, F.d12, F.d22, F.b };
    for(int t = 0; t < 7; t++) CK(B->read(B->ctx, pl[t], out + t * n, sizeof(float) * n));
    c2g_cl_fields_free(B, &F);
    return 7 * n;
  }
  c2g_gradient_fields_t HF;
  float *b = malloc(sizeof(float) * n);
  cpu_fields(in, W, H, o, &HF, b);
  if(c2g_cl_fields_upload(B, W, H, HF.c0, HF.d11, HF.d12, HF.d22, b, &F)) die("upload", 0);
  c2g_cl_mg_t mg;
  if(c2g_cl_mg_build(B, &mg, &F, 1.0f, grad_tau(W, H, o))) die("c2g_cl_mg_build", 0);
  if(!strcmp(method, "gop"))
  {
    float *x = malloc(sizeof(float) * n);
    for(size_t k = 0; k < n; k++) x[k] = pattern(k, 1);
    void *dx = NULL, *dy = NULL;
    if(c2g_cl_alloc(B, &dx, n) || c2g_cl_alloc(B, &dy, n)) die("alloc", 0);
    CK(B->write(B->ctx, dx, x, sizeof(float) * n));
    CK(c2g_cl_op(B, &mg, dx, dy));
    CK(B->read(B->ctx, dy, out, sizeof(float) * n));
    double d0 = 0.0, d1 = 0.0;
    CK(c2g_cl_dot(B, &mg, dx, dx, &d0));
    CK(c2g_cl_dot(B, &mg, dx, dy, &d1));
    out[n] = (float)d0;
    out[n + 1] = (float)d1;
    count = n + 2;
    c2g_cl_free(B, &dx);
    c2g_cl_free(B, &dy);
    free(x);
  }
  else if(!strcmp(method, "gmg"))
  {
    CK(B->read(B->ctx, mg.diag0, out, sizeof(float) * n));
    count = n;
    for(int l = 1; l < mg.nlev; l++)
    {
      const size_t ln = (size_t)9 * mg.lev[l].w * mg.lev[l].h;
      CK(B->read(B->ctx, mg.lev[l].st, out + count, sizeof(float) * ln));
      count += ln;
    }
    for(int l = 0; l + 1 < mg.nlev; l++)
    {
      const size_t ln = (size_t)4 * mg.lev[l].w * mg.lev[l].h;
      CK(B->read(B->ctx, mg.lev[l].pw, out + count, sizeof(float) * ln));
      count += ln;
    }
  }
  else
  {
    float *rhs = malloc(sizeof(float) * n);
    for(size_t k = 0; k < n; k++) rhs[k] = pattern(k, 2);
    CK(B->write(B->ctx, mg.r, rhs, sizeof(float) * n));
    CK(c2g_cl_vcycle(B, &mg, 0, mg.r));
    CK(B->read(B->ctx, mg.lev[0].x, out, sizeof(float) * n));
    count = n;
    free(rhs);
  }
  c2g_cl_mg_free(B, &mg);
  c2g_cl_fields_free(B, &F);
  c2g_gradient_fields_free(&HF);
  free(b);
  return count;
}

static size_t cl_run(const char *platform, const char *method, const float *in, float *out, int W, int H,
                   const opts_t *o)
{
  cl_platform_id plats[8];
  cl_uint np = 0;
  CK(clGetPlatformIDs(8, plats, &np));
  cl_platform_id pl = NULL;
  for(cl_uint i = 0; i < np; i++)
  {
    char name[256];
    clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(name), name, NULL);
    if(strstr(name, platform))
    {
      pl = plats[i];
      fprintf(stderr, "platform: %s\n", name);
      break;
    }
  }
  if(!pl) die("platform not found", 0);
  cl_device_id dev;
  CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_ALL, 1, &dev, NULL));
  cl_int err;
  cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
  CK(err);
  cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
  CK(err);

  char *src = read_text(C2G_KERNEL_DIR "/c2g.cl");
  cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, NULL, &err);
  CK(err);
  const char *vendor = strstr(platform, "NVIDIA") ? "NVIDIA" : "UNKNOWN";
  char options[512];
  /* C2G_CL_OPTIONS: extra build options (diagnostics) */
  const char *extra = getenv("C2G_CL_OPTIONS");
  snprintf(options, sizeof(options), "-w -D%s=1 -I%s %s", vendor, C2G_KERNEL_DIR, extra ? extra : "");
  if(clBuildProgram(prog, 1, &dev, options, NULL, NULL) != CL_SUCCESS)
  {
    char log[16384];
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
    fprintf(stderr, "%s\n", log);
    die("build failed", 0);
  }

  const cl_image_format fmt = { CL_RGBA, CL_FLOAT };
  cl_mem dev_in = clCreateImage2D(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt, W, H, 0, (void *)in, &err);
  CK(err);
  cl_mem dev_out = clCreateImage2D(ctx, CL_MEM_WRITE_ONLY, &fmt, W, H, 0, NULL, &err);
  CK(err);
  const cl_float4 yrow = { { o->yrow[0], o->yrow[1], o->yrow[2], 0.0f } };
  const size_t gws[2] = { (size_t)W, (size_t)H };
  size_t count = 0;

  if(!strcmp(method, "gradient") || is_stage(method) || is_stread(method))
  {
    clb_t cb = { ctx, q, { 0 } };
    for(int i = 0; i < C2G_K_COUNT; i++)
    {
      cb.k[i] = clCreateKernel(prog, c2g_cl_kernel_names[i], &err);
      CK(err);
    }
    const c2g_cl_backend_t B = { &cb, clb_alloc, clb_release, clb_write, clb_read, clb_run };
    if(is_stage(method))
      count = cl_stage(&B, dev_in, method, in, out, W, H, o);
    else if(is_stread(method))
    {
      c2g_stread_params_t tp = stread_params(o);
      const float yr[4] = { o->yrow[0], o->yrow[1], o->yrow[2], 0.0f };
      const size_t n = (size_t)W * H;
      if(!strcmp(method, "stensor"))
      {
        void *u = NULL;
        c2g_cl_fields_t F;
        CK(c2g_cl_stread_fields(&B, dev_in, W, H, o->scale, &tp, &u, &F));
        CK(B.read(B.ctx, F.d11, out, sizeof(float) * n));
        CK(B.read(B.ctx, F.d12, out + n, sizeof(float) * n));
        CK(B.read(B.ctx, F.d22, out + 2 * n, sizeof(float) * n));
        c2g_cl_free(&B, &u);
        c2g_cl_fields_free(&B, &F);
        count = 3 * n;
      }
      else
      {
        void *env = NULL;
        if(!strcmp(method, "senv")) CK(c2g_cl_alloc(&B, &env, 6 * n));
        CK(c2g_cl_stread(&B, dev_in, dev_out, W, H, W, H, 0, 0, o->scale, &tp, yr, o->strength, env));
        printf("pcg_iterations=%d residual=%.3g\n", tp.iterations, tp.residual);
        if(env)
        {
          CK(B.read(B.ctx, env, out, sizeof(float) * 6 * n));
          c2g_cl_free(&B, &env);
          count = 6 * n;
        }
      }
    }
    else
    {
      c2g_gradient_params_t gp = o->gp;
      const float yr[4] = { o->yrow[0], o->yrow[1], o->yrow[2], 0.0f };
      CK(c2g_cl_gradient(&B, dev_in, dev_out, W, H, W, H, 0, 0, o->scale, &gp, yr, o->strength));
      printf("pcg_iterations=%d residual=%.3g\n", gp.iterations, gp.residual);
    }
    for(int i = 0; i < C2G_K_COUNT; i++) clReleaseKernel(cb.k[i]);
  }
  else if(!strcmp(method, "global"))
  {
    cl_kernel k = clCreateKernel(prog, "c2g_global", &err);
    CK(err);
    const cl_float4 w = { { o->w[0], o->w[1], o->w[2], 0.0f } };
    int a = 0;
    CK(clSetKernelArg(k, a++, sizeof(cl_mem), &dev_in));
    CK(clSetKernelArg(k, a++, sizeof(cl_mem), &dev_out));
    CK(clSetKernelArg(k, a++, sizeof(int), &W));
    CK(clSetKernelArg(k, a++, sizeof(int), &H));
    CK(clSetKernelArg(k, a++, sizeof(cl_float4), &w));
    CK(clSetKernelArg(k, a++, sizeof(int), &o->enc));
    CK(clSetKernelArg(k, a++, sizeof(cl_float4), &yrow));
    CK(clSetKernelArg(k, a++, sizeof(float), &o->strength));
    CK(clEnqueueNDRangeKernel(q, k, 2, NULL, gws, NULL, 0, NULL, NULL));
    clReleaseKernel(k);
  }
  else
  {
    float *lc = malloc(sizeof(float) * C2G_STRESS_ANGLE_PRIME), *ls = malloc(sizeof(float) * C2G_STRESS_ANGLE_PRIME);
    c2g_stress_luts(lc, ls);
    cl_mem dev_cos = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    sizeof(float) * C2G_STRESS_ANGLE_PRIME, lc, &err);
    CK(err);
    cl_mem dev_sin = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    sizeof(float) * C2G_STRESS_ANGLE_PRIME, ls, &err);
    CK(err);
    cl_mem dev_enc = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(float) * 3 * W * H, NULL, &err);
    CK(err);
    cl_kernel ke = clCreateKernel(prog, "c2g_encode", &err);
    CK(err);
    int a = 0;
    CK(clSetKernelArg(ke, a++, sizeof(cl_mem), &dev_in));
    CK(clSetKernelArg(ke, a++, sizeof(cl_mem), &dev_enc));
    CK(clSetKernelArg(ke, a++, sizeof(int), &W));
    CK(clSetKernelArg(ke, a++, sizeof(int), &H));
    CK(clSetKernelArg(ke, a++, sizeof(int), &o->enc));
    CK(clEnqueueNDRangeKernel(q, ke, 2, NULL, gws, NULL, 0, NULL, NULL));

    c2g_stress_params_t sp;
    c2g_stress_params_init(&sp);
    const int zero = 0;
    const float fzero = 0.0f;
    const float radius_px = o->radius * o->scale;
    const cl_ulong seed = sp.seed;
    cl_kernel ks = clCreateKernel(prog, "c2g_stress", &err);
    CK(err);
    a = 0;
    CK(clSetKernelArg(ks, a++, sizeof(cl_mem), &dev_in));
    CK(clSetKernelArg(ks, a++, sizeof(cl_mem), &dev_enc));
    CK(clSetKernelArg(ks, a++, sizeof(cl_mem), &dev_out));
    CK(clSetKernelArg(ks, a++, sizeof(int), &W));
    CK(clSetKernelArg(ks, a++, sizeof(int), &H));
    CK(clSetKernelArg(ks, a++, sizeof(int), &W));
    CK(clSetKernelArg(ks, a++, sizeof(int), &H));
    CK(clSetKernelArg(ks, a++, sizeof(int), &zero)); // dx
    CK(clSetKernelArg(ks, a++, sizeof(int), &zero)); // dy
    CK(clSetKernelArg(ks, a++, sizeof(int), &zero)); // ox
    CK(clSetKernelArg(ks, a++, sizeof(int), &zero)); // oy
    CK(clSetKernelArg(ks, a++, sizeof(float), &fzero)); // x0
    CK(clSetKernelArg(ks, a++, sizeof(float), &fzero)); // y0
    CK(clSetKernelArg(ks, a++, sizeof(float), &o->scale));
    CK(clSetKernelArg(ks, a++, sizeof(float), &radius_px));
    CK(clSetKernelArg(ks, a++, sizeof(int), &o->samples));
    CK(clSetKernelArg(ks, a++, sizeof(int), &o->iterations));
    CK(clSetKernelArg(ks, a++, sizeof(int), &o->enhance));
    CK(clSetKernelArg(ks, a++, sizeof(int), &o->enc));
    CK(clSetKernelArg(ks, a++, sizeof(cl_ulong), &seed));
    CK(clSetKernelArg(ks, a++, sizeof(cl_mem), &dev_cos));
    CK(clSetKernelArg(ks, a++, sizeof(cl_mem), &dev_sin));
    CK(clSetKernelArg(ks, a++, sizeof(cl_float4), &yrow));
    CK(clSetKernelArg(ks, a++, sizeof(float), &o->strength));
    CK(clEnqueueNDRangeKernel(q, ks, 2, NULL, gws, NULL, 0, NULL, NULL));
    clReleaseKernel(ks);
    clReleaseKernel(ke);
    clReleaseMemObject(dev_enc);
    clReleaseMemObject(dev_cos);
    clReleaseMemObject(dev_sin);
    free(lc);
    free(ls);
  }
  const size_t origin[3] = { 0, 0, 0 }, region[3] = { (size_t)W, (size_t)H, 1 };
  if(!count) CK(clEnqueueReadImage(q, dev_out, CL_TRUE, origin, region, 0, 0, out, 0, NULL, NULL));
  clReleaseMemObject(dev_in);
  clReleaseMemObject(dev_out);
  clReleaseProgram(prog);
  clReleaseCommandQueue(q);
  clReleaseContext(ctx);
  free(src);
  return count;
}

int main(int argc, char **argv)
{
  if(argc < 5)
  {
    fprintf(stderr, "usage: c2g_clrun PLATFORM global|stress|gradient|gfields|gop|gmg|gvcycle|stread|senv|stensor "
                    "in.raw out.raw "
                    "[key=value ...]\n");
    return 2;
  }
  opts_t o = { .enc = 1, .samples = 4, .iterations = 10, .enhance = 0, .strength = 1.0f,
               .w = { 1.0f / 3, 1.0f / 3, 1.0f / 3 }, .radius = 300.0f, .scale = 1.0f,
               .yrow = { 0.2126729f, 0.7151522f, 0.0721750f } };
  c2g_gradient_params_init(&o.gp, c2g_srgb_to_xyz_d65);
  o.gp.stride = 4;
  c2g_stread_params_init(&o.tp);
  for(int i = 5; i < argc; i++)
  {
    char key[32];
    float v;
    if(sscanf(argv[i], "%31[^=]=%f", key, &v) != 2) die("bad option", i);
    if(!strcmp(key, "enc")) o.enc = (int)v;
    else if(!strcmp(key, "strength")) o.strength = v;
    else if(!strcmp(key, "w0")) o.w[0] = v;
    else if(!strcmp(key, "w1")) o.w[1] = v;
    else if(!strcmp(key, "w2")) o.w[2] = v;
    else if(!strcmp(key, "radius")) o.radius = v;
    else if(!strcmp(key, "samples")) o.samples = (int)v;
    else if(!strcmp(key, "iterations")) o.iterations = (int)v;
    else if(!strcmp(key, "enhance")) o.enhance = (int)v;
    else if(!strcmp(key, "scale")) o.scale = v;
    else if(!strcmp(key, "metric")) o.gp.metric = (int)v;
    else if(!strcmp(key, "sigma")) o.gp.sigma = v;
    else if(!strcmp(key, "gstrength")) o.gp.strength = v;
    else if(!strcmp(key, "gradius")) o.gp.radius = v;
    else if(!strcmp(key, "steps")) o.gp.steps = (int)v;
    else if(!strcmp(key, "eq3")) o.gp.magnitude = (int)v;
    else if(!strcmp(key, "iso")) o.gp.diffusion = (int)v;
    else if(!strcmp(key, "kappa")) o.gp.kappa = v;
    else if(!strcmp(key, "dform")) o.gp.dform = (int)v;
    else if(!strcmp(key, "attachment")) o.tp.attachment = v;
    else if(!strcmp(key, "ssteps")) o.tp.steps = (int)v;
    else if(!strcmp(key, "ssigma")) o.tp.sigma = v;
    else if(!strcmp(key, "sinit")) o.tp.init = (int)v;
    else if(!strcmp(key, "siso")) o.tp.diffusion = (int)v;
    else if(!strcmp(key, "skappa")) o.tp.kappa = v;
    else die("unknown option", i);
  }
  int W, H;
  float *in = read_raw(argv[3], &W, &H);
  const size_t n = (size_t)W * H;
  float *out = calloc(8 * n + mg_count(W, H) + 16, sizeof(float));
  size_t count = 0;
  if(!strcmp(argv[1], "cpu"))
  {
    if(is_stage(argv[2])) count = cpu_stage(argv[2], in, out, W, H, &o);
    else if(!strcmp(argv[2], "senv") || !strcmp(argv[2], "stensor"))
      count = cpu_stread_dump(argv[2], in, out, W, H, &o);
    else cpu_run(argv[2], in, out, W, H, &o);
  }
  else
    count = cl_run(argv[1], argv[2], in, out, W, H, &o);
  if(count) write_flat(argv[4], out, W, H, count);
  else write_raw(argv[4], out, W, H);
  free(in);
  free(out);
  return 0;
}
