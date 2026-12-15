/* c2g_clrun: run the c2g OpenCL kernels (data/kernels/c2g.cl) on a chosen
 * OpenCL platform, or the CPU core (src/iop/c2g_core.h), with the same
 * arguments as src/iop/c2g.c. Used to compare CPU, pocl and the GPU on the
 * kernels themselves, since darktable cannot use the pocl device on this
 * machine (see README).
 *
 * usage: c2g_clrun PLATFORM METHOD in.raw out.raw [key=value ...]
 *   PLATFORM  cpu | substring of the OpenCL platform name (e.g. "Portable", "NVIDIA")
 *   METHOD    global | stress
 *   raw files: int32 width, int32 height, then float32 RGBA rows
 *   keys: enc, strength, w0 w1 w2 (global); radius samples iterations enhance scale (stress);
 *         y0 y1 y2 (luminance row, default Rec.709 D65 Y)
 */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "c2g_core.h"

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
} opts_t;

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

static void cl_run(const char *platform, const char *method, const float *in, float *out, int W, int H,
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
  snprintf(options, sizeof(options), "-w -D%s=1 -I%s", vendor, C2G_KERNEL_DIR);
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

  if(!strcmp(method, "global"))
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
  CK(clEnqueueReadImage(q, dev_out, CL_TRUE, origin, region, 0, 0, out, 0, NULL, NULL));
  clReleaseMemObject(dev_in);
  clReleaseMemObject(dev_out);
  clReleaseProgram(prog);
  clReleaseCommandQueue(q);
  clReleaseContext(ctx);
  free(src);
}

int main(int argc, char **argv)
{
  if(argc < 5)
  {
    fprintf(stderr, "usage: c2g_clrun PLATFORM global|stress in.raw out.raw [key=value ...]\n");
    return 2;
  }
  opts_t o = { 1, 4, 10, 0, 1.0f, { 1.0f / 3, 1.0f / 3, 1.0f / 3 }, 300.0f, 1.0f, { 0.2126729f, 0.7151522f, 0.0721750f } };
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
    else die("unknown option", i);
  }
  int W, H;
  float *in = read_raw(argv[3], &W, &H);
  float *out = calloc((size_t)4 * W * H, sizeof(float));
  if(!strcmp(argv[1], "cpu")) cpu_run(argv[2], in, out, W, H, &o);
  else cl_run(argv[1], argv[2], in, out, W, H, &o);
  write_raw(argv[4], out, W, H);
  free(in);
  free(out);
  return 0;
}
