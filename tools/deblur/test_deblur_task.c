/*
  runs darktable's AI task "deblur" (dt_restore_load_deblur and
  dt_restore_process_tiled, src/common/ai/restore*.c) outside the GUI, for
  comparison with the export's reference consumer infer_onnx.py.

    test_deblur_task CONFIGDIR IN.f32 W H OUT.f32 [TILE OVERLAP]

  IN.f32 and OUT.f32 are raw float32 RGB, sRGB-encoded 0..1, top row
  first. the image goes through the task as darktable feeds it: decoded
  to linear, then re-encoded to sRGB in front of the model (no working
  profile: the values are sRGB already). the active deblur model of
  CONFIGDIR's darktablerc is used. TILE and OVERLAP replace the manifest's
  tiling, to test seams on small images quickly. prints the time.

  build: tools/deblur/build_test_deblur_task.sh
*/

#include "common/darktable.h"
#include "common/ai/restore.h"
#include "common/ai/restore_common.h"
#include "common/ai/restore_rgb.h"

#include <glib/gstdio.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float _srgb_to_linear(const float v)
{
  return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}

static float _linear_to_srgb(const float v)
{
  if(v <= 0.0f) return 0.0f;
  return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

typedef struct _writer_t
{
  float *out;
  int w;
} _writer_t;

static int _row(const float *scanline, const int out_w, const int y, void *data)
{
  _writer_t *wr = data;
  for(int x = 0; x < out_w * 3; x++)
    wr->out[(size_t)y * wr->w * 3 + x] = _linear_to_srgb(scanline[x]);
  return 0;
}

int main(int argc, char **argv)
{
  if(argc != 6 && argc != 8)
  {
    fprintf(stderr, "usage: %s CONFIGDIR IN.f32 W H OUT.f32 [TILE OVERLAP]\n", argv[0]);
    return 2;
  }
  const char *configdir = argv[1], *in_path = argv[2], *out_path = argv[5];
  const int w = atoi(argv[3]), h = atoi(argv[4]);

  // the cache goes inside the configdir too, never to ~/.cache/darktable
  gchar *cachedir = g_build_filename(configdir, "cache", NULL);
  char *dt_argv[] = { "test_deblur_task", "--configdir", (char *)configdir, "--cachedir", cachedir,
                      "-d", "ai", "--disable-opencl", NULL };
  if(dt_init(8, dt_argv, FALSE, FALSE, NULL))
  {
    fprintf(stderr, "dt_init failed\n");
    return 1;
  }

  const size_t n = (size_t)w * h;
  float *rgb = malloc(sizeof(float) * 3 * n);
  float *rgba = malloc(sizeof(float) * 4 * n);
  float *out = malloc(sizeof(float) * 3 * n);
  FILE *f = g_fopen(in_path, "rb");
  if(!f || fread(rgb, sizeof(float), 3 * n, f) != 3 * n)
  {
    fprintf(stderr, "cannot read %s\n", in_path);
    return 1;
  }
  fclose(f);
  for(size_t i = 0; i < n; i++)
  {
    for(int c = 0; c < 3; c++) rgba[4 * i + c] = _srgb_to_linear(rgb[3 * i + c]);
    rgba[4 * i + 3] = 0.0f;
  }

  int ret = 1;
  dt_restore_env_t *env = dt_restore_env_init();
  dt_restore_context_t *ctx = env ? dt_restore_load_deblur(env) : NULL;
  if(!ctx)
  {
    fprintf(stderr, "cannot load the deblur model\n");
    goto out;
  }
  if(argc == 8)
  {
    ctx->tile_size = atoi(argv[6]);
    ctx->overlap = atoi(argv[7]);
  }
  printf("model %s, tile %d, overlap %d, pad %d\n", dt_restore_get_model_id(ctx), ctx->tile_size,
         ctx->overlap, ctx->pad_multiple);
  dt_restore_set_profile(ctx, NULL);

  _writer_t wr = { .out = out, .w = w };
  const double t0 = dt_get_wtime();
  if(dt_restore_process_tiled(ctx, rgba, w, h, 1, _row, &wr, NULL))
  {
    fprintf(stderr, "inference failed\n");
    goto out;
  }
  printf("time %.2f s\n", dt_get_wtime() - t0);

  f = g_fopen(out_path, "wb");
  if(!f || fwrite(out, sizeof(float), 3 * n, f) != 3 * n)
  {
    fprintf(stderr, "cannot write %s\n", out_path);
    goto out;
  }
  fclose(f);
  ret = 0;

out:
  if(ctx) dt_restore_unref(ctx);
  if(env) dt_restore_env_destroy(env);
  free(rgb);
  free(rgba);
  free(out);
  dt_cleanup();
  g_free(cachedir);
  return ret;
}
