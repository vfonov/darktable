/*
  runs darktable's AI task "depth" (src/common/ai/depth.c) outside the GUI,
  for comparison with depth_infer.py, and checks the disk cache round trip.

    test_depth_task CONFIGDIR MODEL_ID GRID.f32 W H F_PX_GRID OUT_PREFIX

  the darktable cache directory is CONFIGDIR/cache.
  GRID.f32 is the depth grid as raw float32 RGB, sRGB-encoded 0..1, top row
  first. F_PX_GRID 0 uses the model's focal length. writes OUT_PREFIX.pfm
  (depth), OUT_PREFIX.conf.pfm and prints f_px, f_px_model and the time.

  build: tools/depthfocus/build_test_depth_task.sh
*/

#include "common/darktable.h"
#include "common/ai/depth.h"
#include "ai/backend.h"
#include "control/conf.h"

#include <glib/gstdio.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int _write_pfm(const char *path, const float *a, const int w, const int h)
{
  FILE *f = g_fopen(path, "wb");
  if(!f) return 1;
  fprintf(f, "Pf\n%d %d\n-1.0\n", w, h);
  for(int y = h - 1; y >= 0; y--) fwrite(a + (size_t)y * w, sizeof(float), w, f);
  return fclose(f) != 0;
}

int main(int argc, char **argv)
{
  if(argc != 8)
  {
    fprintf(stderr, "usage: %s CONFIGDIR MODEL_ID GRID.f32 W H F_PX_GRID OUT_PREFIX\n", argv[0]);
    return 2;
  }
  const char *configdir = argv[1], *model_id = argv[2], *grid = argv[3], *prefix = argv[7];
  const int w = atoi(argv[4]), h = atoi(argv[5]);
  const float fpx = atof(argv[6]);

  // the cache goes inside the configdir too, never to ~/.cache/darktable
  gchar *cachedir = g_build_filename(configdir, "cache", NULL);
  char *dt_argv[] = { "test_depth_task", "--configdir", (char *)configdir, "--cachedir", cachedir,
                      "-d", "ai", "-d", "opencl", NULL };
  if(dt_init(9, dt_argv, FALSE, FALSE, NULL))
  {
    fprintf(stderr, "dt_init failed\n");
    return 1;
  }

  const size_t n = (size_t)w * h;
  float *rgb = malloc(sizeof(float) * 3 * n);
  FILE *f = g_fopen(grid, "rb");
  if(!f || fread(rgb, sizeof(float), 3 * n, f) != 3 * n)
  {
    fprintf(stderr, "cannot read %s\n", grid);
    return 1;
  }
  fclose(f);

  int ret = 1;
  dt_ai_environment_t *env = dt_ai_env_init(NULL);
  dt_depth_context_t *ctx = env ? dt_depth_load(env, model_id) : NULL;
  if(!ctx)
  {
    fprintf(stderr, "cannot load model %s\n", model_id);
    goto out;
  }
  printf("provider %s\n", dt_ai_provider_to_string(dt_ai_env_get_provider(env)));

  gint cancel = 0;
  dt_depth_map_t *map = dt_depth_estimate(ctx, rgb, w, h, 3, fpx, &cancel);
  if(!map)
  {
    fprintf(stderr, "estimation failed\n");
    goto out;
  }
  // second run: warm time (session set up)
  dt_depth_map_t *map2 = dt_depth_estimate(ctx, rgb, w, h, 3, fpx, &cancel);
  printf("f_px %.3f f_px_model %.3f time_cold %.3f time_warm %.3f\n", map->f_px, map->f_px_model,
         map->seconds, map2 ? map2->seconds : -1.0);
  dt_depth_map_free(map2);

  char path[4096];
  snprintf(path, sizeof(path), "%s.pfm", prefix);
  _write_pfm(path, map->depth, w, h);
  snprintf(path, sizeof(path), "%s.conf.pfm", prefix);
  _write_pfm(path, map->confidence, w, h);

  // a cancelled request returns nothing
  cancel = 1;
  dt_depth_map_t *none = dt_depth_estimate(ctx, rgb, w, h, 3, fpx, &cancel);
  printf("cancelled run returns %s\n", none ? "a map (wrong)" : "NULL");
  dt_depth_map_free(none);

  // cache round trip on an image id no library uses
  const dt_imgid_t imgid = 2000000000;
  map->hash = 0x0123456789abcdefULL;
  map->full_width = 7 * w;
  map->full_height = 7 * h;
  const gboolean saved = dt_depth_cache_save(map, imgid);
  dt_depth_map_t *back = dt_depth_cache_load(imgid);
  const gboolean same = back && back->width == w && back->height == h && back->hash == map->hash
    && back->full_width == map->full_width && back->f_px == map->f_px
    && back->f_px_model == map->f_px_model && !strcmp(back->model_id, map->model_id)
    && back->has_confidence == map->has_confidence;
  // the depth file holds floats, the confidence 16-bit integers
  double err_depth = 0.0, err_conf = 0.0;
  for(size_t i = 0; back && i < n; i++)
  {
    err_depth = fmax(err_depth, fabs(back->depth[i] - map->depth[i]) / fmax(map->depth[i], 1e-6));
    err_conf = fmax(err_conf, fabs(back->confidence[i] - map->confidence[i]));
  }
  const gboolean close = err_depth == 0.0 && err_conf <= 0.5 / 65535.0 + 1e-7;
  printf("cache round trip: depth relative error %.3g, confidence error %.3g\n", err_depth, err_conf);
  dt_depth_cache_remove(imgid);
  dt_depth_map_t *gone = dt_depth_cache_load(imgid);
  printf("cache save %d, load same metadata %d, within rounding %d, removed %d\n", saved, same, close,
         gone == NULL);
  ret = !(saved && same && close && !gone && !none);
  dt_depth_map_free(back);
  dt_depth_map_free(gone);
  dt_depth_map_free(map);

out:
  dt_depth_free(ctx);
  if(env) dt_ai_env_destroy(env);
  free(rgb);
  dt_cleanup();
  return ret;
}
