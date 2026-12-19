# deblur: LaKDNet defocus and motion deblurring in darktable

Single-image defocus or motion deblurring with the LaKDNet ONNX exports
(the model decides which), in two places:

- **deblur module** (darkroom, group "correct"/"effects"): runs the model on
  the module input once, keeps the result, and blends it with strength,
  darktable's blending and drawn, parametric or raster masks, for example the
  depth-range mask of the depthfocus module.
- **deblur tab of neural restore** (lighttable): batch processing of the
  selected images into new TIFFs (`<name>_deblur.tif`), like the denoise and
  upscale tabs.

Both run the AI task `deblur` through the same code (`src/common/ai/restore*.c`);
the model is chosen in the neural restore deblur tab or in preferences > AI.

For private use; the models are AGPL-3.0 (see [licences](#licences)).

## Install

Build darktable with AI support (`-DUSE_AI=ON`). A build-tree binary needs
darktable's ONNX Runtime named explicitly:

```bash
export DT_ORT_LIBRARY=$PWD/build-container/_deps/onnxruntime/lib/libonnxruntime.so.1.24.4
```

Install the checkpoints into a configdir:

```bash
tools/deblur/install_model.sh CONFIGDIR dpdd-l lfdpdd-s     # recommended + runner-up
tools/deblur/install_model.sh --active CONFIGDIR lfdpdd-s    # also make it the active model
tools/deblur/install_model.sh --copy CONFIGDIR dpdd-l        # copy model.onnx instead of a symlink
```

| name | shown in darktable | model id | checkpoint | file |
|---|---|---|---|---|
| `dpdd-l` | real photos, l-32bit | `deblur-lakdnet-dpdd-l` | train_on_dpdd_l, fp32 (recommended) | 149 MB |
| `lfdpdd-s` | synthetic + real photos, s-32bit | `deblur-lakdnet-lfdpdd-s` | train_on_lfdpdd_s, fp32 (runner-up: faster, smaller) | 70 MB |
| `lfdpdd-s-fp16` | synthetic + real photos, s-16bit | `deblur-lakdnet-lfdpdd-s-fp16` | train_on_lfdpdd_s, fp16 | 37 MB |
| `lfdpdd-s-int8` | synthetic + real photos, s-8bit | `deblur-lakdnet-lfdpdd-s-int8` | train_on_lfdpdd_s, int8 weights | 21 MB |
| `dpdd-s` | real photos, s-32bit | `deblur-lakdnet-dpdd-s` | train_on_dpdd_s, fp32 | |
| `lfdof-s` | synthetic, s-32bit | `deblur-lakdnet-lfdof-s` | train_on_lfdof_s, fp32 | |
| `realj-s` | motion blur, real photos, s-32bit | `deblur-lakdnet-realj-s` | train_on_realj_s, fp32 | 68 MB |
| `realj-s-fp16` | motion blur, real photos, s-16bit | `deblur-lakdnet-realj-s-fp16` | train_on_realj_s, fp16 | 36 MB |
| `realj-l` | motion blur, real photos, l-32bit | `deblur-lakdnet-realj-l` | train_on_realj_l, fp32 | 146 MB |
| `realj-l-fp16` | motion blur, real photos, l-16bit | `deblur-lakdnet-realj-l-fp16` | train_on_realj_l, fp16 | 75 MB |

"real photos" is DPDD (pairs of real photos, wide open and stopped down),
"synthetic" LFDOF (defocus rendered from light-field captures), "synthetic +
real photos" LFDOF fine-tuned on DPDD; l and s are the large (38.4 M
parameters) and small (17.7 M) networks.

The `realj` models remove camera shake instead of defocus: same network
with 7x7 instead of 9x9 kernels, trained on RealBlur-J (camera-JPEG pairs
of real shaken and steady shots). They take sRGB-encoded input like the
defocus models and use the same tiling (1024/128), so they run through
the same task, module and tab; pick one as the deblur model. Their fp16
files keep the LayerNorm layers in fp32: a plain fp16 conversion
overflows there for these checkpoints (export HANDOFF.md, motion section).
The RealBlur-R checkpoints (`train_on_realr_*`) are not installable: they
expect linear raw-developed input (image means 0.02 to 0.08), and the
deblur task always converts its input to the sRGB encoding.

dpdd-l is recommended since deblur runs right after demosaic: on the
three test images it sharpens edges as much as lfdpdd-s but adds little
texture to flat areas (high-pass energy 1.1 to 1.2x the original, against
3 to 3.6x for lfdpdd-s, which lays a fine checker pattern over walls). It
takes about 1.6x as long. The script reads the ONNX files from `models/lakdnet`
and then `LaKDNet/models/lakdnet` at the top of the source tree (the
motion exports are only in the latter; `LAKDNET_MODELS` overrides, with
several directories separated by `:`), writes
`CONFIGDIR/models/<model id>/config.json` from each checkpoint's
`model_meta.json` (task `deblur`, licence, source and commit, checkpoint,
weights URL, tiling) and sets in `CONFIGDIR/darktablerc`: the models path,
AI enabled, and the active deblur model if none is set (or with
`--active`). It refuses `~/.config/darktable`; `--models-dir DIR` installs
into a models directory only.

The tiling comes from `config.json`, `attributes`:

```json
"input_sizes": [1024], "overlap": 128, "pad_multiple": 8, "tile_blend": "linear"
```

as `model_meta.json` specifies: tiles of 1024 with 128 px overlap, the last
tile flush with the edge, linear weight ramps, reflect padding of the
bottom and right edge to a multiple of 8. The keys are optional for the
other tasks, which keep their behaviour when they are absent.

## Copy to another machine

With the source tree (and its `models/lakdnet` or
`LaKDNet/models/lakdnet` export) on that
machine, run there:

```bash
tools/deblur/deploy_models.sh                              # list the models, and which are installed
tools/deblur/deploy_models.sh dpdd-l lfdpdd-s              # into ~/.local/share/darktable/models
tools/deblur/deploy_models.sh dpdd-l --to /some/models/dir # where plugins/ai/models_path points
```

The ONNX files are copied, not linked. Then choose the model in the
neural restore deblur tab or in preferences > AI.

## Switch models

The "model" combobox of the neural restore deblur tab lists the installed
deblur models; it sets the active model of task "deblur", the same setting
as preferences > AI, so the deblur module uses it too. The tab reloads the
model and reruns its preview. The module keeps its result and says
"recompute to use the model selected in preferences" until it is
recomputed; exports keep using the stored result.

## Use

**Darkroom module "deblur".** Press **deblur**: the module renders its input
for the whole image at full resolution and runs the model (a background job
with progress bar and cancel). It sits right after demosaic (iop order
8.5) and is a fence: the model sees the white-balanced linear camera RGB of
a raw, or the file's pixels of other images, before any denoising,
sharpening or blur, converted to the sRGB encoding (see [How it
works](#how-it-works)). The status line gives model and time, and "out of
date" when anything before the module has changed since (press
**recompute**). The result is kept

- next to the image as `<image>.deblur.tif` (`<image>_01.<ext>.deblur.tif`
  for a duplicate, `.deblur-<n>.tif` for the module instance n), or in
  `<cachedir>/deblur-<hash of the library path>.d/` where the image folder
  is not writable;
- as the residual (model output minus input) in 3 x 16 bit, deflate: 95 to
  135 MB for a 26 to 33 MP image.

**strength** blends from the module input (0 %) to the model result
(100 %). The usual blending applies on top. To deblur only a depth range:

1. depthfocus: mask = "depth range", near/far/feather in metres; opacity
   0 % in its blending so that the image is not refocused, and a
   **parametric mask** in its blending (any, it is fully transparent at
   0 %). See [workarounds](#workarounds) for why.
2. deblur: blending > raster mask > "depthfocus: depth range" (invert for
   everything outside the range).

depthfocus at 0 % opacity does not make the deblur result out of date: a
module blended "normal" at 0 % opacity passes its input through and is left
out of the input hash.

Export uses the stored result, out of date or not, as the darkroom shows it.
Without one the module leaves the image unchanged and logs a warning,
unless preferences > darkroom > "deblur: compute on export if missing" is
set (darktable-cli: `--conf plugins/darkroom/deblur/compute_on_export=TRUE`).

**Neural restore, tab "deblur".** Select images in the lighttable, set
**strength** and press **process**: each image is deblurred from its
unprocessed source (no edits applied) and written as `<name>_deblur.dng`
(LinearRaw, half float) for raws or `<name>_deblur.tif` for other images,
and imported. The preview runs the model on a crop of a
reduced export, where defocus is smaller than at full size: it shows less
than the full-size result. Strength is a plain blend there too (denoise uses
its wavelet detail recovery instead, which would bring the blur back).

## How it works

- Colour: as denoise. The working-profile input is converted to sRGB
  (clamped to 0..1, sRGB curve). Pixels outside the sRGB gamut (with a 1 %
  margin) keep their input value when "preserve wide gamut" is on (the
  default; the module always uses it): they are not deblurred.
- Tiling (`src/common/ai/restore_rgb.c`, `_process_tiled_linear`): the
  tiles are blended in the model's sRGB-encoded space, as `infer_onnx.py`
  does, and converted back to the working profile per finished row.
  The crop-style tiling of the other tasks is unchanged.
- Caching: the module keeps three results in memory and one file per
  image and instance. The input hash covers operation, instance, order,
  parameters and blending of every enabled module before deblur in the
  history.
- In a reduced pipe (darkroom zoomed out, thumbnails, reduced exports) the
  module adds the box mean of the full-size residual over each output
  pixel; at 100 % it adds the residual pixel by pixel.

## Tests

All scripts resolve paths relative to `tools/deblur/` and write to
`tools/deblur/work/` (ignored by git). They need the configdir
`work/dt-config` with the models installed (`install_model.sh
tools/deblur/work/dt-config lfdpdd-s dpdd-l`) and, for the depth mask, the
UniDepth model of depthfocus (`tools/depthfocus/install_model.sh
--configdir tools/deblur/work/dt-config unidepth-l`). Python: numpy,
Pillow, tifffile, opencv; `compare_infer.py` also onnxruntime and the
export's `infer_onnx.py` (`LAKDNET_SCRIPTS`).

| what | command |
|---|---|
| task code vs `infer_onnx.py` | `tools/deblur/build_test_deblur_task.sh`, then `compare_infer.py IMAGE --crop X Y W H [--tile 512 --overlap 64]` |
| comparison sheets | `run_sheets.py all` (images: `DEBLUR_TEST_IMAGES`, default `test-images` next to the source tree; crops and depth ranges: `crops.json`) |
| tile seams | `seam_check.py IMAGE --crop X Y 2048 1536 --out DIR` |
| darkroom vs export | `darkroom_check.py RAW RESULT.deblur.tif` (Xvfb, xdotool, ImageMagick) |
| CPU time and memory | `maxrss.py darktable-cli RAW on.xmp out.jpg --core --configdir C --conf plugins/darkroom/deblur/compute_on_export=TRUE --conf plugins/ai/provider=CPU -d perf -d ai` |
| XMP for tests | `make_xmp.py OUT.xmp [--strength S] [--depth-mask NEAR FAR FEATHER [--invert]] [--off]` |

The sheets are in `work/sheets/index.html`.

## Numbers

Machine: 16 threads, 31 GB RAM, RTX 3090. darktable's bundled ONNX Runtime
1.24.4 has the CPU provider only; GPU numbers use the ONNX Runtime 1.32 of
the Python environment (`DT_ORT_LIBRARY`, CUDA).

**Agreement with `infer_onnx.py`** (same input pixels; float):

| input | tiling | max abs difference |
|---|---|---|
| DSC00219 crop 517x301 | 1 tile, padded | 1.1e-6 |
| crop 512x512 | 1 tile of 512 | 2.3e-6 |
| crop 1100x700 | 3x2 tiles of 512, overlap 64 | 2.1e-6 (before blending in sRGB space: 5.5e-3) |
| darktable-cli export, 1200x800, 16 bit | 2 tiles of 1024 | 0.18/255 (mean 0.0035/255; restoration itself: mean 4.2/255) |

CPU vs CUDA export of the same 1200x800 image: max 0.26/255.

Motion models, RealBlur-J input frame scene017-9 (671x763, 8 bit),
darktable's ORT 1.24.4 CPU against `infer_onnx.py` (ORT 1.32):

| model | tiling | max abs difference | restoration (mean) |
|---|---|---|---|
| realj-s | 1 tile of 1024, padded | 4.8e-7 | 3.8/255 |
| realj-l-fp16 | 2x2 tiles of 512, overlap 64 | 0.12/255 (mean 0.0005/255) | 3.4/255 |

The fp16 difference comes from fp16 kernels that differ between the two
ONNX Runtime versions. darktable-cli export of the same frame with
realj-s at 100 %, scored against its sharp RealBlur-J target (unaligned
PSNR): 32.31 dB with deblur off (identical to the input), 33.88 dB with
it on; 20 s for the model on 16 CPU threads.

**Tile seams** (`seam_check.py`, tiled 1024 vs one tile over a 2048x1536
crop, x/255):

| crop | overlap | max | mean within 4 px of tile edges | mean elsewhere |
|---|---|---|---|---|
| DSC00057 | 128 | 5.9 | 0.092 | 0.049 |
| DSC00057 | 0 (control) | 21.9 | 0.80 | 0.088 |
| DSCF5411 | 128 | 12.3 | 0.145 | 0.081 |
| DSCF5411 | 0 (control) | 40.1 | 0.89 | 0.138 |
| DSCF5282 | 128 | 35.7 | 0.055 | 0.050 |
| DSCF5282 | 0 (control) | 42.3 | 0.45 | 0.067 |

With overlap 0 the difference image shows lines at the tile edges; with
128 it shows none: the differences spread over the overlap band and follow
image edges (each tile sees less context than one big pass). The 35.7 is on
the outline of a strongly defocused chair against bright water. Difference
images: `work/seams/`.

**Darkroom vs export** (`darkroom_check.py`, DSCF5411, lfdpdd-s):

- 100 %: the darkroom screenshot (900x600 centre) equals the full-size PNG
  export at the same place, deblur on and off: difference 0.
- reduced (export at 1600 px, 26 %, the module's box-mean path) vs the
  full-size export resized: contribution of deblur (on - off) mean
  2.25/255 vs 2.21/255, mean difference 1.0/255, p99 12/255, correlation
  0.53. The 25 % preview is an approximation: the modules after deblur are
  not linear, and the resampling differs.

**GUI, by hand** (Xvfb, 1200x800 JPEG, lfdpdd-s, CPU):

- neural restore, deblur tab: the preview renders; moving strength to 50 %
  redraws it without a new inference; process writes `<name>_deblur.tif`
  (linear Rec2020, 16 bit) and imports it. Against the module's exports
  (off and 100 %, converted to linear Rec2020) the 50 % file is the
  midpoint: fitted strength 0.50003, mean difference < 1e-5.
- darkroom: the deblur button switches the module on, runs in the
  background (toast "deblur: rendering image"), writes
  `<image>.deblur.tif` and turns into "recompute".

**Integration tests** (`src/tests/integration`, `./run --no-deltae
--disable-opencl`; colour-science is not installed here, so light check
only): 80 of 182 NOK with this work, 79 on the base commit built without
it. The two that differ are unstable on both builds: 0168 passes when run
again, and 0103 flips between two outputs from run to run with either
binary.

**Depth mask** (DSC00057, people at about 9 m, range 7.5 to 11 m, feather
0.5, lfdpdd-s; mean |difference| /255 of full-size JPEGs):

| region (depth) | deblur 100 % vs off | masked vs off | masked vs deblur 100 % |
|---|---|---|---|
| 8 to 10.5 m (inside) | 2.85 | 2.85 | 0.22 |
| above 12 m (outside) | 3.03 | 0.00 | 3.03 |
| below 6.5 m (outside) | 3.23 | 0.00 | 3.23 |

**Time and memory.**

CUDA (RTX 3090, ORT 1.32), whole image, from the result files:

| image | size | lfdpdd-s | dpdd-l |
|---|---|---|---|
| DSC00057.ARW | 7032x4688, 33 MP | 64 s | 105 s |
| DSCF5282.RAF | 6240x4160, 26 MP | 46 s | 109 s |
| DSCF5411.RAF | 6240x4160, 26 MP | 49 s | 111 s |

CPU (darktable's bundled ORT 1.24.4, provider CPU, 16 threads), DSCF5411.RAF
26 MP, one `darktable-cli` export with the result computed on export. "deblur"
is the `[deblur]` line of `-d perf`; wall, CPU and peak RSS are for the whole
process, from `maxrss.py`:

| model | deblur | export wall | CPU time | peak RSS |
|---|---|---|---|---|
| lfdpdd-s | 1467 s (24.5 min) | 1476 s | 22616 s | 12.7 GB |
| dpdd-l | 2509 s (41.8 min) | 2518 s | 38604 s | 14.8 GB |

About 15 cores busy throughout (CPU time / wall = 15.3). Plan for 16 GB of
free memory for a 26 MP image on the CPU.

**Comparison sheets** (`work/sheets/index.html`): DSC00057 (Sony, 50 mm
f/2, people at 9 m), DSCF5282 (Fuji, 27 mm f/4.5, sunset with a defocused
railing and chair in front), DSCF5411 (Fuji, 27 mm f/2.8, people at 6.5 m,
shelves and wall behind); original, 50 %, 100 % and 100 % with the depth
mask for lfdpdd-s and dpdd-l, four crops each.

## Workarounds

- **depthfocus raster mask needs a parametric mask.** depthfocus does not
  set `IOP_FLAGS_WRITE_RASTER` (`src/iop/depthfocus.c`, `flags()`). With its
  blending "uniformly", `dt_dev_get_raster_mask()`
  (`src/develop/pixelpipe_hb.c`) treats it as not writing raster masks and
  the consumer gets an empty mask: deblur then changes nothing. Any drawn
  or parametric mask in depthfocus's blending avoids it (`make_xmp.py`
  enables an all-pass parametric one). A one-line fix in depthfocus is
  pending a decision.
- Build-tree binaries need `DT_ORT_LIBRARY` (above); NVIDIA OpenCL crashes in
  the test container, so the tests run with `--disable-opencl`.

## Licences

- LaKDNet code and weights: AGPL-3.0 (the repository's LICENSE; no separate
  terms for the weights), https://github.com/lingyanruan/LaKDNet, commit
  0c6b262cd84b; weights from https://lakdnet.mpi-inf.mpg.de/. Paper:
  https://arxiv.org/abs/2302.02234. Each `config.json` records licence,
  source, checkpoint and weights URL.
- darktable: GPL-3.0-or-later.

Keep both private: the models and this integration are not to be
published.

## Limitations

- Heavy blur cannot be recovered. The network sharpens what is mildly
  defocused; strongly defocused objects stay soft (the railing in front in
  DSCF5282 is unchanged by both checkpoints).
- It invents structure; check faces, hair and text. In
  `work/sheets/detail_2x.jpg` (2x, original / lfdpdd-s / dpdd-l: a light
  fixture and a framed calligraphy in DSCF5411, a hand in DSC00057):
  both draw a second contour beside the frame and the fixture; the small
  characters become blotchy strokes, no more legible than before; dpdd-l
  lays a worm-like texture over flat walls and gives dark areas and water
  a grain (DSCF5282). Skin and fingers look plausible with both. Over the
  whole image the change is a mean of 2.6 to 3/255.
- Pixels outside sRGB (1 % margin) are passed through, not deblurred, so
  saturated colours can stay soft next to deblurred neighbours. Unlike
  denoise, the per-pixel pass-through is not smoothed over 5x5.
- The model runs once on the whole image at full resolution: about 7 GB of
  memory, and minutes on the CPU. Changing anything before the module
  marks the result out of date; it is not recomputed by itself.
- Drawn shapes of modules before deblur are not part of the input hash: a
  moved spot in retouch does not mark the result out of date.
- The result files are large (95 to 135 MB per 26 to 33 MP image) and are
  written next to the images.
- Tiling changes the result near tile overlaps on strongly blurred edges
  (up to 36/255 against one pass over the whole image), as in
  `infer_onnx.py`.
- The neural restore preview runs on a reduced export, so it shows less
  deblurring than the full-size output.
- Single-view checkpoints only; the dual-pixel models are not supported.
- Motion: only the RealBlur-J checkpoints (see [Install](#install)). They
  are trained on about 0.5 MP frames, so on a 26 MP image the same shake
  spans many more pixels than in training; tested only on RealBlur-J
  frames, not yet on full-size photos with camera shake. The module sits
  where the defocus models need it; nothing was tuned for motion blur.

## Changes outside tools/deblur

| file | change |
|---|---|
| `src/common/ai/restore_common.h` | tile overlap, pad multiple and blend mode in the restore context |
| `src/common/ai/restore.c`, `restore.h` | task `deblur`; optional `overlap`, `pad_multiple`, `tile_blend` from config.json |
| `src/common/ai/restore_rgb.c` | linear-ramp tiling in the model's encoding (`tile_blend: linear`); the crop tiling of the other tasks is unchanged |
| `src/iop/deblur.c`, `src/iop/CMakeLists.txt` | the module (built with `USE_AI`) |
| `src/common/iop_order.c` | deblur at 8.5, right after demosaic, in all module orders |
| `src/libs/neural_restore.c` | the deblur tab |
| `src/common/ai/restore_raw_linear.c`, `.h` | `dt_restore_source_rec2020()`: the unprocessed image in linear Rec2020, for the tab |
| `src/imageio/imageio_dng.c`, `.h` | LinearRaw DNGs as deflated half floats (also used by raw denoise) |
| `data/darktableconfig.xml.in` | preference "deblur: compute on export if missing" |
