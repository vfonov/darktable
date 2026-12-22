# deblur: LaKDNet defocus and motion deblurring in darktable

Single-image defocus or motion deblurring with the LaKDNet ONNX exports
(the model decides which), in two places:

- **deblur module** (darkroom, group "correct"/"effects"): runs the model on
  the module input once, keeps the result, and blends it with strength,
  darktable's blending and drawn or parametric masks.
- **deblur tab of neural restore** (lighttable): batch processing of the
  selected images into new files (`<name>_deblur.dng` for raws,
  `<name>_deblur.tif` otherwise), like the denoise and upscale tabs.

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
overflows there for these checkpoints (`models/lakdnet/export/HANDOFF.md`, motion section).
The RealBlur-R checkpoints (`train_on_realr_*`) are not installable: they
expect linear raw-developed input (image means 0.02 to 0.08), and the
deblur task always converts its input to the sRGB encoding.

dpdd-l is recommended since deblur runs right after demosaic: on the
three test images it sharpens edges as much as lfdpdd-s but adds little
texture to flat areas (high-pass energy 1.1 to 1.2x the original, against
3 to 3.6x for lfdpdd-s, which lays a fine checker pattern over walls). It
takes about 1.6x as long. The script reads the ONNX files from `models/lakdnet`
at the top of the source tree (`LAKDNET_MODELS` overrides, with several
directories separated by `:`), writes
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

`install_model.sh` adds the measured memory of the model, in MB:

```json
"memory_mb": { "exact": [250, 6100], "off": [250, 3800] }
```

`[base, per megapixel of tile]` for ONNX Runtime's CPU memory arena grown
by what each request needs ("exact") and with no arena ("off"). Before it
runs the model, darktable picks the first of: the 1024 tile with the exact
arena; the same without an arena (same result, about twice the time on the
CPU); tiles of 896 down to 512 without an arena (each tile sees less of the
image). It takes the first whose estimate, plus the result buffer, leaves
1.5 GB of the system's free memory, and otherwise refuses with a message
(`-d ai` logs the choice). If a run fails, it tries once more a step down.
The numbers are the peak RSS of `test_deblur_task` on one tile of 512, 768
and 1024 px with the CPU provider, less the 40 MB of the process before
the model loads (ORT's default arena, doubling its chunks, took 7.5 GB for
lfdpdd-s at 1024). A model without them gets those of the largest export.
`DT_AI_FREE_MEMORY_MB` in the environment replaces the free memory, to
test this.

### CoreML (macOS)

The exported models have dynamic height and width. ONNX Runtime's CoreML
provider splits them into 487 partitions and runs out of memory: on a
32 GB Mac the process stayed under 8 GB while macOS counted over 100 GB
for it and killed it, also with 512 px tiles. In MLProgram format CoreML
refuses them ("unbounded dimension").

`make_coreml_copy.py` therefore makes a copy of each export with the
input fixed at 1024x1024, simplified with onnxslim, which folds the
shape arithmetic. CoreML runs that in 4 partitions, in MLProgram
format, at 5.2 s per 1024 px tile for dpdd-l on a 32 GB Mac (8.5 GB in
Activity Monitor). The copies are made once, wherever onnx and onnxslim
are installed, and kept next to the exports:

    tools/deblur/make_coreml_copy.py \
        models/lakdnet/train_on_dpdd_l/lakdnet_train_on_dpdd_l_fp32.onnx \
        models/lakdnet/train_on_dpdd_l/lakdnet_train_on_dpdd_l_fp32_coreml1024.onnx

They compute the same as the exports (max difference 0 on CUDA, all
fp32 and fp16 checkpoints). The int8 exports have none. On macOS (or
with `--coreml`) the installer installs a model's copy as
`model_coreml.onnx`, for the models named on its command line only,
copied or symlinked like `model.onnx`; it converts nothing itself.

config.json then has:

- `"coreml_model": "model_coreml.onnx"`: ONNX Runtime runs this file,
  and only this, on CoreML; `model.onnx` (the neural restore preview,
  for example) runs on the CPU provider there.
- `"coreml_input_size": 1024` and `"memory_mb": {"coreml": [500, 7700]}`:
  the CoreML copy is the first rung of the memory plan. When it does
  not fit, darktable falls back to `model.onnx` on the CPU and its
  ladder. The CoreML figure was measured for dpdd-l only.
- `"coreml_format": {"model_coreml": "MLProgram"}`.

The tiler pads every tile to 1024x1024 for the copy, so images smaller
than a tile are mirrored up to it; on a 900x600 image the result
differs from `model.onnx` by 3 on average where deblur changes it by
134. The fixed copy brings nothing on the CPU or CUDA (same speed, 60%
more memory on the CPU), so those keep `model.onnx`.

Without a copy (int8, `--no-coreml`, or none next to the export),
config.json gets `"skip_providers": ["CoreML"]` instead: ONNX Runtime's
CPU provider runs the model on macOS. Unlike `cpu_only`, which keeps
CoreML on its CPU compute units, a skipped provider never loads the
model. Models installed before this need installing again.

## Copy to another machine

With the source tree (and its `models/lakdnet` export) on that
machine, run there:

```bash
tools/install_ai_models.sh                              # list the models, and which are installed
tools/install_ai_models.sh dpdd-l lfdpdd-s              # into ~/.local/share/darktable/models
tools/install_ai_models.sh dpdd-l --to /some/models/dir # where plugins/ai/models_path points
```

The same script installs the depth models (`tools/depthfocus/README.md`).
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
with progress bar and cancel). It sits right after demosaic and the hidden
demosaicscale (iop order 8.7) and is a fence: the model sees the white-balanced linear camera RGB of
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

Duplicating an image gives the duplicate the result of the original. The
two names are hard links to the same file, so this takes no extra disk
space; where the file system has no hard links, and on Windows, the file
is copied. Recomputing one of them does not change the other.

**strength** blends from the module input (0 %) to the model result
(100 %). The usual blending applies on top, with drawn and parametric
masks. Raster masks of other modules are not available: every module that
writes one comes later in the pipe, and `dt_dev_get_raster_mask()`
(`src/develop/pixelpipe_hb.c`) ignores a mask from a later module. That
includes the depth-range mask of depthfocus (order 24.2), so deblur
cannot be limited to a depth range; depthfocus cannot be moved in front
of it, since deblur is a fence.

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
tools/deblur/work/dt-config lfdpdd-s dpdd-l`). Python: numpy,
Pillow, tifffile, opencv; `compare_infer.py` also onnxruntime and the
export's `infer_onnx.py` (`LAKDNET_SCRIPTS`).

| what | command |
|---|---|
| task code vs `infer_onnx.py` | `tools/deblur/build_test_deblur_task.sh`, then `compare_infer.py IMAGE --crop X Y W H [--tile 512 --overlap 64]` |
| comparison sheets | `run_sheets.py all` (images: `DEBLUR_TEST_IMAGES`, default `test-images` next to the source tree; crops: `crops.json`) |
| tile seams | `seam_check.py IMAGE --crop X Y 2048 1536 --out DIR` |
| darkroom vs export | `darkroom_check.py RAW RESULT.deblur.tif` (Xvfb, xdotool, ImageMagick) |
| CPU time and memory | `maxrss.py darktable-cli RAW on.xmp out.jpg --core --configdir C --conf plugins/darkroom/deblur/compute_on_export=TRUE --conf plugins/ai/provider=CPU -d perf -d ai` |
| XMP for tests | `make_xmp.py OUT.xmp [--strength S] [--off]` |

The sheets are in `work/sheets/index.html`.

## Numbers

The darkroom, time and sheet results below were measured while the module
still sat after the tone mapper (order 46.8); the agreement and seam
numbers test the task code, which did not change with the move. The
motion rows are from the current position.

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

About 15 cores busy throughout (CPU time / wall = 15.3). These runs used ONNX
Runtime's default arena, before the memory planning of the install
section. With the exact arena, lfdpdd-s took 1653 s (two builds ran
alongside) with a peak RSS of 6.3 GB.

**Comparison sheets** (`work/sheets/index.html`): DSC00057 (Sony, 50 mm
f/2, people at 9 m), DSCF5282 (Fuji, 27 mm f/4.5, sunset with a defocused
railing and chair in front), DSCF5411 (Fuji, 27 mm f/2.8, people at 6.5 m,
shelves and wall behind); original, 50 % and 100 % for lfdpdd-s and
dpdd-l, four crops each.

## Workarounds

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
- The model runs once on the whole image at full resolution: 5 to 7 GB of
  memory for the model at its 1024 tile (see the install section for less),
  and minutes on the CPU. Changing anything before the module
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
| `src/common/iop_order.c` | deblur at 8.7, right after demosaic and demosaicscale, in all module orders |
| `src/libs/neural_restore.c` | the deblur tab |
| `src/common/ai/restore_raw_linear.c`, `.h` | `dt_restore_source_rec2020()`: the unprocessed image in linear Rec2020, for the tab |
| `src/imageio/imageio_dng.c`, `.h` | LinearRaw DNGs as deflated half floats (also used by raw denoise) |
| `data/darktableconfig.xml.in` | preference "deblur: compute on export if missing" |
