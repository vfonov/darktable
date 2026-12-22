# depthfocus

Depth-based refocusing for darktable: a thin lens that can be tilted and
swung, applied to a metric depth map estimated by an AI model (Depth Pro or
UniDepth V2), with occlusion-aware bokeh and a depth raster mask.

This directory holds the tools, tests and notes; the module itself is

| file | contents |
|---|---|
| `src/iop/depthfocus.c` | the processing module (GUI, pixelpipe) |
| `src/iop/depthmask.c` | the depth mask module: a raster mask of a distance range |
| `src/develop/depth_map.{c,h}` | the depth map of an image for the modules that use one: estimation job, cache, model choice |
| `src/iop/depthfocus_core.h` | optics and renderer, plain C99, shared with the tools |
| `src/iop/depthfocus_cl.h` | host side of the OpenCL renderer, shared with `test_cl.c` |
| `data/kernels/depthfocus.cl` | OpenCL kernels |
| `src/common/ai/depth.{c,h}` | the AI task `depth`: inference, pre/post-processing, depth files |

Paths in this file are relative to the top of the source tree unless they
start with `tools/depthfocus`.

## Build

Both modules need darktable's AI backend and are only built with it:

    ./build.sh --enable-ai            # or cmake -DUSE_AI=ON ...

OpenCL is optional; without it they run on the CPU. After changing
`data/kernels/depthfocus.cl` or `programs.conf`, run cmake's configure step
again (`cmake <build dir>`): kernel files are copied into the build tree at
configure time only.

## Installing a depth model

Depth Pro (fp16 and fp32) can be downloaded in preferences > AI: select
"depth pro fp16" or "depth pro fp32" and click "download / update
selected". The UniDepth models are for local use and are not in darktable's
model list (`data/ai_models.json`).

`tools/depthfocus/install_model.sh` packages all of them
into a darktable models directory: a folder per model with the ONNX files
and a `config.json` that darktable needs, so install with the script rather
than by copying files.

    # into your darktable models directory; the module lists it in
    # "depth model". tools/install_ai_models.sh does the same for the depth
    # and the deblur models, and without arguments lists them
    tools/install_ai_models.sh depthpro unidepth-s

    # into a throwaway test configdir (default tools/depthfocus/work/dt-config);
    # this also sets plugins/ai/models_path and enables AI in its darktablerc
    tools/depthfocus/install_model.sh depthpro unidepth-s

| MODEL | darktable model id | source |
|---|---|---|
| `depthpro` | `depth-depthpro` | onnx-community/DepthPro-ONNX (Apple ASCL), downloaded to `models/depthpro-onnx` if missing |
| `depthpro-fp16` | `depth-depthpro-fp16` | same, fp16 graph |
| `unidepth-s`, `-b`, `-l` | `depth-unidepth-v2-small`, `-base`, `-large` | UniDepth V2 ViT-S/B/L exports (CC BY-NC 4.0) in `models/unidepth-v2/vit{s,b,l}/` |

The script header lists which export file becomes which model file.
`DEPTHPRO_SRC` and `UNIDEPTH_SRC` override the source directories.

`config.json` also gets the measured peak memory of one estimate,
`"memory_mb": { "default": [MB, 0], "off": [MB, 0] }`, with ONNX
Runtime's default CPU arena and with none (CPU provider, from 2.2 GB for
UniDepth-S fp32 to 14.4 GB for Depth Pro fp32; 1.25 to 7.9 GB without the
arena, about 1.3 to 1.5 times slower). darktable estimates with the
default arena if that leaves 1.5 GB of the system's free memory, else
without one, and otherwise refuses with a message (`-d ai` logs the
choice; `DT_AI_FREE_MEMORY_MB` replaces the free memory, to test it).

The models directory is `~/.local/share/darktable/models` unless the hidden
darktablerc key `plugins/ai/models_path` says otherwise (there is no GUI
field for it).

The model is chosen in the module ("depth model", above "estimate depth"),
not in preferences > AI: the list holds every installed depth model, and
the choice applies to the next estimation of any image and to exports that
estimate (darktablerc key `plugins/darkroom/depthfocus/model`). Until a
model is chosen there, or when the chosen one is no longer installed, the
module uses UniDepth V2 (large, then base, then small) and otherwise the
first installed depth model. The active "depth" model in preferences > AI
is not used. A depth already estimated keeps its model until it is
recomputed; the status line says so when it differs from the selection.

## Using the module

"depth focus" works on scene-referred linear data after the geometry
modules (lens correction, rotation, perspective) and before crop.

1. **estimate depth.** Runs the model on the module input of the whole
   image in a background job (Depth Pro: about 1.7 s on an RTX 3090 with
   CUDA, about 50 s on a 16-thread CPU). The result is saved with a hash
   of the geometry modules before the module, see "Where the depth is
   stored" below. If those change, the status says "depth out of date" and
   the old depth is still used until you press "recompute depth".
2. **focus.** Set the focus distance, or use "click to focus" and click the
   subject. "focus plane" takes three clicks and solves tilt, swing and
   focus for the plane through those points, for example the ground.
   Tilt and swing (up to 15 degrees) can also be set by hand: a negative
   tilt with a nearby plane gives the "miniature" look.
3. **lens.** Focal length and sensor width default to the image's EXIF
   (sensor width from the crop factor). They set the blur size together with
   the f-number, which goes down to f/0.1. The blur grows with
   focal length squared over f-number and sensor width: to make a phone
   picture look like a 50 mm f/1.2, set 50 mm, 36 mm and f/1.2, or keep the
   phone's values and lower the f-number.
4. **depth scale** multiplies the estimated depth. The models' metric scale
   is not reliable (see the validation section); this is the knob for that.
5. **bokeh:** aperture blades and rotation (0: round), cat's eye
   (vignetted bokeh toward the corners), highlight boost and threshold
   (clipped highlights bloom into brighter discs).
6. **quality:** edge refinement (aligns depth edges with image edges),
   depth layers (more separates overlapping objects better, costs time),
   maximum blur (fraction of the long side; also the module's tiling
   overlap).
7. **mask:** a raster mask from the depth range or from the distance to the
   focus plane, feathered, for modules later in the pipe to use. The module
   is not tiled while the mask is on, so it needs memory for the whole
   image.
8. **views** (darkroom only): image, depth map with a distance legend, and
   "in focus", which tints what lies within the depth of field (circle of
   confusion: image diagonal / 1500).

The info line shows focus, lens, depth of field or, with tilt, the hinge
distance and plane angle.

Exports use the cached depth, also when it is out of date, so that they
match the darkroom; they log `[depthfocus] image N: depth out of date
(geometry changed since it was estimated), rendered with it as in the
darkroom`. With no depth at all depthfocus leaves the image unchanged,
depth mask gives an empty mask, and
`[depthfocus] image N: no depth, module skipped` is logged, unless the
preference `plugins/darkroom/depthfocus/estimate_on_export` (darkroom >
modules, default off) is set; then the export estimates it first.

### The depth mask module

"depth mask" leaves the image unchanged and only publishes a raster mask of
a distance range, for the modules after it. It uses the same depth map as
depthfocus: the depth is estimated once per image, from either module. Pick
the mask in the other module under blending > raster mask.

- **near and far distance:** the mask covers what lies between them. A near
  distance of 0 or a far distance at the maximum (1000 m, infinity) leaves
  that end open.
- **near and far fade:** the width of each transition in stops (1 EV is a
  factor of two in distance), centered on the distance, where the opacity
  is 50%. 0 makes a hard edge.
- **pick near** and **pick far:** click on the image to set that distance to
  the depth there; right-click to stop.
- **edge refinement** and **depth scale** as in depthfocus.
- **views** (darkroom only): image, depth map with a distance legend, and the
  mask.

The module sits right before exposure, so that exposure and all later
modules can use the mask; white balance, denoise and lens correction cannot.
In the legacy module order (edits from before darktable 3.0) exposure runs
before the geometry modules and the depth mask after them: there exposure
cannot use the mask either. Several instances give several masks. The module
is not tiled, so it needs memory for the whole image while a mask is in use.
Without a depth map the mask is empty and the masked module has no effect.

### Where the depth is stored

Next to the image, as two TIFFs named like its XMP sidecar
(`DSCF5299.RAF.depth.tif`; `DSCF5299_01.RAF.depth.tif` for a duplicate):

| file | content |
|---|---|
| `<image>.depth.tif` | z-depth in metres on the depth grid, 32-bit float, deflate; about 4.6 MB for 1536x1024 |
| `<image>.depth-confidence.tif` | confidence 0..1 as 16-bit 0..65535, deflate; only for models that give one (UniDepth, not Depth Pro) |

The `ImageDescription` tag holds the metadata: a first line
`darktable depth map 1`, then `key=value` lines: `content` (`depth` or
`confidence`), `unit=m` or `scale=65535`, `model`, `hash` (the geometry
hash the depth was estimated for), `image_width` and `image_height` (the
image the grid covers), `f_px` and `f_px_model` (the focal length of the
depth scale and the model's own estimate, in grid pixels) and `seconds`
(inference time). `Software` names the darktable version. A confidence
file whose model or hash differs from the depth file's is ignored.

The files do not depend on the library: another library, or a re-import
of the image, finds them. Where the image's folder is not writable, they
go to `<cache dir>/depthfocus-<SHA1 of the library path>.d/<image id>.depth.tif`
(and `.depth-confidence.tif`) instead; the cache dir is
`~/.cache/darktable` unless `--cachedir` says otherwise. Loading looks next
to the image first, then in the cache.

Duplicating an image gives the duplicate the depth of the original. The
two names are hard links to the same file, so this takes no extra disk
space; where the file system has no hard links, and on Windows, the depth
is copied. Estimating the depth again for one of them does not change the
other.

Otherwise darktable does not know about these files: moving, copying or
deleting images in darktable leaves them where they are, and removing an
image from the library does not delete them.

## Tests

Most tools write generated data to `tools/depthfocus/work/` and reports to
`tools/depthfocus/report/`; both are ignored by git. Python tools need
python3 with numpy, opencv (`cv2`), tifffile and, for inference,
onnxruntime (`onnxruntime-gpu` for CUDA).

| test | command | checks |
|---|---|---|
| optics | `cc -O2 -std=c99 -I src/iop tools/depthfocus/test_optics.c -lm -o tools/depthfocus/work/bin/test_optics && tools/depthfocus/work/bin/test_optics` | untilted identity, ellipse vs ray tracing, Scheimpflug and hinge rule, ground plane, 3-point solve and its failures, click-to-focus, depth of field |
| renderer | build `depthfocus_cli` (line in its header), then `tools/depthfocus/test_render.py` | synthetic scenes with known depth: disc size, tilted ground, halos and fringes, layer banding; `report/render/index.html` |
| models | `tools/depthfocus/run_depth_models.py --raws DIR`, then `tools/depthfocus/compare_depth.py` | depth maps, focal length vs EXIF, time and memory, reduced precision, z-depth vs ray distance, plane fits; `report/depth/index.html` |
| AI task | `tools/depthfocus/build_test_depth_task.sh`, then `test_depth_task` (usage in `test_depth_task.c`) | darktable's `depth` task against `depth_infer.py`, disk cache round trip |
| darktable | `tools/depthfocus/sheets.py --raws DIR` | contact sheets, cache hit, out-of-date detection, preview vs export; `report/sheets/index.html` |
| raster mask | `tools/depthfocus/test_mask.py [--opencl]` | exports with a later module masked by the mask of depthfocus or depthmask, against the mask computed from the synthetic depth: crop, rotation, several instances, module orders, no depth |
| OpenCL | build `test_cl` (line in `test_cl.c`), then `test_cl --image IN.tif --depth D.pfm --mode render --platform nvidia` | the OpenCL renderer against the CPU, any platform |

`run_depth_models.py` reads full-size display-referred images from
`tools/depthfocus/work/srgb/` (16-bit TIFF or JPEG named after the raw) and
the raws in `DIR` (or `DEPTHFOCUS_RAWS`) for the EXIF focal length.
`depth_infer.py` is the reference implementation of the depth contract
outside darktable; its header documents the pre- and post-processing.

### Running darktable for these tests

- always `--configdir tools/depthfocus/work/dt-config --cachedir
  tools/depthfocus/work/dt-config/cache`: a throwaway configdir, never
  the real library or cache.
- install a build to `tools/depthfocus/work/install` (`cmake --install
  <build dir> --prefix "$PWD/tools/depthfocus/work/install"`) rather than
  over the prefix the build was configured with: darktable finds its
  plugins relative to the executable.
- `DT_ORT_LIBRARY=<path>/libonnxruntime.so.<version>` selects a GPU build
  of ONNX Runtime (for example the one in a Python `onnxruntime-gpu`
  install, under `onnxruntime/capi/`); darktable's bundled one is
  CPU-only.
- `DT_AI_CUDA_ALLOW_MINOR_MISMATCH=1` only where the driver is older than
  the CUDA runtime, see "Local changes" below.
- where a `cuda-compat` package shadows the host driver (some CUDA
  container images, `/etc/ld.so.conf.d/00-compat-*.conf`), put the host
  driver's library directory first in `LD_LIBRARY_PATH`: with cuda-compat
  NVIDIA OpenCL crashed in `libnvidia-ptxjitcompiler` and darktable's CUDA
  check saw the compat driver's version.
- GUI tests run on a private Xvfb display, not on the user's `$DISPLAY`.
- `-d ai` logs model loading, inference time, depth files read and
  written and the geometry hash; `-d perf` the module time; `-d opencl`
  the kernel times and OpenCL fallbacks.

### Debug and test switches of the modules

- `DT_DEPTHFOCUS_DEPTH=depth.pfm` replaces the estimated depth of every
  image with a z-depth grid in meters (single-channel PFM, any size; it is
  stretched over the module input). The depth is then never out of date.
- `DT_DEPTHFOCUS_FPX=<pixels>` gives the pinhole focal length in pixels
  of the module input for such a depth, when the image has no EXIF focal
  length.

## Method and deviations from the references

- **Depth contract.** Both models return z-depth in meters (distance along
  the optical axis) and a confidence in (0, 1] on a depth grid whose long
  side is at most 1536 px, plus the focal length in pixels. The model sees
  the module input of the whole image, rendered display-referred at the
  grid size with every depthfocus and depthmask instance and the distortion modules
  after this one disabled.
- **Depth Pro.** The ONNX graph contains Apple's post-processing (depth =
  f_px / (w C) from the canonical inverse depth C). A user or EXIF focal
  length replaces the model's by scaling the depth with f_user / f_model,
  which is exact for that formula. Depth Pro gives no confidence (1
  everywhere). Its output is read as z-depth: floors and walls come out
  3-5 times flatter that way than read as distance along the ray.
- **UniDepth V2.** Pre- and post-processing follow the export's
  `model_meta.json` and its reference consumer unchanged. With a known
  focal length the camera-conditioned graph is used. Its confidence is an
  error estimate, mapped to (0, 1] relative to the image's median error;
  that mapping is ours.
- **Optics.** Exact: the blur of a point is the section of the aperture
  cone by the sensor plane under the tilted lens, from the dual conic of
  the aperture. With tilt = swing = 0 it is the usual circle of confusion.
  Focus is stored as inverse distance, so a focus plane parallel to the
  axis (ground focus) or meeting it behind the camera can be expressed.
- **Depth on the image.** The grid depth is sampled bilinearly in inverse
  depth and refined with a confidence-weighted guided filter (He et al.)
  on log depth, with the image as the guide. This is a heuristic for
  aligning depth edges with image edges, not part of either model.
- **Renderer.** An approximation, not ray tracing: the image is split into
  depth layers (inverse depth), each layer is blurred by scattering
  antialiased elliptic kernels (polygon and cat's eye optional) and the
  layers are composited back to front with "over". Blur above 32 px is
  rendered on coarser pyramid levels. Background hidden behind a nearer
  layer is invented by pull-push filling from what lies behind it, and only
  where the nearer layer's blur can reveal it (an exact Euclidean distance
  test). Highlight boost is an artistic heuristic.
- **Depth scale.** The metric scale of both models is off by up to 2x
  (camera heights below), so depth scale is exposed as a parameter rather
  than corrected.
- **OpenCL.** The renderer runs on the GPU; the depth refinement and blur
  map (about 2 % of the CPU time) stay on the host. The depth-map and
  in-focus views fall back to the CPU. GPU math is single precision where
  the CPU uses doubles in places.

## Known limitations

- **One depth per pixel.** Hair, fur, motion blur and other partly
  transparent edges get a single depth: the edge is either blurred as
  background or kept as foreground, and fine strands lose their fringe.
  The edge refinement only moves depth edges to image edges.
- **Glass, water and mirrors.** The models estimate the depth of the
  surface or of the reflection inconsistently, and what is seen through or
  in it is blurred at that one depth, not at the depth of the scene it
  shows.
- **Thin objects against the sky.** Wires, branches and masts are often
  missing from the depth at the 1536 px grid and are blurred as sky. The
  sky itself gets an arbitrary large depth (Depth Pro: about 80-100 m on
  the test images, up to 10 km on DSCF5282).
- Hair, glass and wires are described from how the method works; the three
  test raws contain no portrait, glass or sky wires to measure them on.
- **Invented background.** Behind a strongly blurred foreground edge the
  background is filled from its neighbors; structure that never was
  visible cannot be recovered.
- **Tiling.** When darktable tiles the module (little memory), the hole
  fill sees only the tile: up to 13/255 difference at a few edge pixels
  (0.05 % at 3000x2000) on CPU and GPU alike.
- **Depth file size.** The depth is stored as 32-bit float, which barely
  compresses (4.6 MB for a 1536x1024 grid). 16-bit floats would take
  0.4-0.5 MB and round the depth by up to 0.05 %; on DSC00057 with
  UniDepth that moved 80 of 2.16 million pixels by more than 1/255 (at
  most 5/255, on object edges). Marked FIXME in `src/common/ai/depth.c`.
- **Ground focus needs flat ground.** The 3-point solve is exact, but
  where the model's ground is not planar (DSCF5411) only part of it ends up
  sharp.
- **Reduced precision.** Depth Pro q4 changes depth by 1-39 % and is not
  usable; fp16 is within 0.1 % except on one image (DSCF5282, p99 36 %).

## Validation

Hardware: Ryzen 7 5800X (16 threads), RTX 3090. Test raws: DSC00057 (Sony
full frame, 50 mm), DSCF5282 and DSCF5411 (Fujifilm APS-C, 27 mm), plus
three camera JPEGs for the model comparison.

### Optics (`test_optics`, all pass)

| check | result |
|---|---|
| tilt = swing = 0 vs circle-of-confusion formula | max relative diameter error 4.6e-10 |
| fronto-parallel planes vs formula | max relative error 2e-14 |
| ellipse vs ray-traced aperture rim | max deviation 8e-12, diameters 0.7-824 px |
| Scheimpflug and hinge rule | hinge 0.4783 m = f / sin(tilt); blur on the plane 1.3e-12 px |
| tilted ground plane | tilt 1.910 deg = asin(f/h); ground blur 6.8e-13 px |
| 3-point solve, 2000 random triples | 1417 solvable, all three points below 0.5 px (max 1.1e-11 px); collinear, through the lens center and out-of-range triples reported |
| click-to-focus with tilt and swing | blur at the point 1.4e-12 px |

### Renderer (`test_render.py`)

| check | result |
|---|---|
| disc diameter on planes at 1-16 m vs formula | within 0.18 %, ellipses and circles |
| tilted ground (3-point solve) | max blur 1.1e-3 px, RMSE vs input 2.5e-8; untilted f/2 at 10 m: 20 % of the ground below 1 px |
| halo, focus on foreground | no red outside the silhouette, background brightness in the ring 1.000 of far |
| halo, focus on background | blurred foreground spreads into the ring (9.9 % red, as it should); edge profile leaves the [background, foreground] range by 0.26 % of the step |
| uniform depth ramp | max deviation from input 3.4e-6 (no fringes at layer boundaries) |
| textured ramp, 4 or 12 vs 32 layers | max difference 3.7e-3 and 3.3e-3; local contrast within 1.2 % |

### Depth models (`compare_depth.py`, RTX 3090 unless noted)

| model | warm run | CPU run | peak RSS |
|---|---|---|---|
| Depth Pro fp32 | 2.6 s (1.7 s in darktable) | 48-53 s | 1.8 GB |
| Depth Pro fp16 | 1.5 s | not run | 3.0 GB |
| UniDepth V2-S fp32 | 0.25 s | 2.5 s | 1.6 GB |
| UniDepth V2-B fp32 | 0.43 s | 4.9 s | 1.7 GB |
| UniDepth V2-L fp32 | 0.85 s | 11.2 s | 2.4 GB |

Focal length estimated vs EXIF: Depth Pro -1.7 %, +35 %, -10 %, -0.2 %,
+11 %, +4 % on the six images; UniDepth-L -30 %, +21 %, +17 %, -34 %,
+12 %, +2 %. Floors and walls are flat with both (plane RMS 0.03-0.45 % of
the distance), floor-wall angles 86-90 deg. Camera height from the floor
plane, a check of the metric scale: DSC00057 (shot crouching, about
0.6-0.9 m) Depth Pro 0.65 m, UniDepth-L with EXIF focal length 1.37 m;
DSC00217 (standing, about 1.8 m) 0.93 m and 1.42 m. Neither model's scale
is reliable. darktable's `depth` task matches `depth_infer.py` to 4e-6
relative depth on CPU. UniDepth-L CPU and CUDA agree exactly.

Recommendation: Depth Pro where a GPU is available (best focal length on
most images and the most plausible scale indoors); UniDepth V2-S or -B on
CPU-only systems (2.5-5 s instead of about 50 s). Both stay installable.

### darktable (`sheets.py`, `darktable -d perf`)

| check | result |
|---|---|
| depth cache | first export runs inference (1.61-1.64 s), the second hits the cache |
| out of date | after a flip before the module, the export renders with the old depth, as the darkroom does, and logs it |
| preview vs export (DSC00057, full size downscaled vs 1758 px) | module on: mean 0.89, p99 9 of 255; module off: mean 1.36, p99 12 (darktable's own scaling) |
| 3-point solves | DSC00057 ground tilt 4.41 deg, hinge 0.65 m; DSCF5411 0.99 deg, 1.57 m; DSCF5282 3.73 deg; blur at the points below 1e-12 px |

### CPU vs GPU

`test_cl` (renderer alone, DSC00057, f/1.4):

| case | max difference (of max value) | CPU | GPU |
|---|---|---|---|
| layer blur, 1800x1200 | 1e-4 (cat's eye: 2 of 8.6M values at 1.5e-3) | 0.29 s | 0.011 s |
| layer blur, 7032x4688 | 1e-3 | 6.4 s | 0.45 s |
| whole render, 1800x1200, 12 layers | 2e-5 (blades, highlight boost, 32 layers, tilt: at most 5e-4) | 1.85 s | 0.11 s |
| whole render, 7032x4688 | 7e-5 | 32.0 s | 1.46 s |

pocl (Ryzen) gives the same differences as the NVIDIA GPU.

darktable exports, CPU vs OpenCL on the RTX 3090 (8-bit output):

| export | max difference | module time CPU | module time GPU |
|---|---|---|---|
| 3 images x 5 settings, 1800 px | 1/255 (one pixel at 3/255), as with the module off | 1.7-5.4 s | 0.30-0.54 s |
| DSC00057 f/1.4, 7032x4688 | 1/255 | 35.6 s | 3.4 s |
| forced tiling, 3000x2000 (30 GPU tiles) | 16/255 vs tiled CPU, at edges (tiling itself: 13/255) | 6.6 s | 1.4 s |

Through darktable on pocl the whole pipe fails in the test container
(`CL_INVALID_OPERATION` copying images to the device, `colorin` first),
with or without this module, so pocl was checked with `test_cl` only.

### Not verified

- darktable's integration test suite with the module (no test added)
- slow CPU inference runs: Depth Pro on CPU in all precisions, UniDepth-L
  fp16 on CPU (`run_depth_models.py --only cpu-slow`)

## Local changes outside the module

Each is explained in its commit message.

| file | change |
|---|---|
| `src/CMakeLists.txt` | builds `common/ai/depth.c` and `develop/depth_map.c` with USE_AI |
| `src/iop/CMakeLists.txt` | builds the modules only with USE_AI |
| `src/common/iop_order.c` | places depthfocus between toneequal and crop in all order lists; depthmask before exposure, in the legacy order before toneequal |
| `src/libs/modulegroups.c` | lists depthmask next to the external raster module |
| `data/darktableconfig.xml.in` | the estimate-on-export preference |
| `data/kernels/programs.conf` | registers `depthfocus.cl` as program 55 |
| `src/ai/backend_onnx.c` | the CUDA check below |

### CUDA driver/runtime check (`src/ai/backend_onnx.c`)

darktable's `_check_cuda_driver_compat()` disables the CUDA execution
provider when the CUDA version of the driver is lower than that of the
CUDA runtime library (`cudaDriverGetVersion() < cudaRuntimeGetVersion()`),
because ONNX Runtime aborts on a driver that is too old. It compares
major and minor versions.

In the dev container the host driver (580) supports CUDA 13.0 and the
runtime is 13.4, so the check falls back to the CPU, although CUDA's
minor version compatibility runs any 13.x runtime on a 13.0 driver
(ONNX Runtime 1.32 from Python runs its CUDA provider on this combination,
and darktable's result matches it).

Local change: with the environment variable

    DT_AI_CUDA_ALLOW_MINOR_MISMATCH=1

a driver with the same major version as the runtime is accepted (logged
with `-d ai`). Without the variable, or with any other value, the check
is exactly upstream's. Nothing sets the variable in the build or in
darktable; a build on a system with a current driver behaves as before.

Measured (Depth Pro fp32, 1536x1024 depth grid, RTX 3090): CUDA 1.7 s,
CPU 48-53 s.
