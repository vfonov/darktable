# depthfocus

Depth-based refocusing with tilt and swing for darktable. This file grows
into the full README (build, model installation, use, tests, validation
numbers) as the work proceeds; for now it records the environment notes.

## Local changes outside the module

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

### Running darktable for these tests

Paths below are relative to the top of the source tree.

- `DT_ORT_LIBRARY=<path>/libonnxruntime.so.<version>` selects a GPU build
  of ONNX Runtime (for example the one in a Python `onnxruntime-gpu`
  install, under `onnxruntime/capi/`); darktable's bundled one is
  CPU-only.
- `DT_AI_CUDA_ALLOW_MINOR_MISMATCH=1` only where the driver is older than
  the CUDA runtime, see above.
- where a `cuda-compat` package shadows the host driver (some CUDA
  container images, `/etc/ld.so.conf.d/00-compat-*.conf`), put the host
  driver's library directory first in `LD_LIBRARY_PATH`: with cuda-compat
  NVIDIA OpenCL crashed in `libnvidia-ptxjitcompiler` and darktable's CUDA
  check saw the compat driver's version.
- always `--configdir tools/depthfocus/work/dt-config --cachedir
  tools/depthfocus/work/dt-config/cache`: a throwaway configdir, never
  the real library or cache.
- install a build to `tools/depthfocus/work/install` (`cmake --install
  <build dir> --prefix "$PWD/tools/depthfocus/work/install"`) rather than
  over the prefix the build was configured with: darktable finds its
  plugins relative to the executable.
- the test raws are passed with `--raws DIR` or `DEPTHFOCUS_RAWS=DIR`
  (`sheets.py`, `run_depth_models.py`).
- GUI tests run on a private Xvfb display, not on the user's `$DISPLAY`.

## Debug and test switches of the module

- `DT_DEPTHFOCUS_DEPTH=depth.pfm` replaces the estimated depth of every
  image with a z-depth grid in metres (single-channel PFM, any size; it is
  stretched over the module input). The depth is then never out of date.
- `DT_DEPTHFOCUS_FPX=<pixels>` gives the pinhole focal length in pixels
  of the module input for such a depth, when the image has no EXIF focal
  length.
- preference `plugins/darkroom/depthfocus/estimate_on_export` (darkroom >
  modules, default off): an export with no up-to-date depth estimates it
  first; otherwise the module leaves the image unchanged and logs
  `[depthfocus] image N: no up-to-date depth, module skipped`.
