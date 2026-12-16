# c2g: color-to-gray module for darktable

`src/iop/c2g.c` ("color to gray") converts the image to gray with one of five methods:

| method | reference | runs on |
|---|---|---|
| STRESS (local) | port of `gegl:c2g` (Kolås, Farup, Rizzi 2011) | CPU, OpenCL |
| global (real-time) "rtcpd" | Lu, Xu, Jia, *Real-time contrast preserving decolorization*, 2012 | CPU, OpenCL |
| global (GcsDecolor) "gcs" | GcsDecolor2 (gradient correlation similarity), Sec. IV / Alg. 2 | CPU, OpenCL |
| gradient (Farup) | Farup et al. 2018, *Colour-to-greyscale image conversion by linear anisotropic diffusion of perceptual colour metrics* | CPU, OpenCL |
| STRESS-AD | STRESS with the envelopes of Sagvold, Farup & Pedersen, *Spatio-Temporal Retinex-Inspired Envelopes with Anisotropic Diffusion* (STREAD), JIST 67(6) 060407, 2023 | CPU, OpenCL |

Output is `Y + strength · (gray − Y)` with Y the luminance of the working profile, written to R=G=B. Alpha is kept. The algorithms live in the plain C99 header `src/iop/c2g_core.h`, which the module and the standalone CLI `tools/c2g/c2g_cli.c` share. The OpenCL kernels are in `data/kernels/c2g.cl`. The host-side sequences of the OpenCL solvers of the gradient method and STRESS-AD are in `src/iop/c2g_cl_gradient.h`. It calls OpenCL through a small backend, so the module (darktable's `dt_opencl_*`) and `tools/c2g/cltest/c2g_clrun` (plain OpenCL) run the same driver code.

Upstream files changed outside the new files:
- `src/iop/CMakeLists.txt`: one `add_iop(c2g "c2g.c")`.
- `src/common/iop_order.c`: c2g is placed right before `colisa` in all five order tables (after filmic/sigmoid, and after lut3d in v3.0/v5.0), plus one `_insert_before` for legacy-order migration.
- `data/kernels/programs.conf`: one line, `c2g.cl 54`. darktable only compiles kernels listed there.
- `src/libs/modulegroups.c`: `AM("c2g")` in the four built-in module layouts (next to monochrome, or in the color group for scene-referred). The layouts are fixed name lists, so without it the module is reachable only through search.

## Build and run

Inside the container:

```sh
cd /app
CCACHE_DIR=/app/build/.ccache ./build.sh --prefix /opt/darktable-c2g --build-type RelWithDebInfo --install
```

`CCACHE_DIR` is needed only because `~/.cache/ccache` is root-owned in this container.

Always run darktable with a throwaway config directory:

```sh
/opt/darktable-c2g/bin/darktable --configdir /tmp/dt-c2g-test --library :memory: /test-images/DSCF5411.RAF
/opt/darktable-c2g/bin/darktable-cli /test-images/DSCF5411.RAF out.tif --core --configdir /tmp/dt-c2g-test
```

Tests and tools (from `tools/c2g`):

| command | what it does | time |
|---|---|---|
| `make test` | C unit tests of the core (`tests/test_core.c`) and Python reference tests (numpy ports, GEGL, cv2.decolor, CLI, XMP layout, metrics) | ~30 s |
| `make itest` | darktable-cli integration tests: module basics, preview/export consistency (CPU, and GPU for the gradient), tiling, CPU/pocl/GPU per kernel and per gradient-solver stage, CPU fallback | ~10 min |
| `./compare.sh` | contact sheets and `out/compare/index.html` | ~10 min |
| `./gui_smoke.sh` | darktable GUI under Xvfb, driven by Lua actions; screenshots to `screenshots/`. `C2G_GUI_OPENCL=1` runs it with the NVIDIA device and logs where each pipe ran c2g | ~1 min |
| `python3 timings.py` | `-d perf` module timings on a full-size raw, CPU vs GPU | ~5 min |

Reports are written to `out/validation/*.txt`. `out/` is excluded from git.

`xmp.py` builds XMP sidecars with c2g history entries from the packed params struct (all fields 4 bytes, no padding; field order is tested against the C struct in `tests/test_xmp.py`).

## Reading the contact sheets

`out/compare/index.html` shows one 3×3 sheet per image, followed by a table of CCPR, CCFR, E-score and processing time per column. The columns:

| tile | content |
|---|---|
| color | same edit, c2g off |
| luminance | c2g with strength 0 (Y of the working profile, the reference "no decolorization" result) |
| monochrome | darktable's monochrome module, default parameters |
| gegl | `gegl:c2g` on the exported color image, radius scaled to the export size |
| stress | c2g STRESS, module defaults |
| cv2 | `cv2.decolor` on the 8-bit sRGB color export |
| rtcpd, gcs | c2g global; weights estimated with the CLI on the color export in linear Rec.2020, which is what the "estimate from image" button does on the preview |
| gradient | c2g gradient, module defaults |

Raws are exported at width 1200 with `--hq true`, i.e. processed at full resolution and downscaled at the end. Synthetic images (`make_test_images.py`) are used at native size.

The metrics are computed on 256 px versions of the outputs. They summarise contrast preservation and do not replace looking at the pictures; for example, they reward STRESS's local contrast stretch, which also changes the tonality of the whole image.

Darktable's color-calibration gray tab is not included. Its params blob is large and version-specific; the monochrome module serves as darktable's built-in gray baseline instead.

## Methods: implementation, deviations, limitations

### STRESS (port of gegl:c2g)

- Ported from GEGL `operations/common/c2g.c` and `envelopes.h` (LGPL-3+, notice kept in `c2g_core.h`): golden-angle angle LUT, radius `u²·R`, out-of-image samples redrawn, min/max envelope over `samples` points per `iterations`, gray = `(v − min)/(max − min)` per channel averaged, optional enhance-shadows.
- Deviation: GEGL draws samples from a global RNG, so results change between runs and depend on tiling. The port uses a stateless hash of (full-image x, y, iteration, sample), which makes output deterministic and identical with and without tiling. Sample positions are in full-resolution pixels (`radius` is in full-res px), scaled by the pipe's zoom.
- `encoding`: GEGL works on linear RGB. The module default is perceptual (sRGB-like transfer of the working-space values); choose linear to match GEGL.
- `modify_roi_in` expands the input by the effective radius; `tiling_callback` uses the same margin as overlap.
- Limitations:
  - STRESS is a local retinex. Without enhance-shadows it brightens strongly: on DSC00057 the mean Y is 0.78 vs 0.155 for luminance. GEGL gives 0.80 on the same image, so this is the method's behavior, not a porting error.
  - A neutral gray ramp is not kept unchanged (it is remapped, monotone, R=G=B), as in GEGL.
  - Because the envelope is a min/max over random samples, a 4× smaller render is not exactly a downscaled full render (see consistency below).

### Global: rtcpd and GcsDecolor2

- Both use the 66 candidate weight triples (step 0.1, w ≥ 0, Σw = 1), a 64×64 area-downsampled copy, 4-neighbour pairs plus 64² random pairs (fixed seed), and encode RGB first according to `encoding`.
- rtcpd: bimodal energy with δ = ΔE(Lab)/100, σ = 0.05, as in the paper.
- gcs: Eq. 18 of GcsDecolor; pairs with RGB distance < 0.07 are dropped; ε = 0.25. Only GcsDecolor2 (candidate search) is implemented; GcsDecolor1 (iterative solver) is out of scope.
- "estimate from image" runs on the preview pipe (whole image), then a `DEVELOP_PREVIEW_PIPE_FINISHED` handler stores the weights as one history item. The full pipe only applies the stored weights, so preview and export match exactly. With `-d params`, darktable logs `[c2g] estimated weights`.
- Not implemented: automatic estimation when the module is enabled. The weights default to 1/3 each until the button is pressed. The enable toggle has no clean hook into the preview handshake, and running the estimate in every pipe would make export depend on pipe size.
- `cv2.decolor` is not the real-time method. OpenCV implements the ICCP/IJCV version (9-term second-order polynomial, iterative solver, min-max normalized output). The CLI therefore has an extra `--method poly` reproducing OpenCV, used only for validation.

### Gradient (Farup 2018)

- The Di Zenzo structure tensor is built from forward differences in DIN99 (the paper's best metric; CIELAB selectable), in units where white = 1, and smoothed by a Gaussian of `grad_sigma` full-res px. The target gradient is `V = ∇L + s·(G − ∇L)` with `G = e⁺√λ⁺` (Eq. 2, default) or `e⁺√(λ⁺−λ⁻)` (Eq. 3). The sign of `e⁺` follows `∇L*`.
- Anisotropic diffusion tensor `D = E diag(d(λ⁺), d(λ⁻)) Eᵀ` with `d = 1/(1+κλ)`, κ = 1e4 (the form in Farup's own code, colourlab). The paper's printed form `1/(1+κλ²)` is available in the core/CLI (`--dform paper`). Isotropic (`D = I`) is selectable.
- Deviation, chosen with the user: the paper integrates `∂c/∂t = ∇·(D(∇c − V))` from `L*` with explicit Euler for a fixed number of steps, which depends on image size. The module instead takes `steps` backward-Euler steps (default 4) over a total diffusion time `radius²/2` in full-resolution px (default radius 100), clipping to [0,1] after each step. Each step is solved by PCG with a black-box multigrid preconditioner (see Solver below). This makes the result independent of the pipe scale. The paper's explicit scheme remains in the CLI (`--solver explicit`) and matches an independent numpy port within 1e-4 after 50 steps. A steady-state solver is also in the CLI; with κ = 1e4 it needed 300–440 PCG iterations and was not scale-consistent.
- `λ` is converted to per-full-res-px units, so edge stopping does not change with zoom.
- `encoding` does not apply (the method integrates L*); the combobox is insensitive.
- Limitations:
  - The sign choice is ill-posed where `∇L* ≈ 0` (isoluminant regions). It is decided by rounding there, which can flip between CPU and GPU inputs.
  - Whole image required: `modify_roi_in` requests the full image and tiling is disabled. Memory on the CPU is about 30 floats per pixel, roughly 4 GB for a 33 MP image. On the GPU it is 24 floats per pixel including the pipe's input and output buffers (`factor_cl` 6.5), 3.2 GB at 33 MP.
  - When the image does not fit the device's memory budget, darktable runs the CPU path, because tiling is not allowed (tested with `resourcelevel=mini`, see below).
  - Time at full size: 28 s on the CPU (16 threads) and 1.4 s on the RTX 3090 for 33 MP. Most of the CPU time is the multigrid V-cycle; it is memory bound.
- OpenCL: the same algorithm, kernel by kernel (`data/kernels/c2g.cl`, host sequence in `src/iop/c2g_cl_gradient.h`):
  - Gauss–Seidel uses the same 4-color ordering. Each color is one launch, so the update order equals the CPU's.
  - The interpolation weights and Galerkin stencils are computed per node with the CPU's expressions and summation order. Their divisions are done in double: OpenCL allows 2.5 ulp for float division and NVIDIA uses it, and the double quotient rounded to float is the correctly rounded result. A residual step keeps NVIDIA's compiler from folding the double division back to float.
  - Dot products use fixed work-group partials (256 × up to 1024 groups) in float, summed on the host in double.
  - The GPU solver is deterministic. Its iteration counts equal the CPU's: 27 PCG iterations on DSC00057 for both.

### STRESS-AD (STREAD envelopes, Sagvold & Farup 2023)

Sources: the JIST paper and Sagvold's NTNU master's thesis (2023). Neither publishes code.

- Per channel of the encoded RGB `u0` (`encoding`, default perceptual; the paper uses gamma-encoded RGB), the envelopes solve `∂E/∂t = ∇·(D∇E) − λ(E − u0)` (paper Eqs. 8–9). After every step they are projected onto `E_max ≥ u0`, `E_min ≤ u0` and cut to [0,1] (thesis Sec. 3.1). `D = E diag(d(λ⁺), d(λ⁻)) Eᵀ` is built from the Di Zenzo structure tensor of `u0`, summed over the channels, with `d = 1/(1+κλ²)` and κ = 1e4. Both sources print this form. Eigenvalues are per full-resolution pixel, as in the gradient method.
- Color to gray: the paper uses the envelopes for contrast enhancement, `(p − E_min)/(E_max − E_min)`, not for gray conversion. Here they go into STRESS's own gray step (GEGL `c2g.c`, shared code `c2g__stress_gray`): `‖p‖ / (‖p‖ + ‖p − E_max‖)`, or with enhance shadows `‖p − E_min‖ / (‖p − E_min‖ + ‖p − E_max‖)`. Method 1 vs method 4 therefore differ only in how the envelopes are obtained. The paper's gray-preserving rescale (Sec. 3.4) is not used.
- Shared with STRESS: `radius`, `enhance shadows`, `encoding`. Own parameters: `attachment`, `time steps`, `smoothing` (σ of the tensor, default 0 as in the paper).
- Deviations and assumptions:
  - Time integration (user decision): `steps` backward-Euler steps (default 4) over `T = radius²/2` full-res px², solving `((1+τλ)I + τGᵀDG)E' = E + τλu0` with the gradient method's PCG and black-box multigrid. The operator uses forward differences (exact `GᵀDG`); the paper uses centered differences. The paper's explicit scheme (centered differences, Neumann borders, `--nit`, `--dt`, `--lambda`) is in the CLI as `--solver explicit`.
  - The paper gives no time step. Its λ = 0.001 and N = 300–600 iterations fix the attachment `a = λ·T = λ·N·dt` only up to `dt`. The default a = 2 (user decision) gives local contrast equal to STRESS on DSCF5411 (11.5 vs 11.7 L*, std of a σ 20 px high-pass). With `dt = 0.25`, a = 0.125: the envelopes then stay near white and black and the result is close to a global tone curve (8.1 L*). Sweep: `out/stread/DSCF5411_attachment_sweep.png` (STRESS, a = 0.125, 0.5 / 2, 8, start from the image).
  - Large attachment: the envelopes collapse onto the image (DSCF5411 at a = 10: mean E_max 0.48, E_min 0.44). STRESS's gray step then degenerates: `‖p‖ / (‖p‖ + ‖p − E_max‖)` goes to 1, so the output turns white (77 % of pixels above L* 95). With enhance shadows both distances are tiny and each pixel snaps to black or white (41 % above L* 95, 29 % below L* 5). STRESS behaves the same with a very small radius. The useful range is about 0–3; the GUI's soft range is 0–4 (hard limit 100), and the tooltip says so.
  - Start: `E_max = 1`, `E_min = 0`. The thesis allows "from the original image or from the top/bottom"; paper Fig. 4 (E_max near white after 100 iterations) fits top/bottom. The core and CLI also offer `--init image`.
  - Scene-referred values above 1 (or below 0): the [0,1] cut never moves an envelope across `u0`, so `E_max ∈ [u0, max(1,u0)]` and `E_min ∈ [min(0,u0), u0]`.
- Limitations:
  - Whole image, no tiling (as the gradient method). Memory: about 30 floats per pixel on the CPU (`factor` 7.5) and 28 on the GPU (`factor_cl` 7.0).
  - Cost: 6 linear solves per step (3 channels × 2 envelopes). With T = 45000 px² at full resolution the multigrid needs about 17 PCG iterations per solve, against about 7 for the gradient method. Full-size 33 MP (DSC00057): c2g takes 20 s on the RTX 3090 and 408 s (6.8 min) on the CPU with 16 threads, at 419 PCG iterations on both. The CPU path suits previews and reduced exports; full-size CPU exports are slow.
- OpenCL: kernels `c2g_stread_*` in `data/kernels/c2g.cl`, host sequence `c2g_cl_stread()`. It reuses the gradient method's multigrid, PCG and vector kernels. `c2g_grad_fields` and `c2g_stread_tensor` share the eigen/D helpers.

### Solver (gradient and STRESS-AD)

Both methods solve `(αI + τGᵀDG)x = b` with `G` the forward-difference gradient, `D` the per-pixel 2×2 diffusion tensor, and τ up to about 11000 px² per step at full resolution. PCG (relative tolerance 1e-5, deterministic dot products) is preconditioned by one V-cycle of black-box multigrid (Dendy 1982):

- Coarsening is vertex-centered: coarse node (I,J) is fine node (2I,2J), and a w×h level has a (w+1)/2 × (h+1)/2 coarse level. Levels are added while both sides exceed 8 px.
- Interpolation depends on the operator. A fine node between two coarse nodes takes its weights from its 3×3 stencil collapsed across the line joining them; a node between four coarse nodes takes them from its full stencil and its neighbours' weights.
- The hierarchy is built from the lumped operator: positive off-diagonals, which the cross term `d12` produces on about 10 % of the entries, are moved to the diagonal, so the interpolation sees an M-matrix. Coarse operators are the Galerkin products `PᵀÂP`, 3×3 stencils on every level.
- Smoothing is 4-color Gauss–Seidel with 2 pre- and 2 post-sweeps. Level 0 uses the true operator, so does the outer PCG; the lumping changes only the convergence rate, not the solution.

The previous preconditioner, 2×2 piecewise-constant aggregation, needed 49 PCG iterations for the gradient and 976 for STRESS-AD on DSC00057 at full size; black-box multigrid needs 27 and 419. Before choosing it, a scipy prototype on the first STRESS-AD solve at 1200 px (τ = 11250) compared: aggregation 54 iterations, smoothed aggregation 31 (operator complexity 2.48), black-box on the true operator 29, black-box on the lumped operator 24. Over-correction of the aggregation correction (ω 1.5–2.0) and a W-cycle did not help per unit of time. Unit tests check the stencil of the level-0 operator against the operator applied to unit vectors, the coarse stencils against a dense `PᵀÂP`, and the reproduction of constants.

## Validation

### STRESS vs GEGL (`tests/test_gegl.py`, `out/validation/gegl.txt`)

GEGL reseeds its RNG on each run, so two GEGL runs are compared to give the noise ceiling. The port is compared with GEGL at `--encoding linear`.

| image | radius/samples/iter | corr(port, GEGL) | corr(GEGL, GEGL) | MAD(port, GEGL) | MAD(GEGL, GEGL) |
|---|---|---|---|---|---|
| ishihara | 300/4/10 | 0.9934 | 0.9934 | 0.0223 | 0.0223 |
| isoluminant | 300/4/10 | 0.9273 | 0.9270 | 0.0476 | 0.0477 |
| hue sweep | 300/4/10 | 0.7981 | 0.7918 | 0.0323 | 0.0327 |
| smooth | 300/4/10 | 0.7732 | 0.7675 | 0.0377 | 0.0384 |
| gray ramp | 300/4/10 | 0.8763 | 0.8624 | 0.0890 | 0.0932 |
| isoluminant | 100/6/20, enhance | 0.9811 | 0.9810 | 0.0300 | 0.0301 |

In all 15 cases of the report, corr(port, GEGL) ≥ corr(GEGL, GEGL), and MAD(port, GEGL) exceeds MAD(GEGL, GEGL) by at most 0.0005. Mean gray agrees within 0.011. The 0.98 correlation target from the spec is reached only where GEGL's own run-to-run correlation reaches it; on smooth images the sampling noise dominates. On DSC00057 (exported color image) port vs GEGL correlation is 0.970.

**darktable module vs GEGL** (`itests/itest_gegl.py`, `out/validation/gegl_module.txt`). The same comparison through darktable-cli: the module's STRESS (linear encoding) against `gegl:c2g` on the same working-space RGB values (linear Rec.2020). Over 5 images × 2 settings (radius 300 with 4 samples and 10 iterations; radius 100 with 6 samples, 20 iterations and enhance shadows), corr(darktable, GEGL) is at least corr(GEGL, GEGL) in 9 cases and 0.006 below it in one (gray ramp, enhance shadows), and mean gray differs by at most 0.008.

### Global vs cv2.decolor (`tests/test_opencv.py`, `out/validation/opencv.txt`)

| image | CLI poly vs cv2: corr / MAD (8-bit) | rtcpd vs cv2: corr / MAD |
|---|---|---|
| isoluminant | 1.0000 / 0.41 | 0.268 / 97.1 |
| hue sweep | 0.9999 / 2.05 | 0.033 / 51.1 |
| ishihara | 1.0000 / 0.05 | 0.998 / 51.7 |
| smooth | 1.0000 / 0.45 | 0.967 / 34.4 |

The polynomial reimplementation matches OpenCV. rtcpd differs by design: it uses a linear model over 66 candidates and no min-max normalization, so even where the structure agrees (ishihara correlation 0.998) the levels differ. On the neutral ramp OpenCV's 9×9 system is singular and it returns a constant image, while the CLI's pseudo-inverse keeps the ramp. The rtcpd weights themselves are checked exactly against a numpy port of the real-time paper (`tests/test_global.py`), and GcsDecolor2 against a numpy port of Eq. 18.

### CPU vs pocl vs GPU (`itests/itest_opencl.py`, `out/validation/opencl.txt`)

Kernel level: `cltest/c2g_clrun` runs `data/kernels/c2g.cl` on each OpenCL platform with the module's arguments and compares against the CPU core. Max |difference| on [0,1]:

| image, case | CPU–pocl | CPU–NVIDIA | pocl–NVIDIA |
|---|---|---|---|
| ishihara, global (perceptual / linear) | 2.4e-7 / 0 | 2.4e-7 / 0 | 4.5e-8 / 0 |
| ishihara, STRESS (default / enhance / scale 0.25) | 5.4e-7 / 0 / 6.0e-7 | 6.0e-7 / 2.4e-7 / 6.0e-7 | 6.0e-7 / 2.4e-7 / 5.4e-7 |
| DSCF5411, global (perceptual / linear) | 3.0e-7 / 0 | 6.0e-7 / 0 | 6.0e-7 / 0 |
| DSCF5411, STRESS (default / enhance / scale 0.25) | 1.9e-5 / 0 / 7.5e-5 | 3.6e-3 / 8.3e-7 / 4.8e-4 | 3.6e-3 / 8.3e-7 / 4.8e-4 |

All differences are within 1e-4 except a few isolated STRESS pixels, under 0.001 % of the image. Their cause: a sample position `floor(x + r·cos θ)` can land within float rounding of a pixel edge, and the GPU's `cos`/`sin`/FMA rounding moves it to the neighbouring pixel. The test therefore requires fewer than 0.5 % of pixels above 1e-4 for STRESS and 1e-4 max for global.

Through darktable-cli (colorin → c2g → colorout, CPU vs NVIDIA):

| image | rtcpd | STRESS | STRESS enh. | gradient |
|---|---|---|---|---|
| ishihara | 2.1e-7 | 1.4e-6 | 1.1e-6 | 3.5e-6 |
| DSCF5411 export | 1.6e-6 | 2.7e-4 | 4.4e-4 | 5.5e-4 |

All methods ran on the GPU in the NVIDIA case (``processed `c2g' on GPU`` in `-d perf`).

#### Gradient method on OpenCL (`itests/itest_opencl_gradient.py`, `out/validation/opencl_gradient.txt`)

**Acceptance criterion.** The criterion is looser than the 1e-4 maximum used for global and STRESS; it was set by the user:

- mean |difference| < 1e-4;
- 99.9th percentile < 1e-3;
- max < 5e-3.

Two things make the solver's output depend on float details:

- The eigenvector angle is computed with `atan2`/`cos`/`sin`. darktable compiles kernels with `-cl-fast-relaxed-math` when `opencl_fast` is set, and NVIDIA's trig rounding differs from glibc anyway. Where λ⁺ ≈ λ⁻ the eigenvector is degenerate, so a rounding difference can flip it on isolated pixels.
- CG amplifies small input differences into slightly different iterates.

**Per stage.** `c2g_clrun` exposes each stage. The operator, multigrid and V-cycle stages take the CPU fields on every platform, so each stage is compared on identical inputs. Results over the 4 synthetic images and 2 raw exports (1200 px):

| stage | CPU–pocl | CPU–NVIDIA |
|---|---|---|
| fields: c0, V, D, b (DIN99 and Lab) | mean ≤ 4e-8, max 1.0e-5 | mean ≤ 9e-7. Max 4.7e-3 on single pixels where the eigenvector flips (hue sweep, DSCF5411) |
| operator `(I + τGᵀDG)x` | bit-identical | bit-identical |
| dot products (compared as float32) | identical | identical |
| multigrid interpolation weights and stencils, all levels | bit-identical | bit-identical |
| one V-cycle | bit-identical | ≤ 5e-7 relative |

**End to end** (`gradient` mode). Five parameter sets: DIN99 default, Lab, isotropic, Eq. 3, and scale 0.25 with σ 4. Over all six images, CPU–pocl max is 3.2e-6. CPU–NVIDIA:

| image | mean | p99.9 | max |
|---|---|---|---|
| synthetic (worst: hue sweep, scale 0.25) | 7.2e-6 | 9.4e-4 | 3.3e-3 |
| DSCF5411 export (worst: Lab) | 4.3e-7 | 2.2e-5 | 1.0e-3 |
| DSC00057 export (worst: scale 0.25) | 3.0e-7 | 4.9e-5 | 2.2e-3 |
| DSC00057 full size 7032×4688, same input, defaults | 1.2e-6 | 4.6e-5 | 1.9e-3 |

**Full-size darktable exports.** The full-size exports from the consistency test differ by up to 5.8e-2 between CPU and GPU, at about 30–60 pixels per image. The same pixels differ equally in the luminance-only export (strength 0), so these differences come from the raw modules upstream of c2g, not from the solver.

**STRESS-AD** (`itests/itest_opencl_stread.py`, `out/validation/opencl_stread.txt`). Six parameter sets (default, enhance shadows, isotropic, σ 2, start from the image, linear encoding) over the same six images. Worst max difference, CPU–pocl / CPU–NVIDIA: diffusion tensor 6.6e-7 / 6.6e-7, envelopes after the first step 4.2e-7 / 4.2e-7, gray output 1.4e-6 / 1.8e-6. In darktable (`itest_opencl.py`), CPU vs NVIDIA export at 1200 px differs by at most 3.0e-6, and two GPU renders are identical.

**Fallback** (`TestGradientFallback`). With `resourcelevel=mini` (200 MB of device memory) and a 2400 px input, darktable runs the gradient on the CPU. The result matches the CPU-only export: mean 6.6e-7, max 1.0e-3, the same upstream difference as above. STRESS-AD under the same conditions also runs on the CPU and matches the CPU-only export to 2.2e-6.

pocl through darktable does not work on this machine. darktable's image allocation on the pocl device fails (`CL_INVALID_OPERATION` in `copy_host_to_device`), and its CPU fallback then gives wrong colors. This happens with only stock modules too (sigmoid alone: max difference 0.84 vs CPU), so it is a darktable/pocl issue, not a c2g one. pocl is therefore covered at kernel level only.

### Preview vs export (`itests/itest_consistency.py`, `out/validation/consistency.txt`)

Full-size export vs `--width 800 --hq false` (the reduced pipe darktable uses for preview), with the full one area-downscaled. The method's effect (output L* minus luminance L*) is compared, which cancels darktable's own reduced-pipe differences in the other modules (luminance alone differs by MAD 0.010 between the two pipes). Units: L*/100.

| raw | rtcpd MAD / blur-2px | STRESS MAD / blur-2px | gradient MAD / blur-2px | STRESS-AD MAD / blur-2px |
|---|---|---|---|---|
| DSC00057 (7032×4688) | 0.0012 / 0.0003 | 0.0196 / 0.0061 | 0.0035 / 0.0020 | 0.0086 / 0.0028 |
| DSCF5282 (6240×4160) | 0.0010 / 0.0003 | 0.0235 / 0.0110 | 0.0028 / 0.0014 | 0.0066 / 0.0035 |
| DSCF5411 (6240×4160) | 0.0016 / 0.0005 | 0.0222 / 0.0075 | 0.0041 / 0.0024 | 0.0094 / 0.0042 |

The gradient and STRESS-AD on the GPU (`TestConsistencyGPU`, `out/validation/consistency_gpu.txt`) give the same MADs to four decimals.

STRESS-AD's limit is MAD < 0.01 (user decision), against 0.006 for the gradient. Its effect is about 0.30–0.34 L*/100, 60–80 times the gradient's, so the residual is about 3 % of the effect. Smoothing the structure tensor (σ 1 or 2 full-resolution px, `out/validation/consistency_stread_sigma.txt`) does not change it (0.0063–0.0095), so the default stays σ 0 as in the paper.

rtcpd and gradient are consistent. STRESS's residual is mostly sampling noise (it falls to 0.0045–0.0085 after an 8 px blur), plus a full-size output that is darker by 0.2–0.6 L*. With more pixels per envelope, the min/max spread is larger. This is inherent to the method; it is visible only when comparing at the same size.

Tiling: an export with `resourcelevel=mini` (forces tiling) is bit-identical to `unrestricted` for STRESS and global.

### STRESS-AD noise vs STRESS (`tests/test_stread_noise.py`, `itests/itest_stread_noise.py`, `out/validation/stread_noise.txt`)

Flat noise: std of the gray output minus its Gaussian blur (σ 1.5 px), over pixels where the blurred color gradient is small. Local contrast: std of a σ 20 px high-pass, in L*. 1200 px exports, defaults (STRESS: radius 300, 4 samples, 10 iterations).

| raw | flat noise: luminance / STRESS / STRESS-AD | local contrast: luminance / STRESS / STRESS-AD | noise gain / contrast gain: STRESS / STRESS-AD |
|---|---|---|---|
| DSC00057 | 0.0057 / 0.0231 / 0.0100 | 7.0 / 11.9 / 11.5 | 2.37 / 1.06 |
| DSCF5282 | 0.0027 / 0.0274 / 0.0059 | 4.7 / 10.9 / 8.5 | 4.34 / 1.21 |
| DSCF5411 | 0.0044 / 0.0251 / 0.0069 | 7.6 / 11.7 / 11.5 | 3.72 / 1.04 |

STRESS-AD reaches about the same local contrast as STRESS with 2.3–4.6 times less flat-region noise; its noise grows in step with its contrast. The test requires STRESS-AD's noise below STRESS's and its noise gain at most 1.3 times its contrast gain.

### Invariance (core tests, `itests/itest_module.py`)

- Neutral gray ramp: global and gradient (Lab metric) return it unchanged (< 1e-5 and < 0.1 L*). STRESS keeps it R=G=B and monotone.
- A uniform color stays uniform for all methods.
- Every method is deterministic: two renders are identical.
- strength 0 equals the working-profile Y (< 5e-5).

### Timings

Module time from `darktable-cli -d perf`, full-size export (`timings.py`, `out/validation/timings.txt`):

DSC00057.ARW (7032×4688, 33 MP); Ryzen 7 5800X (16 threads), RTX 3090.

| method | CPU: c2g / whole pipe [s] | GPU: c2g / whole pipe [s] |
|---|---|---|
| global rtcpd | 0.23 / 1.26 | 0.01 / 0.40 |
| global gcs | 0.25 / 1.24 | 0.01 / 0.40 |
| STRESS (radius 300, 4 samples, 10 iterations) | 3.80 / 4.79 | 0.25 / 0.65 |
| STRESS, enhance shadows | 3.81 / 4.79 | 0.24 / 0.64 |
| gradient | 28.1 / 29.1 | 1.39 / 1.80 |
| STRESS-AD (radius 300, attachment 2, 4 steps) | 408 / 409 | 20.2 / 20.6 |

The global estimate runs only on the preview pipe when the button is pressed; it is not part of these times. Full-size exports of the 26 MP Fuji raws from the consistency test (whole darktable-cli run): gradient 19–20 s on the CPU and 3.7–3.8 s on the GPU, STRESS-AD 178–321 s and 12–19 s. PCG iterations on DSC00057 are 27 (gradient) and 419 (STRESS-AD), equal on CPU and GPU; with the aggregation multigrid they were 49 and 976, and c2g took 43.3 s / 2.16 s (gradient) and 1041 s / 43 s (STRESS-AD).

CPU profile on DSC00057 (`out/validation/gradient_profile_cpu.txt`): one V-cycle takes 0.81 s, the multigrid build 0.84 s, one PCG iteration about 0.94 s. A STRESS-AD solve needs about 16 iterations (15 s), and there are 24 per image.

### GUI smoke test (`gui_smoke.sh`, `screenshots/`)

darktable runs under Xvfb with `--configdir /tmp/dt-c2g-gui --library :memory:` on a copy of DSCF5282.RAF whose sidecar enables c2g. A Lua script drives the module through `darktable.gui.action("iop/c2g/…")`:

1. `01`: rtcpd with default weights.
2. `02`: after "estimate from image".
3. `03`: method GcsDecolor plus estimate.
4. `04`: STRESS.
5. `05`: gradient.
6. `06`: strength 0.

With `C2G_GUI_OPENCL=1` the log shows the full pipe processing c2g on the GPU for every method; the gradient takes 0.13 s at 1097×731. The preview pipe stays on the CPU (0.5 s for the gradient), because darktable's default `opencl_device_priority` keeps the preview off the first GPU.

The log confirms that both estimates went through the preview-pipe handshake (`[c2g] estimated weights (method 1): 1.0000 0.0000 0.0000`; GcsDecolor gives the same weights on this sunset image).

## What to look at

Contact sheets are in `out/compare/<image>/sheet.png` and `out/compare/index.html`. E-scores at width 1200 (from index.html):

| image | luminance | monochrome | GEGL | STRESS | cv2 | rtcpd | gcs | gradient |
|---|---|---|---|---|---|---|---|---|
| isoluminant | 0.022 | 0.032 | 0.749 | 0.770 | 0.941 | 0.924 | 0.924 | 0.830 |
| hue sweep | 0.000 | 0.000 | 0.289 | 0.263 | 0.903 | 0.710 | 0.710 | 0.662 |
| ishihara | 0.963 | 0.964 | 0.958 | 0.930 | 0.942 | 0.963 | 0.963 | 0.925 |
| smooth | 0.777 | 0.774 | 0.356 | 0.471 | 0.896 | 0.834 | 0.834 | 0.853 |
| DSC00057 | 0.909 | 0.909 | 0.614 | 0.642 | 0.883 | 0.912 | 0.911 | 0.909 |
| DSCF5282 | 0.951 | 0.951 | 0.650 | 0.688 | 0.946 | 0.962 | 0.962 | 0.952 |
| DSCF5411 | 0.936 | 0.936 | 0.676 | 0.700 | 0.928 | 0.948 | 0.947 | 0.936 |

Estimated weights (R, G, B in the Rec.2020 working space):
- DSC00057: rtcpd (0.1, 0.2, 0.7), gcs (0, 0, 1).
- DSCF5282: (1, 0, 0) for both, the same as the GUI estimate.
- DSCF5411: rtcpd (0, 0.4, 0.6), gcs (0, 0, 1).

What to check by eye:
- **isoluminant**: luminance and monochrome are flat by construction. STRESS and GEGL separate all four rows, with visible sampling noise. rtcpd and gcs both choose pure blue, which separates two rows strongly and leaves the other two nearly uniform. The energy favours a large contrast on some pairs over a small one on all pairs. The gradient method separates all rows, but the patch edges are soft (diffusion radius 100 px) and the levels inside a patch are not flat.
- **hue sweep**: GEGL and STRESS come out almost uniform white. Global and gradient give a smooth tonal variation along the sweep; cv2.decolor gives the strongest one.
- **ishihara**: the red/green figure is visible in GEGL c2g, weak in the module's STRESS default (perceptual encoding; set encoding to linear to match GEGL), and lost in luminance, the global methods and cv2.decolor. The gradient method shows halos around the dots and does not reveal the figure. This is the clearest test of what each method can recover from hue alone.
- **DSC00057**: the orange shoji screens and the wooden door against the wall. The global methods with a high blue weight make them dark. STRESS/GEGL brighten the whole image strongly (local retinex) and add texture to the hakama.
- **DSCF5411**: the red pillar at the left edge, the blue cloth on the table, and the wooden shelf. Compare rtcpd (0, 0.4, 0.6) with luminance. STRESS shows the same global brightening and halo-like local contrast as GEGL.
- **DSCF5282** (sunset): both estimates choose pure red, which lightens the orange horizon band relative to luminance. STRESS and GEGL push the sky to near white and turn the dark chairs light.
- For STRESS and gradient, also compare the darkroom view at fit and 100 % with the export. The consistency numbers above say they should match; STRESS's sampling noise is visible at 100 % only.
