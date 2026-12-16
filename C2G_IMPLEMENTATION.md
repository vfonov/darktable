# Task: color-to-gray (c2g) module for darktable, three algorithms plus one optional

Implement a darktable processing module, `c2g` ("color to gray"), in my darktable fork. It has a **method** selector with three algorithms, so I can compare them on the same image:

1. **STRESS**: a port of GEGL's `gegl:c2g` (what GIMP's *Colors → Desaturate → Color to Gray* uses). Local, with random sampling.
2. **Global**: contrast-preserving decolorization (Lu, Xu & Jia; GcsDecolor variant). One image-wide gray mapping.
3. **Gradient**: gradient-domain conversion (structure tensor → target gradient → reintegration), after Farup, Pedersen & Alsam 2018.
4. **STRESS-AD** (optional, after 1–3 work): STRESS with the envelopes computed by anisotropic diffusion instead of random sampling, after Sagvold & Farup 2023. Same idea as method 1 without its noise; it reuses the diffusion solver from method 3.

The goal is a fair comparison of how they look, not a polished upstream contribution. Correctness and matching preview/export come first, then speed.

---

## 0. Environment and ground rules

- You are in my Docker dev container (Ubuntu 26.04). darktable build deps, ccache, pocl (CPU OpenCL), the NVIDIA OpenCL ICD, Xvfb/xdotool, ImageMagick, exiftool, `gegl` and a Python venv (numpy, opencv-python-headless, scipy, tifffile, pillow) are installed.
- Source: my darktable fork in `/app/darktable` (clone with `--recurse-submodules` if it isn't there). Work on a branch `c2g`, starting from the latest `release-5.x.y` tag, **not** `master`.
- Test raws: `/test-images` (read-only).
- Build:
  `./build.sh --prefix /opt/darktable-c2g --build-type RelWithDebInfo --install`
- **Never touch my real darktable library.** Always run darktable or darktable-cli with `--configdir /tmp/dt-c2g-test` (or another throwaway dir).
- Keep upstream changes minimal so rebasing stays easy:
  - new files under `src/iop/` (module) and `tools/c2g/` (prototypes and comparison scripts)
  - one `add_iop(...)` line in `src/iop/CMakeLists.txt`
  - entries in `src/common/iop_order.c`
  - nothing else in upstream files unless unavoidable; if so, explain why in the commit message.
- Commit in small, working steps with clear messages. Don't push.
- Licensing: darktable is GPL-3.0+, GEGL is LGPL-3.0+. Porting GEGL code is fine; keep its copyright notice in the ported parts.
- Before writing module code, **read 2–3 existing modules in this exact source tree** to confirm the current API: process signature, introspection comments, `modify_roi_in`, `tiling_callback`, GUI helpers. Candidates: `src/iop/monochrome.c` (simple), `src/iop/colorcalibration.c` (gray mixing, auto-estimation from the image), `src/iop/toneequal.c` (preview-pipe statistics, scale-aware filtering). Don't rely on memory of the darktable API; it changes between releases.

---

## 1. References to read first

- GEGL c2g source: `operations/common/c2g.c` and `operations/common/envelopes.h` in GEGL (`apt-get source gegl` or GitHub `GNOME/gegl`). Kolås, Farup & Rizzi, *Spatio-Temporal Retinex-Inspired Envelope with Stochastic Sampling: A Framework for Spatial Color Algorithms*, Journal of Imaging Science and Technology 55(4), 040503, 2011, doi:10.2352/J.ImagingSci.Technol.2011.55.4.040503. PDF: https://ivarfa.folk.ntnu.no/publications/journal/Kolaas_11_jist.pdf
- Sagvold & Farup, *Spatio–Temporal Retinex–Inspired Envelopes with Anisotropic Diffusion*, Journal of Imaging Science and Technology 67(6), 060407, 2023 (presented at Electronic Imaging 2024), doi:10.2352/J.ImagingSci.Technol.2023.67.6.060407. **I have the PDF locally as `JIST_2023_060407_Petter-Sagvold.pdf`**: look for it under `/app` (for example `find /app -name 'JIST_2023_060407*'`); if it isn't there, ask me where it is. Basis for method 4. It replaces STRESS's stochastic sampling, which causes chromatic noise, with an adapted constrained linear anisotropic diffusion that computes the maximum and minimum envelopes.
- Lu, Xu & Jia, *Real-time Contrast Preserving Decolorization*, SIGGRAPH Asia 2012 technical brief: https://www.lxu.me/mypapers/siga12t_color2gray.pdf
- Lu, Xu & Jia, *Contrast Preserving Decolorization with Perception-Based Quality Metrics*, IJCV 2014 (also defines the CCPR/CCFR/E-score metrics): https://www.cse.cuhk.edu.hk/leojia/papers/decolorization_ijcv14.pdf
- OpenCV's `cv::decolor` (in the `photo` module) implements Lu/Xu/Jia. Use its source as a second reference and `cv2.decolor` as a numerical baseline.
- Liu et al., *GcsDecolor: Gradient Correlation Similarity for Efficient Contrast Preserving Decolorization*, IEEE TIP 24(9), 2015.
- Farup, Pedersen & Alsam, *Colour-to-Greyscale Image Conversion by Linear Anisotropic Diffusion of Perceptual Colour Metrics*, CVCS 2018: https://ivarfa.folk.ntnu.no/publications/conference/Farup_18_cvcs.pdf
- Background for method 3: Socolinsky & Wolff (structure tensor + reintegration); Smith et al., *Apparent Greyscale*, Eurographics 2008.

If a paper can't be downloaded from inside the container, say so and work from the details below plus the OpenCV/GEGL sources. Don't guess at equations.

---

## 2. Phase 1: standalone prototypes (before touching darktable)

Write the three algorithms as **plain C99** in a single header-style file, `src/iop/c2g_core.h`, with no darktable dependencies. Both the darktable module and a standalone CLI include it, so the module and the prototype can't drift apart. Hot loops must be C, not Python.

The core API works on float RGB buffers and takes an explicit **scale** (the pixel size relative to the full-resolution image) and **origin** (the buffer's position in full-image coordinates):

```c
typedef struct c2g_roi_t { int width, height; float x0, y0; float scale; } c2g_roi_t;
void c2g_stress  (const float *rgb, float *gray, c2g_roi_t roi, const c2g_stress_params_t *p);
void c2g_global_estimate(const float *rgb, int w, int h, c2g_global_params_t *p); // fills weights
void c2g_global_apply   (const float *rgb, float *gray, size_t npix, const c2g_global_params_t *p);
void c2g_gradient(const float *rgb, float *gray, c2g_roi_t roi, const c2g_gradient_params_t *p);
```

CLI: `tools/c2g/c2g_cli.c` reads and writes 16-bit or float TIFF (libtiff is already a darktable dependency), for example:
`c2g_cli --method stress|global|gcs|gradient [params] in.tif out.tif`

### 2a. STRESS (port of gegl:c2g)
- Port `c2g.c` and `envelopes.h` faithfully: same parameters (radius, samples, iterations, enhance-shadows), same defaults (radius 300, samples 4, iterations 10), and the same colour handling (read what pixel format GEGL requests and match it).
- **Deterministic randomness:** replace GEGL's RNG with a stateless hash (for example splitmix64 or PCG) of (full-image x, full-image y, iteration, sample). The same pixel must get the same samples whatever the tile or zoom.
- **Scale-aware radius:** the radius is defined in full-resolution pixels. On a buffer at `scale`, use `radius_px = radius * scale`, and sample offsets in full-image coordinates mapped into the buffer.
- Validate against `gegl in.tif -o ref.tif -- c2g radius=… samples=… iterations=…`. Randomness means it won't match bit for bit, so compare statistically: mean absolute difference, plus visual side-by-side, and correlation above 0.98 on test images. Report the numbers.

### 2b. Global (Lu/Xu/Jia real-time version, plus GcsDecolor)
- Downsample the input to about 64×64 (area average) for estimation, as the real-time paper does.
- Pixel pairs: 4-neighbour pairs plus a set of random pairs (fixed seed), as in the paper.
- Contrast δ for each pair: CIELAB ΔE computed from the RGB input (use the input space's real primaries; see section 3). Follow the paper/OpenCV for the sign convention.
- Candidates: linear weights (wr, wg, wb) on a 0.1 grid with wr+wg+wb = 1 and all ≥ 0 (66 candidates).
- **Variant "rtcpd":** pick the candidate minimising the bimodal energy
  `E(w) = −Σ log( exp(−(Δg−δ)²/2σ²) + exp(−(Δg+δ)²/2σ²) )`, σ = 0.05.
- **Variant "gcs":** pick the candidate maximising GcsDecolor's gradient correlation similarity. Implement it exactly from the paper.
- Optional, behind a flag: the 2nd-order polynomial model (9 terms) from the ICCP/IJCV version.
- `c2g_global_apply` is a per-pixel mix: `gray = wr*R + wg*G + wb*B` on the same encoding used for estimation (see section 3).
- Validate "rtcpd" against `cv2.decolor` on sRGB 8-bit test images: chosen weights and output should be very close. Report any difference and why.

### 2c. Gradient domain (Farup 2018 style)
- Convert to a perceptual space (CIELAB to start; follow the paper's choice of perceptual metric if it differs).
- Compute the Di Zenzo structure tensor of the colour image from smoothed derivatives. The smoothing σ is in full-resolution pixels, scaled like the STRESS radius.
- Target gradient **G**: direction from the principal eigenvector, magnitude from the square root of the largest eigenvalue. Resolve the sign ambiguity by aligning with the luminance gradient (dot product with ∇L ≥ 0).
- Reintegrate: find gray `g` minimising ‖∇g − G‖² with luminance `L` as the anchor or initial guess. Implement the paper's linear anisotropic diffusion, and as a fallback a plain Poisson solve (multigrid or conjugate gradient) of `Δg = div G`. Fix the free constant so the mean of `g` equals the mean of `L`.
- Parameters: strength (blend factor between ∇L and G), smoothing σ, iterations / solver tolerance.
- **Scale consistency** is the hard part. The result must look the same at preview size and at full size. Prefer a multigrid solver whose number of levels follows the image size, and test preview vs export explicitly (see section 6).

### 2d. STRESS-AD (optional; Sagvold & Farup 2023)
Do this only after 2a–2c pass their validation.
- Read the 2023 paper (local PDF above) and implement its envelope computation exactly: how the diffusion tensor is built, how the constraint keeps the max envelope ≥ the signal and the min envelope ≤ the signal, the number of iterations / time step, and the parameters it exposes. Then apply STRESS's existing color-to-gray step (from the 2a port) to the new envelopes.
- Reuse the anisotropic-diffusion / solver code from 2c where the maths is the same. Factor it into shared functions in `c2g_core.h` rather than copying it.
- The paper's main tasks may be image enhancement rather than color-to-gray. If its formulation for gray conversion differs from STRESS c2g, or the paper doesn't cover gray conversion, say so and explain how you combined them.
- Parameters are in full-resolution pixels and scaled like the others; output must be deterministic and must not depend on tiling or zoom.
- Validate: compared with 2a on the same image, the result should look similar in structure but without the speckle noise. Report a noise measure (for example the standard deviation of the result minus a slightly blurred version, on flat regions) for both, plus the running time.

### 2e. Synthetic test images
Generate in `tools/c2g/make_test_images.py`:
- isoluminant colour patches (red/green, blue/orange, etc. at equal CIE L*), which plain luminance renders flat
- a hue sweep at constant L*
- an Ishihara-like dot pattern
- smooth gradients, to check for banding and halos
- a neutral gray ramp: **every method must leave gray input unchanged (within small tolerance)**.

---

## 3. Colour handling (all methods)

- The module goes in the **display-referred** part of the pipe: in `src/common/iop_order.c`, immediately after `sigmoid` / `filmicrgb` in every order list (check all of them: legacy, v3.0, v3.0 JPEG, v5.0 or whatever this release has).
- Input is in the pipeline's working RGB space (usually linear Rec.2020, but read the actual profile with darktable's `dt_ioppr_get_pipe_work_profile_info` or the current equivalent). Use its real matrix to get XYZ → Lab for δ and for the gradient method.
- The papers assume gamma-encoded sRGB-like values. Add a **parameter `encoding`** (linear / perceptual, default perceptual) that applies an sRGB-like transfer before the RGB mixing or gradient steps and inverts it afterwards, so I can compare both.
- Output: the gray value in all three channels. Keep the alpha/mask channel untouched.
- Common parameter **strength** (0–100 %): blend between plain luminance (Y of the working space) and the method's result. 0 % = luminance, so I can always compare against plain B&W.

---

## 4. Phase 2: the darktable module (`src/iop/c2g.c`)

Parameters (with introspection comments for ranges, defaults and descriptions; version 1):

```c
typedef enum dt_iop_c2g_method_t { C2G_STRESS = 0, C2G_GLOBAL_RTCPD = 1, C2G_GLOBAL_GCS = 2, C2G_GRADIENT = 3, C2G_STRESS_AD = 4 } dt_iop_c2g_method_t;
typedef struct dt_iop_c2g_params_t
{
  dt_iop_c2g_method_t method;  // default C2G_GLOBAL_RTCPD
  float strength;              // 0..1, default 1
  int encoding;                // 0 linear, 1 perceptual (default)
  // STRESS
  float radius;                // full-res px, 2..3000, default 300
  int samples;                 // 1..20, default 4
  int iterations;              // 1..50, default 10
  gboolean enhance_shadows;    // default FALSE
  // global
  float weights[3];            // filled by "estimate", editable
  // gradient
  float grad_strength;         // 0..2, default 1
  float grad_sigma;            // full-res px, default 2
  int grad_iterations;         // default per solver
  // STRESS-AD (method 4): use the paper's parameters; radius above is reused if the paper
  // has an equivalent scale parameter. Add fields here as needed and document them.
} dt_iop_c2g_params_t;
```

GUI:
- method combobox; a notebook or visibility switching so only the active method's controls show
- strength slider and encoding combobox, always visible
- global method: three weight sliders plus an **"estimate from image"** button. The estimate runs on the **preview pipe** buffer (the whole image, downscaled) and writes the weights into params as a normal history item. This keeps results deterministic, editable, copy-pasteable and identical on export. Model the preview-pipe handshake on how `colorcalibration.c` or `toneequal.c` gets image-wide data; use the same locking and hash checks.
- Also offer "estimate automatically when the module is enabled" if it's easy to do cleanly; otherwise skip it and say so.

Pipeline details:
- **STRESS and gradient** need neighbourhood data. Implement `modify_roi_in` to expand the input region by the effective radius (radius × zoom scale, plus solver margins), and `tiling_callback` with the right overlap and memory factor. For the gradient solver, if correct tiling isn't feasible, request processing of the full image (as darktable does for other global modules) and document the memory cost for a 33 MP image.
- Full-image coordinates for hashing and sampling come from `roi_in->x / y` and `roi_in->scale` (check how existing modules convert).
- In the preview pipe and during interactive editing, the **same parameters must produce visually the same result as export** at any zoom. No "quality mode" that changes the look; reduced samples in the preview pipe are fine only if the difference isn't visible.
- Use OpenMP for the CPU path, following the patterns in this source tree.

## 5. Phase 3: OpenCL (after the CPU path is correct)

- Implement `process_cl` for the per-pixel parts first (global apply, colour conversions), then STRESS sampling, then the gradient solver. Each is optional: fall back to CPU where not implemented.
- Kernels go in `data/kernels/c2g.cl`, registered like other modules' kernels.
- Verify three ways on the same image: CPU, pocl (CPU OpenCL) and the NVIDIA GPU (`clinfo -l` shows both). Report the maximum absolute difference between each pair; a tolerance like 1e-4 on [0,1] data is fine.
- Report timings from `darktable -d perf` for each method on a full-size raw, CPU vs GPU.

## 6. Phase 4: comparison and verification tools

1. **`tools/c2g/compare.sh` / `compare.py`**: for each image in `/test-images` and the synthetic set, produce (via darktable-cli with generated XMP sidecars and a throwaway configdir):
   - colour original (same edit, module off)
   - plain luminance (strength 0)
   - darktable's color calibration gray tab default, if easy to reproduce
   - GEGL c2g (external `gegl` on the exported TIFF) and the module's STRESS
   - `cv2.decolor`, module global-rtcpd and global-gcs
   - module gradient
   - module STRESS-AD (if implemented), next to STRESS so the noise difference is easy to see
   
   Output a labelled contact sheet per image (PNG) and one `index.html` with all sheets plus a table of metrics.
2. **Metrics:** CCPR, CCFR and E-score (Lu/Xu/Jia; reimplement from the IJCV paper, Python is fine since they run on small images), plus processing time. Note in the report that metrics don't replace looking at the pictures.
3. **Preview/export consistency test:** for STRESS, gradient and STRESS-AD, render the full image at 100 % and at 25 % size (darktable-cli `--width`/`--height` or `--hq` options), downscale the full one to the same size, and report the difference. This catches the zoom/scale bug.
4. **Invariance tests:** neutral gray ramp unchanged; uniform colour image stays uniform; each method deterministic (two renders identical).
5. **GUI smoke test:** start darktable under Xvfb with the test configdir, open an image in the darkroom, enable the module, switch methods, and take screenshots (xdotool + ImageMagick `import`). Save them in `tools/c2g/screenshots/`.

Make the XMP generation a small helper. The module's params are stored hex-encoded in the XMP history, so build them from the struct layout. Introspection gives the layout; keep the struct packed and documented.

## 7. Deliverables and report

- Branch `c2g` with small commits; `git log` should tell the story.
- A file `tools/c2g/README.md` covering:
  - how to build, run the comparison, and read the contact sheets
  - for each method: what was implemented, deviations from the paper or reference, known limitations
  - validation numbers (vs GEGL, vs `cv2.decolor`, CPU vs pocl vs GPU, preview vs export, timings)
  - what I should look at visually and on which test images.
- At the end, tell me:
  - what works, what doesn't, and anything you skipped and why
  - the exact commands to build and run darktable with the module from my host (using the container's `/opt/darktable-c2g` install and `--configdir`), and to rerun the comparison.

## 8. Order of work

1. Read references and the existing darktable modules (section 0–1). Summarise anything that changes this plan before coding.
2. `c2g_core.h` + CLI + synthetic images; global method first (simplest, validated against OpenCV).
3. STRESS port, validated against GEGL.
4. Gradient method.
5. darktable module, CPU only, global method first, then STRESS, then gradient.
6. Comparison tools and consistency tests.
7. STRESS-AD (2d), first in `c2g_core.h` + CLI, then in the module.
8. OpenCL.
9. README and report.

If you get stuck on something for more than a couple of attempts (especially tiling or the preview-pipe handshake), stop, write down what you tried, and ask me rather than working around it in a way that changes how the algorithms behave.
