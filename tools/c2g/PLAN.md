# Plan: c2g (color-to-gray) module for darktable — red-green TDD

## Context
Implement `C2G_IMPLEMENTATION.md`: a darktable iop `c2g` with three decolorization methods (STRESS port of gegl:c2g, global Lu/Xu/Jia rtcpd + GcsDecolor, Farup-style gradient domain). The goal is a fair visual comparison where preview and export match. Work is done test-first: for every unit, write a failing test, run it (red), implement until it passes (green), then commit test and code together. Each commit builds and passes its tests.

## Findings from step 1 (these change the spec)
- **Repo location:** the source is `/app` itself (branch `c2g` at tag `release-5.6.2`), not `/app/darktable`. No `build/` directory yet; `/opt/darktable-c2g` is empty.
- **`cv2.decolor` is not the real-time method.** OpenCV (`contrast_preserve.{cpp,hpp}`) implements the ICCP/IJCV version: a 2nd-order, 9-term polynomial with iterative weight updates, σ=0.02, weak-order α, gradients on an image resized to h+w≤800, and output min-max normalised. Its weights can't be compared with the 66-candidate search. Instead:
  (a) rtcpd is validated against a small numpy reference of the real-time paper (exact weights expected);
  (b) the optional `--poly` mode (9 terms, OpenCV's solver) is validated against `cv2.decolor` (output correlation > 0.99, MAD reported);
  (c) rtcpd vs `cv2.decolor` output is reported, not asserted.
- **GEGL c2g works on linear data:** input `RGBA float`, output `YA float`. A faithful match is therefore `encoding=linear`. Samples: golden-angle angle LUT, radius = u^2·R (RGAMMA=2), out-of-image samples retried with no limit, transparent samples retried up to `samples` times.
- **STRESS cannot leave a gray ramp unchanged.** It is a local retinex and remaps tones by design (GEGL behaves the same). For STRESS the invariance test asserts R=G=B and monotonicity on the ramp, not identity; the README will say so. Global (Σw=1) and gradient (G=∇L for neutral input) are tested for identity.
- **Farup 2018** (PDF supplied by the user at `/app/Colour-to-Greyscale_…pdf`, untracked), cross-checked with his GPL-3 code `ifarup/colourlab` (`image.py:c2g_diffusion`), which the paper names as its implementation:
  - Structure tensor S_ij = g_μν ∂_i u^μ ∂_j u^ν (Eq. 1). Eigenvector sign chosen so e⁺·∇L* ≥ 0.
  - v = e⁺√λ⁺ (Eq. 2) or e⁺√(λ⁺−λ⁻) (Eq. 3). The paper found no visible difference and used Eq. 3.
  - D = Eᵀ diag(d(λ⁺), d(λ⁻)) E (Eq. 6). Steady state of ∂c/∂t = ∇·(D(∇c−v)), c ∈ [0,1] (Eq. 8). Isotropic fallback: D = I (Eq. 4/5).
  - Discretisation: forward differences for gradient and tensor, backward for divergence (a matched adjoint pair, which CG needs). The code's default is centred, but I follow the paper.
  - **Metric:** the paper's best is Euclidean ΔE99, i.e. Euclidean distance in DIN99 (colourlab `space.din99`):
    - L99 = 105.51·ln(1+0.0158 L*)
    - e = a cos16° + b sin16°, f = 0.7(−a sin16° + b cos16°)
    - C99 = ln(1+0.045 C)/0.045, scaled onto (e, f)
    - Both Lab and DIN99 are implemented. Default is DIN99, per the spec's "follow the paper's choice".
  - **Conflict, paper vs code:** the paper's Eq. 7 has d = 1/(1+κλ²) with κ = 1e4. The code has 1/(1+λ/κ²) with κ = 1e-2, which is 1/(1+1e4·λ), linear in λ. I follow the code, because it produced the paper's images. The paper's form is a core/CLI switch for comparison, and the README records the discrepancy. λ is measured in colour units (0–100 scale) per **full-resolution** pixel, λ_full = λ_buf·scale², so the edge-stopping doesn't depend on zoom.
  - Init and output: c = L*/100. Clip to [0,1] at the end. This deviates from the paper's projection at every step (documented).
  - **Decision (yours):** defaults are √λ1 and a σ-smoothed tensor, with a magnitude switch for Eq. 3. σ=0 reproduces the paper's unsmoothed tensor. Solve to steady state with MG-preconditioned CG. The paper's explicit Euler with a fixed iteration count depends on scale, so it is not used in the module. It is available only as a CLI reference mode (`--grad-solver explicit --nit N`, dt=0.25) to show how the paper's partial-diffusion look compares with the steady state.
  - **Risk:** d ≈ 1e-4 at strong edges makes the system badly conditioned. MG coarsening uses averaged D (Galerkin-like). If CG/MG doesn't reach tolerance in reasonable time after two attempts, I stop and ask.
- **GcsDecolor** (PDF supplied by the user at `/app/GcsDecolor_…pdf`; it stays untracked and is never committed). The "gcs" variant is **GcsDecolor2** (Sec. IV, Alg. 2):
  - `Gcs(w) = −Σ_{(x,y)∈P} Σ_{c∈{r,g,b}} 2(|I_c,x−I_c,y|+ε2)|g_x−g_y| / ((|I_c,x−I_c,y|+ε2)² + |g_x−g_y|²)`, ε2 = 0.25.
  - g = Σ w_c I_c over the same 66 candidates (w ≥ 0, Σw = 1). Pick the candidate with the **minimum** Gcs, i.e. maximum similarity.
  - P: 64×64 downsample, 64² random pairs plus local pairs. Pairs with RGB Euclidean distance < 0.07 are deleted.
  - Works directly in RGB (no Lab, no δ). Our `encoding` param decides linear vs gamma-encoded RGB; the paper uses gamma-encoded.
  - GcsDecolor1 (the iterative ADMM solver) is out of scope.
  - The paper says [11] (rtcpd) also dropped pairs below 0.07 in its experiments, though the rtcpd brief doesn't say so. Core param `pair_threshold`: default 0 for rtcpd (per its paper), 0.07 for gcs. The CLI exposes it for comparison.
- **The IJCV metrics** are extracted: CCPR = fraction of pairs with δ≥τ that keep |Δg|≥τ; CCFR = 1 − #{δ≤τ}/|Θ| over Θ = pairs with |Δg|>τ; E = harmonic mean. Pairs are sampled at random (10·Z pairs, 15 repeats), τ averaged over 1..15, and g is scaled to L* units 0..100.
- **cmocka and pytest are not installed** (and I won't install anything). C tests use a tiny assert harness; Python tests use stdlib `unittest`.
- **One unavoidable extra upstream edit:** `data/kernels/programs.conf` (OpenCL kernel registration). It will be explained in its commit message.

## darktable API confirmed in this tree
- `process(self, piece, ivoid, ovoid, roi_in, roi_out)`, `process_cl(..., cl_mem, cl_mem, ...)`, `tiling_callback(self, piece, roi_in, roi_out, dt_develop_tiling_t*)`, and `commit_params`, `init_global`, `cleanup_global` (`src/iop/monochrome.c`).
- Introspection: `DT_MODULE_INTROSPECTION(1, dt_iop_c2g_params_t)`, `// $MIN $MAX $DEFAULT $DESCRIPTION`, enum values with `$DESCRIPTION` (`src/iop/sigmoid.c:42-59`). GUI uses `dt_bauhaus_slider_from_params`, `dt_bauhaus_combobox_from_params`, `dt_bauhaus_toggle_from_params` and `gui_changed` for visibility.
- Downscale factor: `piece->iscale / roi_in->scale` (monochrome.c:211). Full-image request in `modify_roi_in`: `roi_in->x=0 … width=piece->buf_in.width*scale` (`cacorrect.c:1233`, `finalscale.c:107`).
- Working profile: `dt_ioppr_get_pipe_work_profile_info(piece->pipe)` → `matrix_in` (RGB→XYZ) (`channelmixerrgb.c:2125-2147`).
- Estimate handshake: button sets a flag under `dt_iop_gui_enter_critical_section` and calls `dt_dev_reprocess_preview` (`channelmixerrgb.c:2907`). The preview pipe's `process` estimates when `dt_pipe_is_preview(piece->pipe)` and stores the result in gui data, together with `dt_dev_pixelpipe_piece_hash` (`toneequal.c:1011`). A `DT_SIGNAL_DEVELOP_PREVIEW_PIPE_FINISHED` handler copies it into params, calls `dt_dev_add_history_item` and `gui_update` (`basicadj.c:270-300`, signal hook at `basicadj.c:671`).
- iop order: 5 tables (`legacy`, `v30`, `v50`, `v30_jpg`, `v50_jpg`) in `src/common/iop_order.c`. Insert `c2g` right after `filmicrgb` (between it and the next entry) in each.

## Files
New: `src/iop/c2g_core.h`, `src/iop/c2g.c`, `data/kernels/c2g.cl`, and `tools/c2g/{Makefile, c2g_cli.c, make_test_images.py, ref_rtcpd.py, metrics.py, xmp.py, compare.py, compare.sh, gui_smoke.sh, README.md, tests/test_core.c, tests/test_*.py, screenshots/}`.
Upstream edits: `src/iop/CMakeLists.txt` (one `add_iop(c2g "c2g.c")`), `src/common/iop_order.c` (5 entries), `data/kernels/programs.conf` (one line).

## Repo hygiene
- Add both PDFs and `tools/c2g/out/` to `.git/info/exclude`, which is local-only, so no upstream `.gitignore` edit is needed. `C2G_IMPLEMENTATION.md` stays untracked unless you want it committed.
- Reference sources (GEGL c2g.c/envelopes.h, OpenCV contrast_preserve, Farup colourlab) are read from the scratchpad. Ported GEGL code keeps its LGPL-3+ copyright header inside `c2g_core.h`.

## Test harness (commit 1)
- `tools/c2g/Makefile`: `make test` builds `tests/test_core.c` (gcc -std=c99 -O2 -fopenmp, includes `../../src/iop/c2g_core.h`) and runs it, then `python -m unittest discover tools/c2g/tests`. `make cli` builds `c2g_cli` (-ltiff). Integration tests (darktable-cli) sit behind `make itest`.
- `test_core.c`: `CHECK(cond)`/`CHECK_NEAR(a,b,tol)` macros, counts failures, exits non-zero.
- Red check: the first test (`c2g_core.h` exists and `c2g_srgb_oetf(0.5)` ≈ 0.7354) fails, then passes once the header is added.

## Phase 1: core + CLI (each bullet = red test → code → commit)
1. **Colour utilities**: sRGB-like OETF/EOTF round-trip; RGB→XYZ via a caller-supplied 3×3 (for sRGB, Rec.709 D65 Lab white → L*=100, a=b≈0); Lab of a known patch vs a hand-computed value; luminance Y from the matrix's row 1.
2. **Synthetic images** (`make_test_images.py`, float TIFF linear Rec.709 and 16-bit sRGB): tests check the isoluminant patches have equal L* (±0.5), the hue sweep has constant L*, the ramp is neutral, and the Ishihara dots differ in hue only.
3. **TIFF I/O + CLI skeleton**: read 16-bit and float, write float, round-trip test; `--method luminance` output = Y.
4. **Global rtcpd**:
   - tests: 66 candidates enumerated; 64×64 area downsample of a constant image stays constant; pair set is deterministic (fixed seed); energy matches the numpy reference on a fixed tiny set; chosen weights equal `ref_rtcpd.py` on all synthetic images; isoluminant red/green gives a non-flat output; neutral ramp unchanged (<1e-5); `apply` = weighted sum.
   - impl: δ = ΔE/100 (OpenCV scale), σ=0.05, 4-neighbour + 64² random pairs from a splitmix64 fixed seed, encoding applied before mixing.
   - `--poly`: 9-term model with OpenCV's iteration. Test: corr > 0.99 against `cv2.decolor` on the sRGB synthetic set and on downsized exports of the test raws; MAD is reported.
5. **STRESS**:
   - tests: hash is stateless (same (x,y,it,s) → same sample, independent of call order); a tiled run (4 tiles plus margins) is bit-identical to a whole-buffer run; radius scales correctly (scale=0.25 with radius/4 on a box-downsampled image vs downsampled full-res output, corr > 0.98); uniform colour stays uniform; output is R=G=B and monotone on the gray ramp; enhance_shadows path exercised; two runs identical.
   - GEGL validation test (`test_gegl.py`): `gegl in.tif -o ref.tif -- c2g radius=… samples=… iterations=…` on linear float TIFFs, CLI with `--encoding linear`. Assert corr > 0.98, report MAD. Check the written TIFF's encoding first.
6. **Gradient**:
   - tests:
     - DIN99 transform vs a numpy port of colourlab's `din99` on random Lab (1e-4); L99(100) = 100.
     - Gaussian smoothing scaled by σ·scale.
     - The structure tensor of a pure-L ramp gives λ1 = |∇L|², λ2 = 0, direction ∥ ∇L; sign alignment.
     - Backward `div` = −adjointᵀ of forward `grad` (inner-product test).
     - d(λ) for both forms.
     - The solver converges on a manufactured solution (residual < tol).
     - mean(g) = mean(L).
     - Neutral ramp returned within 1e-3 for the **Lab** metric. For DIN99 the ramp maps through L99, so the test asserts R=G=B and monotone, and the README notes it.
     - The isoluminant patch boundary gets a non-zero step.
     - Scale consistency: scale 0.25 on a downsampled input vs the downsampled full result, MAD < 0.01.
     - Deterministic.
     - The CLI explicit mode matches a numpy port of `c2g_diffusion` (forward/backward differences) on a 64×64 image after 50 steps (1e-4).
   - impl:
     - metric Lab or DIN99 (scaled so white = 1); V = ∇L + grad_strength·(G−∇L).
     - Steady state of div(D(∇g−V)) = 0 with Neumann BCs.
     - Solver: CG preconditioned by a geometric multigrid V-cycle; levels = ⌊log2(min(w,h)/8)⌋; stop at relative tolerance (`grad_iterations` = max CG iterations).
     - Isotropic fallback (D = I) uses the same solver. Clip to [0,1] at the end.
   - Params added to the module struct: `grad_metric` (0 Lab, 1 DIN99, default 1), `grad_magnitude` (0 Eq. 2, 1 Eq. 3), `grad_diffusion` (0 anisotropic default, 1 isotropic Poisson). κ is a fixed constant (1e4, code form). Core and CLI also expose κ and the d-form.
7. **GcsDecolor2** (done right after rtcpd, since it shares the 64×64 downsample, pair pool and candidate loop):
   - tests: Eq. 18 on a 3-pair hand-computed example (C vs numpy, 1e-6); the pair filter drops pairs with RGB distance < 0.07; the objective is bounded in [−3|P|, 0]; chosen weights match a numpy reference of Eq. 18 on all synthetic images; isoluminant red/green gives a non-flat output; neutral ramp unchanged; deterministic.

## Phase 2: darktable module (CPU)
Build once: `./build.sh --prefix /opt/darktable-c2g --build-type RelWithDebInfo --install`. Integration tests run `darktable-cli --core --configdir /tmp/dt-c2g-test …` on generated XMPs.
1. **Skeleton + XMP helper**: params struct as in the spec, plus `grad_metric`, `grad_magnitude` and `grad_diffusion` (see Phase 1 step 6). It is documented as packed: all fields 4 bytes, no padding. `xmp.py` packs it with `struct` in field order and writes `darktable:history` with `operation="c2g"`, `modversion=1`, hex params, `blendop` default.
   - red tests: `xmp.py` hex length = sizeof (asserted from the C side by a tiny `offsetof` dump program compiled against `c2g.c`'s struct copy in `c2g_core.h`); the module loads; strength 0 gives export = luminance (R=G=B, compared with the core luminance on the same TIFF input).
2. iop_order entries + `add_iop`. Test: `darktable-cli` on a raw with c2g enabled produces gray output; the module sits after filmicrgb/sigmoid in all 5 tables (grep test over `iop_order.c`).
3. **Global**: apply from params, using the work-profile matrix. The estimate button follows the colorcalibration/basicadj handshake (flag + lock + piece hash + preview-finished signal → history item). Test: rtcpd weights set via XMP give export = CLI output on the same exported input TIFF (max diff < 1e-4). GUI estimate is checked in the smoke test. Auto-estimate on enable is added only if it can hook cleanly into the enable toggle; otherwise skipped and noted.
4. **STRESS**: `modify_roi_in` expands by ceil(radius·scale)+1, clamped to the image. Full-image coordinates are (roi_in->x + i)·iscale/roi_in->scale (to be verified against an existing module during implementation). `tiling_callback`: overlap = margin, factor 2.5. Tests: export at 100 % vs 25 % (`--width`) after downscale; tiled run (forced small `host_memory_limit`) = untiled; determinism.
5. **Gradient**: `modify_roi_in` requests the full image; tiling disabled for this method (`tiling->factor` set high enough that darktable refuses to tile; documented). README states memory for 33 MP: ~22 floats/px ≈ 2.9 GB. Tests: the same 100 %/25 % consistency and determinism.
6. **Shared**: strength blend with Y in linear space; alpha untouched; `encoding` used for global/STRESS (gradient always integrates L*, the combo is insensitive there; documented).

## Phase 3: comparison and verification tools
- `metrics.py` (CCPR/CCFR/E, unit-tested on hand cases: identity Lab-L gray, constant image, noise map gives low CCFR); `compare.py`/`compare.sh` produce per-image contact sheets (colour, luminance, colorcalibration gray default if reproducible via XMP, GEGL c2g, STRESS, cv2.decolor, rtcpd, gcs, gradient) and `index.html` with a metrics + time table. Output goes to `/app/tools/c2g/out/` (gitignored).
- Consistency (100 % vs 25 %), invariance (ramp, uniform, determinism) as `make itest`.
- `gui_smoke.sh`: Xvfb + xdotool + `import` → `tools/c2g/screenshots/`.

## Phase 4: OpenCL
`data/kernels/c2g.cl`: per-pixel apply/colour conversions → STRESS sampling (same hash, golden-angle LUT uploaded) → gradient solver (smoothing, tensor, CG/MG kernels). Each piece has a CPU fallback. Tests: CPU vs pocl vs NVIDIA (`--conf opencl=…`, `opencl_device_priority`), max abs diff ≤ 1e-4 per pair for each method; timings from `-d perf` on a full-size raw.

## Phase 5: README and report
`tools/c2g/README.md`: build and run, how to read the sheets, per-method implementation notes and deviations (as listed in the findings above), all validation numbers, what to look at and on which images, and the note that metrics don't replace looking at the pictures. Final message: works / doesn't / skipped, plus exact host commands.

## Verification (end-to-end)
- `make -C tools/c2g test` (unit + reference tests, all green)
- `./build.sh --prefix /opt/darktable-c2g --build-type RelWithDebInfo --install`
- `make -C tools/c2g itest` (darktable-cli: luminance, all methods, consistency, invariance, CPU/pocl/GPU)
- `tools/c2g/compare.sh` → open `tools/c2g/out/index.html`
- `tools/c2g/gui_smoke.sh` → inspect `tools/c2g/screenshots/`
- Always `--configdir /tmp/dt-c2g-test`; never the real library.
