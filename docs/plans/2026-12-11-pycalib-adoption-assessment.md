# pycalib adoption assessment: what to learn, what to adapt, what to avoid

**Date:** 2026-12-11 · **Branch:** `explore/pycalib-calibration-adoption` (from
`feat/calibration-import-packages`) · **Source examined:** `alexlib/pycalib@030eecd`
(the alexlib fork is upstream `nbhr/pycalib` plus a merge commit and a `.gitignore`
line — tree-identical otherwise), cloned and read locally; its BA and distortion
tests were run, and its projector was cross-checked against OpenCV.

**Question:** does `nbhr/pycalib` offer anything worth adapting into openptv2's
calibration stack — in simplicity, clarity, accuracy, convenience, or speed?
And how do its documentation and examples work, as a pattern?

**Short answer:** pycalib is a teaching library whose *design patterns* transfer
well (observation-triplet bundle adjustment with tied-parameter masks, synthetic-first
notebooks that double as tests, a concrete speed ladder in its README), while its
*code* should be adapted selectively and never copied wholesale — it contains at
least one verified projector bug, an unconditional-import packaging flaw, and no
refraction model at all. openptv2 is already at parity on sparse bundle adjustment
in most joint fits; the gaps worth closing are specific and listed at the end.

---

## 1. What pycalib is

Shohei Nobuhara's "Simple Camera Calibration in Python for Beginners"
(Apache-2.0, PyPI `pycalib-simple`, version `2026.07.22.1`). Pure Python over
NumPy/SciPy/OpenCV(-contrib)/matplotlib/skimage. Self-described scope (README):
*"minimal examples to demonstrate the concept for beginners… for large-scale,
realtime, accurate, robust, production-quality implementations… consult your
advisor."* That disclaimer is accurate and should be kept in mind throughout:
several findings below are places where the teaching simplifications leak.

Layout (14 modules, ~4,300 lines of library code):

| Module | Contents |
|---|---|
| `calib.py` (620 lines) | DLT triangulation (single/multi-point), undistort/distort via OpenCV, 2-view essential pose (`excalib2`), N-view extrinsic bootstrap (`excalibN`: pairwise essential → linear pose registration → triangulate), pose registration (Martinec–Padjla / Jiang–Cui–Tan), `Camera` helper class, `lookat`, absolute orientation |
| `ba.py` (514) | The centrepiece: sparse bundle adjustment over a 17-parameter camera vector (rvec, tvec, single `f`, u0, v0, k1, k2, p1, p2, k3, k4, k5, k6 — rational distortion), with **integer mask semantics** (0 = fixed, unique positive = free, repeated positive = tied/shared), per-point masks, per-observation weights, per-observation 2×2 covariance whitening, robust losses, `jac_sparsity` |
| `bal.py` | Read/write the Wu BAL bundle-adjustment benchmark format; cam9↔cam17 conversion; UV flip helper |
| `robust.py` (531) | Pandas-DataFrame triangulation: pair consensus and RANSAC over camera subsets, multiprocessing, optional BA refinement per point |
| `stereo.py`, `homography.py`, `mirror.py`, `sphere.py`, `circle.py`, `diamond.py` (ChAruCo diamond detection), `timestamp.py` (QR-code time-sync), `rotation.py` (6D rotation repr.), `plot.py`, `util.py` (YAML/JSON calib save/load, checks) | Topic modules following the same one-algorithm-per-function style |

The flagship worked example is a complete calibration of a 15-camera GoPro rig in
four notebooks: ChAruCo intrinsic calibration → ChAruCo keypoint detection →
bundle adjustment from 2D–2D correspondences → floor-marker scale/orientation
alignment. That pipeline shape — *intrinsics from a board, extrinsics from shared
2D observations, scale from a known object* — is the most strategically relevant
thing in the repo for openptv2 (see §4.3).

## 2. How its documentation and examples work

pycalib has no docs site. The documentation system is three layers:

1. **README as index (126 lines).** Categorised notebook links (Single camera /
   Multiple cameras / Mirror / 3D–3D / Circle–Sphere, plus the GoPro example),
   installation (`pip install pycalib-simple`), and an honest usage disclaimer
   (Colab links included; "most of them do not run properly as-is" in Colab
   because data files don't clone). It closes with development philosophy,
   quoted in §5.4 because it is genuinely good advice.
2. **Notebooks as documentation *and* examples (26 `.ipynb`, ~15 cells each).**
   Consistent anatomy: Libraries → Synthetic data (ground truth stated up front)
   → algorithm → noisy/real variant → verification plot/assert. Examples are
   runnable offline after clone because `data/` bundles real datasets
   (GoPro image sets, floor, kp) — but the pip package excludes `ipynb/` and
   `tools/` entirely.
3. **Tests that enforce the docs.** `tests/test_ipynb.py` executes every notebook
   via `testbook` (600 s timeout each); the `Makefile` `unittest` target also
   *fails the build* if a notebook has no test or is not mentioned in the README.
   Unit tests are synthetic ground-truth asserts plus the BAL ladybug benchmark
   with cost thresholds (`test_ba.py`: 49 cameras, 7776 points, cost < 9963).

Strengths: the synthetic-first pattern makes every algorithm self-verifying
("objective returns zero for ground-truth parameters" is their stated method);
notebook-as-test keeps examples honest; the README index is scannable.

Weaknesses: no API reference beyond docstrings (the `ba.py` docstrings are
actually good NumPy-style), no versioned docs, notebook execution in CI is
expensive and brittle (Colab disclaimer is a symptom), and `tools/` GUI scripts
sit outside the tested surface.

**Contrast with openptv2:** we run the heavier system — MkDocs site (course,
recipes, tutorials, reference), marimo notebooks for interactive UI, pytest unit
tests over fixtures in `test_data/`, and recipe commands that CI actually runs
on bundled data. Our docs are richer and navigable; pycalib's are cheaper to
keep honest *for algorithms*. The transferable idea is not their tooling but
their discipline: small synthetic notebook per algorithm, executed in CI, with
ground-truth asserts — applied selectively (see §6, item D2) rather than to
every notebook we own.

## 3. What we verified by running it

- `tests/test_ba.py` + `tests/test_distortion.py`: **pass** (BAL 49–7776 BA in
  ~10 s total with numeric Jacobian + `jac_sparsity`, `x_scale='jac'`,
  `ftol=1e-4`).
- **`ba.project` tangential-distortion bug (verified):** the `v` equation uses
  `p1·(r² + 2x²)` where OpenCV's model requires `p1·(r² + 2y²)`. Against
  `cv2.projectPoints` with a rational 8-coefficient model: max error **0.70 px**
  when `p1 ≠ 0`, exactly 0 when `p1 = p2 = 0`. Their distortion test does not
  cover `ba.project` (it tests the cv2-based `calib.distort_points`), so the bug
  survives their suite — a concrete warning for any copied projector, and for
  our own Python-side projectors (mitigation already practised in the import
  work: cross-check every projector against the Cython `img_coord`).
- **Packaging flaw (verified):** `pycalib/__init__.py` unconditionally imports
  `robust`, which imports `pandas` and `tqdm` — neither is in
  `setup.py:INSTALL_REQUIRES`. A clean `pip install pycalib-simple` therefore
  fails on `import pycalib`. (We hit exactly this in the openptv2 venv.)
- **`pose_registration_T` sign fix** returns after processing only the first
  camera pair (the `return` is inside the loop) — fragile for the ambiguous-sign
  correction it exists to make.
- `excalibN` normalises scale by `‖t_est[1]‖` (camera 0–1 distance) with no
  anchor concept; two-view and registration stages are up-to-scale throughout.

None of this is disqualifying — it is consistent with the project's stated
teaching scope — but it sets the adaptation rule: **reimplement ideas, verify
against independent oracles, do not paste code.**

## 4. Comparison by dimension

### 4.1 Simplicity

pycalib's core API is genuinely simpler than ours where it counts:

- **Observation triplets as the universal BA input:**
  `bundle_adjustment(camera_params, points_3d, camera_indices, point_indices, points_2d)`
  — one array shape serves PnP, `calibrateCamera`-style fits, moving/zoom camera
  rigs, and full SfM. openptv2 has five bespoke `least_squares` drivers
  (`autocalibration` joint plate + tracer, `selfcal`, `plate_bundle`, dumbbell ×2)
  with five parameter-pack layouts.
- **Integer masks** express fixed/tied/shared parameters declaratively
  (shared intrinsics for identical lens barrels; fixed reference camera;
  known-geometry points via `point_mask`). openptv2 expresses the same ideas
  ad hoc per solver (`hold_cam`, `--fixed-cams`, shared-`cc` sweep).
- Plain functions, no Cython build, `setup.py`-only packaging.

Our complexity is mostly *domain*-driven, not accidental: the glass/multimedia
model, `.ori`/`.addpar` ecosystem, splitter quadrants, and the
detect→match→track pipeline have no pycalib counterpart. The simplification
opportunity is at the solver layer only (§6, item A1).

### 4.2 Clarity

- pycalib: docstrings with Parameters/Returns on the important functions,
  notebooks that narrate conventions (`cameramodel.ipynb`'s "Important notes" —
  handedness, projection model, image coordinates, distortion model — is a
  checklist our hub plan already converged on independently in its Appendix B),
  and a README that teaches method, not just usage.
- openptv2: far more written guidance overall (course, recipes, best-practices,
  worked examples with failure post-mortems), and hard-won PTV-specific clarity
  pycalib lacks — gauge/scale-bias warnings for self-calibration, RCM-vs-RMS
  acceptance criteria, the single-plane `cc` degeneracy. pycalib's
  `excalibN` scale normalisation with no anchor warning is the kind of silent
  trap openptv2's docs explicitly guard against.
- Both codebases have a "conventions bite" history; pycalib's bug (§3) shows
  clarity of *intent* does not substitute for oracle-checked projectors.

### 4.3 Accuracy

| Capability | pycalib | openptv2 |
|---|---|---|
| Distortion | Rational 8-coeff (k1–k6 denominator) in BA; tied `fx=fy` | Brown k1–k3 + decentering + affine + glass-interface tilt; anisotropic via `pix_y` |
| Refraction | none | multimedia ray tracing (the PTV-in-water case) |
| Target detection | OpenCV ChArUco/chessboard/Aruco (subpixel corners), diamond marker | own blob detection + coded-dot plate labeller; ChArUco only via plate scripts' OpenCV calls |
| Bootstrap without a calibration body | essential-matrix pairwise → linear registration → BA (up to scale) | none — every path starts from a known 3D body, imported model, or DLT-seeded points |
| Robustness | robust losses, per-obs covariance whitening, consensus/RANSAC triangulation | robust losses in selfcal/dumbbell; ghost-probability weighting; no per-obs covariance; no subset-consensus triangulation |
| Scale handling | arbitrary normalisation (cam0–cam1 distance), floor-marker alignment in example | explicit anchors (known body / dumbbell) with scale-bias analysis |
| Validation | reprojection RMSE, BAL cost thresholds | RMS **and** RCM/LOCO consistency, epipolar gates, held-out acceptance tests |

Net: pycalib is more accurate for *generic CV* rigs (wide-angle rational models,
board-based intrinsics, body-less extrinsics); openptv2 is more accurate for
*PTV* rigs (through-glass, scale-anchored, consistency-gated). The accuracy
gaps worth closing are board detection and rational-distortion *import*
(already handled by resampling) — not the core model.

### 4.4 Convenience

- pycalib: `pip install pycalib-simple`; YAML/JSON calib save/load
  (`util.load_calib`, compressed-file aware); BAL dataset support; one-call
  `cv2.calibrateCamera` patterns in notebooks; Colab badges (with caveats).
- openptv2: calibrated-rig imports from 5+ packages (now incl. proPTV/MyPTV/
  pyOpenLPT via resampling), GUI + headless + skills surfaces, dataset YAML
  integration, batch pipeline. For a PTV user arriving with a calibration,
  openptv2 is now the more convenient target; for a CV user starting from
  printed boards and images, pycalib's notebook path is still faster to first
  success.

### 4.5 Speed

- pycalib BA: vectorised NumPy projector (one `einsum`-free pass, no per-point
  Python loop in residuals) + numeric Jacobian with `jac_sparsity` colouring —
  the BAL 49-camera/7776-point test finishes in ~10 s. Their own README speed
  ladder is: vectorise → `jac_sparsity` → analytic Jacobian (Maxima/JAX) →
  C++ (Ceres/g2o) / GPU (Theseus). They live at rung 2.
- openptv2: already at rung 2 in selfcal (Huber anneal + sparsity + `lsmr`),
  plate bundle (sparsity + soft_l1), dumbbell (sparsity), and tracer
  self-calibration. **One exception: `joint_plate_bundle_adjust`**
  (`autocalibration.py`) runs dense finite-difference `least_squares` — the
  single clearest speed adaptation (§6, A2). Per-camera flag search is Cython
  and not the bottleneck.
- No analytic Jacobians on either side; the bug in §3 is exactly why that rung
  demands oracle tests before adoption.

## 5. Bugs and risks found in pycalib (evidence for the adaptation rules)

1. `ba.project` tangential term uses `x²` where `y²` is required — verified
   against `cv2.projectPoints` (0.70 px max error at `p1=0.001`; exact when
   `p1=p2=0`, which is why it survives).
2. `import pycalib` fails on a clean pip install (`robust` imports undeclared
   `pandas`/`tqdm`).
3. `pose_registration_T` sign-correction loop returns after the first pair.
4. `Camera` class uses class-level mutable defaults behind name-mangled
   privates (shared-state footgun), and `encode_camera_param` silently ties
   `fy = fx` and drops skew.
5. Loose tolerances by default (`ftol=1e-4`, `verbose=2` default) — fine for
   teaching, not for metrology.

Licence note: pycalib is Apache-2.0, openptv2 is MIT — adaptation is permitted
with attribution (include a NOTICE/credit where code is derived). Given the
bugs, derivation should mean *reimplementation from the documented maths with
oracle tests*, not copying.

## 6. Adaptation options, ranked

### A. Adopt the patterns (small, high value)

| # | Adaptation | Effort | Why |
|---|---|---|---|
| A1 | A shared sparse-BA utility in the observation-triplet style (camera/point index arrays + tied-parameter mask packing + sparsity builder), used by *new* fits; existing drivers migrate opportunistically | M | One tested packing/sparsity implementation instead of five; enables A2–A3 |
| A2 | `jac_sparsity` for `joint_plate_bundle_adjust` (parity with its sibling solvers) | S | Direct speed fix on the one dense joint fit |
| A3 | Per-observation covariance whitening in tracer/self-calibration fits, *if* blob covariances are plumbed from detection (investigate store contents first) | M | Anisotropic blob uncertainty is real PTV accuracy; pycalib's 20-line sqrt-whitening is the pattern |
| A4 | pycalib YAML/JSON (`K/d/R/t/reproj`) and BAL readers as import doors | S | Trivial mapping onto `calibration_from_opencv`/points; BAL is a free benchmark suite |

### B. Prototype before committing (medium, strategic)

| # | Adaptation | Effort | Why / gate |
|---|---|---|---|
| B1 | ChArUco board source: detect corners (OpenCV, in the `calibration` extra) → points → existing bundle. Multi-pose board ≠ single-plane `cc` trap — document like the plate path | M | Convenience: printed board vs coded plate; gate on demo-rig validation vs markerlist import |
| B2 | Body-less extrinsic bootstrap: shared ChAruCo-diamond/keypoint observations across cameras → essential + registration (pycalib `excalibN`) → seed tier, **anchored** by dumbbell/known-length (their step-4 floor alignment is our `KnownBody`/`Dumbbell` pattern) | L | Only path for rigs that cannot host a calibration body; scale-gauge discipline is ours to add — pycalib's silent normalisation must not be copied |
| B3 | Subset-consensus triangulation as a correspondence validator (concept from `robust.py`, without its pandas/multiprocessing design) | M | Occlusion-heavy >4-camera matching; must beat/reconcile with existing LOCO + ghost-probability machinery |

### C. Explicitly not adopted

- Copying `ba.project`/`calib.py` code (bug above; conventions differ: tied
  `fx=fy`, pixel-unit models, no glass).
- Rational k4–k6 in `.addpar` — a Cython model change; Door-C resampling
  already imports such models faithfully inside their fitted volume. Revisit
  only with a demonstrated wide-angle need.
- Ceres/g2o/Theseus reimplementation (their rung 6) — disproportionate.
- Replacing the `.ori` physical model or the detect→match→track pipeline;
  pycalib has no refraction, no scale-anchor discipline, and no PTV tracking.

### D. Documentation/example pattern

| # | Adaptation | Effort |
|---|---|---|
| D1 | Promote the conventions checklist (pycalib `cameramodel.ipynb` “Important notes” ≈ our hub Appendix B) into a short user-facing page linked from the calibration course page | S |
| D2 | Synthetic-first, executed notebooks for *new* calibration algorithms (ground-truth asserts, in the pycalib style), added alongside — not replacing — the MkDocs recipes; CI executes the notebook set with a time budget | M |
| D3 | Keep the Makefile-style guard, adapted: CI check that every recipe's commands reference existing scripts/fixtures (cheap version of their ipynb↔test↔README triangle) | S |

## 7. Recommended sequence

1. **A2** (sparsity for joint plate bundle) — one-function change, measurable.
2. **A4** (YAML/BAL import doors) — small, completes the import story.
3. **D1 + D3** (conventions page + docs guard) — cheap clarity wins.
4. **B1 prototype** on the shared demo rig: ChArUco-detector → points → compare
   centres/RCM against the markerlist import on the same frame. Decide by numbers.
5. **A1/A3** when the next joint fit is written; **B2/B3** only with a named
   body-less rig or occlusion problem driving them.

## Decisions after review (2026-12-11)

The maintainer's decisions, in plain terms — **the current calibration does not
change**. Nothing below alters the camera model, the `.ori`/`.addpar` files, or
any existing calibration path's results:

- **Refraction / multi-media is preserved, unconditionally.** The glass/water
  ray model stays exactly as it is. pycalib has no refraction model and none
  will be borrowed.
- **No ChArUco board work.** We already have coded-plate, calblock, dumbbell
  and particle paths; a printed-board detector is not needed now (B1 dropped).
- **`jac_sparsity` adopted — this is only a speed hint to the solver.** Bundle
  adjustment tweaks camera/point parameters until projections match dots.
  Without the hint, the solver wastes time testing every parameter against
  every dot; with it, it only tests combinations that can interact (a dot
  depends on its own camera and its own point). Same equations, same optimum,
  less wasted work. Most of our joint fits already used it; the one that did
  not — `joint_plate_bundle_adjust` — now does (A2 implemented on this branch,
  existing joint-plate tests unchanged and passing).
- **User notebooks adopted.** `notebooks/calibration_explained.py` (marimo):
  synthetic camera → perfect dots → recover from a rough guess → distortion
  degeneracy (a no-distortion fit can show RMS 0.12 px while its `cc` is
  wrong) → refraction and checking explained in place. Linked from the
  calibration tutorial.
- **YAML import door implemented for pycalib; BAL explicitly skipped.** In
  plain words: a “door” is a file format we can read. The YAML/JSON door —
  pycalib's `save_calib` files (`K/d/R/t` in `.yaml`/`.json`) — is now built
  (`--source pycalib`, registry source `pycalib`, direct algebraic conversion
  plus resampling fallback for rational distortion), because a user may
  calibrate a system in pycalib and then bring it into OpenPTV2 for anchored
  self-calibration and tracking. The BAL door (standard benchmark problem
  files computer-vision researchers use to compare bundle-adjustment programs)
  is **skipped by decision**: it only serves solver benchmarking, not PTV
  users, and we are not there.
- **Avoid list confirmed:** no copying pycalib projector code (see the verified
  tangential bug), no rational-distortion `.addpar` model change, no C++/
  Ceres rewrite, no replacement of the physical `.ori` model.

Revised reading of §6: A2 done; A4 split — YAML/pycalib door done, BAL
skipped by decision; B1 dropped; B2/B3 only if a concrete body-less or
occlusion-heavy rig appears; D1/D2/D3 proceed via the new notebook and
tutorial link.

## References

- nbhr/pycalib @ `030eecd` (alexlib fork, tree-identical to upstream): `README.md`
  (philosophy + GoPro pipeline), `pycalib/ba.py`, `pycalib/calib.py`,
  `pycalib/bal.py`, `pycalib/robust.py`, `pycalib/util.py`, `ipynb/ncam_ba.ipynb`,
  `ipynb/cameramodel.ipynb`, `ipynb/calib2d3d.ipynb`, `tests/test_ba.py`,
  `tests/test_ba_mask.py`, `tests/test_distortion.py`, `tests/test_ipynb.py`, `Makefile`.
- openptv2 counterparts: `src/openptv2/autocalibration.py`
  (`joint_plate_bundle_adjust`, `tracer_self_calibrate`), `src/openptv2/selfcal.py`,
  `src/openptv2/plate_bundle.py`, `src/openptv2/pipeline/calibration.py` (dumbbell BA),
  `src/openptv2/calibration_import.py` (doors A/B/C),
  `docs/plans/2026-08-30-calibration-hub-multi-source.md` (Appendix B conventions),
  `docs/calibration_best_practices.md`, `docs/self-calibration-scale-bias.md`.
