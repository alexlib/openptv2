# Ray residuals in calibration fits, and ray-based plate pose seeds

Status: **implemented 2026-12-12, opt-in (defaults unchanged).** Branch
`explore/aquacal-colmap-underwater` (worktree based on `origin/main` `0414e35c`).
Companion study: `2026-12-12-aquacal-colmap-underwater-study.md` (same folder).
Implementation status and measured numbers: see "Implementation status" below.
Promotion of either mode to default is deliberately left to a follow-up
benchmark on real rigs (plan §1c).

## In simple words (what changes, and what does not)

Think of a calibration fit as a workshop adjustment job. We have screws
(camera positions, angles, lens settings, window position) and we turn them
until all measurements agree. The only question is: **how do we score the
agreement on each measurement?**

**Today (reprojection error — the "forward" score).** For a known 3D point,
the software calculates where it *should* appear in the photo, by tracing
light from the point, through the water and glass, into the camera. Then it
compares that predicted photo position with the actual dot in the photo.
Difference = error. This is correct, but the calculation is expensive:
tracing the bent path needs an iterative solve (try a crossing point, check
Snell's law, adjust, repeat ~40 times), and during a fit the parameters move
on every step, so any precomputed shortcut table quietly goes stale.

**Step 1 (ray error — the "backward" score).** Start from the photo instead.
Take the actual dot, trace its light *backwards* through the glass into the
water — this direction is a direct calculation, no iteration, always exact
for the settings currently being tested. You now have a straight line in the
water. The error is simply: **how far does the 3D point sit from that line?**
Zero distance ⟺ the point projects exactly onto the dot — the same condition
as before, measured from the other end. Same answer, cheaper arithmetic, and
no stale tables: the line is rebuilt from the current settings every time.

**Step 2 (finding the plate's position — seed pose).** Before the fit starts,
the software needs a first guess of where the calibration plate was in each
photo. Today it guesses with a straight-line (pinhole) model — as if there
were no glass. Through real glass that guess is systematically off, and the
quality gate that separates "good photo" from "mislabelled photo" fires on
model error instead of labelling error. The replacement: triangulate the
plate's dots using the exact bent rays from two or more cameras, then fit the
known rigid plate shape onto those points (like laying the plate's template
over the measured dots). The guess is then consistent with the real optics
from the start.

**What does not change:** camera models, the MmLut (it stays where it is
best — millions of forward projections inside tracking/matching), the bundle
adjustment machinery and its sparsity patterns, calibration files, and every
default behaviour. Both steps start as opt-in alternatives and are only
promoted if measurements show they are at least as accurate and genuinely
faster or more robust.

This plan covers two steps only — the two ideas from AquaCal / COLMAP Underwater
that survive contact with how OpenPTV2 is actually used:

- **Step 1 — ray-distance residuals** in the bundle-adjustment drivers, as an
  alternative to reprojection residuals.
- **Step 2 — ray-based plate pose seeds and gates** in `plate_multiplane`,
  replacing pinhole PnP where the plate is viewed through glass/water.

Everything else from the study (shared-interface reparameterisation, dome-port
model, importers, conditioning audit, pose graph) is explicitly out of scope here.

## Implementation status (2026-12-12)

**Step 1 — done, opt-in.** `loco.observation_rays` (batch-undistorted exact
rays) and `loco.ray_residuals` (point-to-ray distance in px, basis axis fixed
per camera so components stay continuous during a fit — a per-ray axis flips
components on the image diagonal, now covered by a continuity test).
`selfcal.joint_self_calibrate(residual_mode="ray")` uses them; the default
stays `"reprojection"`. The stale-MmLut drop from §1b is applied in **both**
modes (the fit changes the parameters a table was baked for).
Measured on the cavity rig: `observation_rays` ≈163 ns/pt vs ≈197 ns/pt for
iterative forward projection (20k points, after avoiding the per-point Python
undistort loop via `correct_brown_affine_batch`); both residual modes recover
the same optimum (camera centres agree to 0.02 mm, RMS < 0.05 px).
Tests: `tests/unit/test_ray_residuals.py` (9 tests).

**Hybrid (added after review):** `residual_mode="ray_then_reprojection"` runs
the two scorings in sequence — ray anneal, then a reprojection polish capped
at 10 evaluations — never simultaneous residuals (those would double-count
each dot against the priors/anchors). Priors stay anchored at the original
start; `rms_before/after_px` are image-space.
`scripts/selfcal_real.py --residual-mode` exposes it, and
`self_calibrate_from_store` passes it through `selfcal_kwargs`. Honest cost:
on a small synthetic fit the hybrid took 0.34 s / 45 evaluations vs 0.23 s /
35 for pure reprojection — the gain is exactness without a stale table plus a
final pixel-space judgement, not raw speed on tiny problems. The wrapper
default was tried as hybrid and reverted: on the camera-set-changes recipe
the held-out jump improved marginally (0.09 vs 0.11 px) but the fit RMS
worsened (0.77 vs 0.73 px), so promotion waits for stronger evidence.

**Step 2 — done, opt-in.** `plate_multiplane.prepare_bundle(...,
seed_cals=..., cpar=...)`: per frame, the plate pose is rigid-fitted from
exact-ray triangulated dots (with iterative trimming, so two swapped labels
in one camera cannot tilt the frame pose and falsely reject good views —
measured: plain Kabsch biased the pose 1.09° and rejected a good camera at
1.30 px; trimmed keeps all good views and rejects only the bad one).
Views are scored by exact reprojection through the seed calibrations;
views without a multi-camera triangulation are PnP-seeded, converted into
the seed world and refitted on Step-1 ray residuals. Gates 2-3, the bundle
seeds' convention, and the no-seed / all-air behaviour are unchanged.
Measured on synthetic cavity plate views: pinhole gate 1 rejects a correctly
labelled view at 1.10 px and seeds plate poses 0.56-1.90° / 0.86-2.61 mm off;
the ray path keeps 16/16 views and seeds to <0.01° / <0.01 mm.
Tests: `tests/unit/test_ray_plate_seeds.py` (6 tests), including the
all-air fallback identity and the swapped-label rejection.
No in-tree caller passes seed calibrations yet (the plate-rig script is the
cold-start in-air workflow); recalibration workflows opt in via the new
keyword arguments.

**Caveat (measured, not assumed):** with an extreme wedge truth (12 mm glass,
0.02 rad surface tilts) the parallel-layer seed model itself mismatches the
generated pixels by 3-6 px — no scoring method can fix a seed model that does
not represent the rig. The ray path assumes the seed calibrations describe
the rig to well under the gate, which is the normal recalibration situation.

**Regression:** full unit suite green (2614 passed, 95 skipped); ruff and
mypy clean on all touched files.

## Ground rules (how OpenPTV2 calibration actually works)

These constraints shape both steps; a plan that ignores them would be wrong:

1. **The rig is assembled first, then calibrated in place.** Focus and camera
   angles are set on images of the real in-water object, so there is no
   "calibrate intrinsics in air, freeze them" stage (AquaCal/COLMAP-UW both
   assume one). Intrinsics therefore stay adjustable in our fits — but the
   *staged* discipline still applies inside a fit: thickness/indices frozen,
   focal unlocked last if at all.
2. **Scale is anchored by artefacts we own**: the calibration plate's known
   geometry and the dumbbell/wand known length (already residual terms in
   `selfcal.joint_self_calibrate`), not by interface distances.
3. **The MmLut stays.** It is the right tool for the millions of forward
   projections inside matching/tracking kernels. Nothing in this plan replaces
   it there; we only stop relying on it (or on the iterative forward solve)
   *inside calibration fits*, where parameters move every evaluation.

## Step 1 — Ray-distance residuals in bundle adjustment

### Why

Every OpenPTV2 bundle driver currently forms residuals by **forward-projecting**
points into pixels (`loco.project_pixels` → `img_coord_batch`, or
`image_coordinates` in `autocalibration`). With refraction that means, per
point per camera per evaluation, either:

- the iterative radial Snell solve (40 iterations of trigonometric functions), or
- an MmLut lookup — but the table was baked for the *starting* parameters.
  As the fit moves extrinsics/glass/multimedia parameters, a retained table is
  silently stale (wrong residual and wrong Jacobian); dropping it (the fix on
  the stack branch, PR #79) brings back the full iterative cost.

Back-projection has neither problem: tracing a pixel's ray through the layers
to the object medium is a *direct sequential* Snell calculation (a few
trigonometric operations per interface, no iteration), and it is exact for the
parameters currently being tested.

So for fitting, measure the error in the only form that is cheap in both
directions: **how far is the 3D point from the observed ray?** (perpendicular
distance, converted to pixels). Zero distance ⟺ the point projects exactly
onto the observed pixel, for any camera model that produces rays.

### Source and reference solutions

- **AquaCal** (`src/aquacal/triangulation/triangulate.py`): triangulation as
  linear least squares on point-to-ray distances, $\sum (I-dd^\top)$ normal
  equations over refracted rays. Same residual, used there for triangulation
  and consistency checks, not inside their BA.
- **COLMAP Underwater** (`src/colmap/estimators/cost_functions.h`):
  `ReprojErrorRefracCostFunction` builds a per-observation *virtual pinhole
  camera* from the back-projected ray on every residual evaluation and
  projects with plain pinhole algebra — explicitly to avoid the nested Newton
  inversion that exact forward projection needs. Geometrically equivalent to
  a point-to-ray distance; we implement the distance form directly because
  OpenPTV2's rays already exist (`ray_tracing_batch`) and a basis choice is
  simpler than COLMAP's virtual-centre/principal-point construction.
- **OpenPTV2's own precedent**: `loco.loco_residuals` already validates points
  by re-triangulating without one camera and measuring the miss in that
  camera; the stack branch's VSC (`vsc/correct.py`, not on `main`) fits cameras
  by ray mismatch. Step 1 generalises that residual into the drivers.

### Implementation in OpenPTV2

**1a. `loco.py`: ray residuals next to `project_pixels`.**

```python
def observation_rays(obs_px, cal, cpar) -> (origins, dirs)
    # pixels -> flat metric (existing pixels_to_flat)
    # -> ray_tracing_batch (existing, exact sequential Snell)
    # returns (N,3) origins on the glass/water side, (N,3) unit dirs

def ray_residuals(pts, obs_px, cals, cpar, valid) -> (N, C, 2) px-equivalent
    # per observation: r = P - O; depth = d·r (clamp > eps);
    # e1,e2 = orthonormal basis perpendicular to d (deterministic choice:
    # least-aligned world axis, fixed per call);
    # residual_mm = [e1·r, e2·r];  px = residual_mm * (cc_mm/pix_x) / depth
    # NaN where unused (callers already mask by `valid`)
```

Notes/correctness details:

- Basis choice must be stable under the tiny parameter steps of finite-difference
  Jacobians: pick the reference axis from the ray direction *at residual-build
  time* per evaluation (flips only if a ray crosses the 45° boundary between
  evaluations — measure in tests with a dense synthetic sweep; if flips appear,
  fix the basis from the initial rays for the whole fit, since the basis is
  arbitrary anyway).
- Pixel scaling uses each camera's own `int_par.cc / cpar.pix_x`; with
  `pix_y` for the second component if they differ. This makes ray residuals
  drop-in comparable to the existing pixel residuals (same Huber scales,
  same priors, same `obs_px` inputs).
- Sparsity is **unchanged**: a ray residual row depends on exactly the same
  camera parameters (through the ray) and point parameters as a reprojection
  row, so `bundle.observation_sparsity` patterns in `selfcal.py`,
  `autocalibration.py`, `plate_bundle.py` are reused verbatim. This is a
  major reason to prefer this over a virtual-camera residual, whose rows
  technically depend on the same set but through a more convoluted path.

**1b. `selfcal.joint_self_calibrate`: `residual_mode="reprojection" | "ray"`**
(default `"reprojection"` — bit-identical legacy behaviour).

- In `resid()`, when mode is `"ray"`, replace the per-camera
  `project_pixels(...)` block with `ray_residuals(...)` rows (same row order,
  same `rows_of` masking, same prior/anchor/length rows appended after).
- Regardless of mode, **drop the MmLut on the deep-copied cameras** at fit
  start (port of stack PR #79's fix): in reprojection mode the fit then uses
  the exact iterative solve instead of a stale table; in ray mode the table
  is unused. One-line change + comment, plus its regression test.
- No other driver changes needed for the first implementation; `autocalibration`
  plate/tracer fits can adopt the mode later behind the same flag once
  measured (their residuals go through `image_coordinates`, a separate path).

**1c. Benchmark before deciding the default.** The claim to test is narrow:
ray residuals cost about the same per evaluation as an MmLut lookup, are exact
for current parameters, and therefore let fits run *without* a table at
lookup-level cost. Measure, on `test_cavity` and a synthetic rig (below):
residual-evaluation time (ray vs iterative vs LUT), total fit time and
evaluations to convergence, and fitted-parameter agreement between modes.
Default stays `"reprojection"` unless ray mode is both faster and equal-or-
better in recovered-parameter error; the flag stays either way.

### Testing Step 1

- **Unit (new `tests/unit/test_ray_residuals.py`):**
  - Point exactly on its ray → residual ≈ 0 (≤1e-9 px) for random cameras/points
    generated via `ray_tracing_batch` + travel along the ray.
  - Small perpendicular displacement of a point → ray residual (px) matches
    reprojection error (px) to first order (assert agreement within a few % for
    displacements ≤ 0.1 px-equivalent, computed against `project_pixels`
    with no LUT).
  - Basis stability: sweep ray directions across the axis-choice boundary;
    residual *magnitude* is continuous (components may rotate, norm must not jump).
  - `observation_rays` round-trip: projecting a point on the ray returns the
    original pixel (existing `ray_tracing` behaviour, pinned as a regression).
- **Driver regression:** `joint_self_calibrate` in ray mode on synthetic
  observations recovers perturbed parameters (extrinsics, `cc`, glass
  distance) to the same tolerances as reprojection mode; reprojection mode
  bit-identical to today (existing `test_selfcal.py` must pass unchanged).
  Include the LUT-drop regression: initialise an MmLut, run the fit, assert
  returned cameras carry no table (port of the stack-branch test).
- **Synthetic truth experiment** (script under `bench/`, following
  `synthetic_rig`): tilted-plane truth rig (front/back normals differ — the
  generator's exact vector Snell vs the calibration radial model), thick glass,
  wide angles. Report per mode: parameter recovery error vs truth, fit time,
  evaluations. This is also the first quantification of radial-model-vs-truth
  mismatch; if it is ≪ centroid noise on realistic rigs, Step 1's value is
  speed/robustness only — say so in the report rather than overselling.

## Step 2 — Ray-based plate pose seeds and gates

### Why

`plate_multiplane.prepare_bundle` gates and seeds every view with pinhole PnP
(`pnp_pose`: `cv2.solvePnP` + LM refine, zero distortion, residual < 1 px
gate). That is correct for in-air plate photography. But OpenPTV2 rigs are
assembled first and calibrated *in place* — plate views through the tank
wall/glass/water are the norm, not the exception. Through refraction:

- the pinhole PnP residual for a *correctly labelled* view is systematically
  large (model error, not labelling error), so gate 1 falsely rejects good
  views — or, with a loosened gate, admits mislabelled ones;
- the seeded camera/plate poses fed to `bundle_plate_poses` are biased, and
  the bundle must climb out of a systematically wrong start.

The plate's own geometry gives us a better seed for free: dots seen by ≥2
cameras can be *triangulated from exact rays* (`triangulate_plate` +
`multi_cam_point_positions` already do this), and a rigid fit (Kabsch,
existing `rigid_fit`) of those points onto the known plate coordinates gives
the plate pose in world coordinates — no pinhole assumption anywhere.

### Source and reference solutions

- **COLMAP Underwater** (`estimators/generalized_pose.cc`,
  `sfm/incremental_mapper.cc`): absolute pose from refracted rays by building
  per-observation virtual pinhole cameras and running generalised PnP (GP3P)
  — consistent seeds under refraction, intrinsics frozen during registration.
  We do **not** implement GP3P; for a rigid plate with labelled dots,
  triangulation + Kabsch achieves the same seed quality with code that
  already exists in `plate_multiplane`.
- **AquaCal** (`calibration/extrinsics.py`): refractive PnP (pinhole seed →
  apparent-depth scale → exact LM refine) plus a self-projection guard. Our
  equivalent guard is gate-by-exact-model residual (below), and our seed
  producer is triangulation rather than PnP-with-refinement — chosen because
  multi-camera plate views are the normal case here, and single-camera views
  keep the existing PnP path scored by the exact model.

### Implementation in OpenPTV2

Scope strictly: **only where seed calibrations already exist** (the normal
in-situ recalibration workflow). Cold-start in-air plate calibration keeps the
current pinhole path byte-for-byte.

**2a. `plate_multiplane.py`: ray-based per-frame seed + gate.**

New function (next to `triangulate_plate`/`rigid_fit`):

```python
def ray_plate_pose(object_pts, triangulated_pts) -> (R, t, rms_mm)
    # Kabsch via existing rigid_fit on centred sets; rms of fit residuals
```

In `prepare_bundle`, add optional keyword args `seed_cals=None, cpar=None`:

- **Gate 1′ (when seed cals + refraction are present):** per frame, triangulate
  labelled dots seen by ≥2 cameras with `triangulate_plate`; rigid-fit plate
  pose; score the view by *exact-model reprojection RMS*: project object
  points (posed by the rigid fit, refined per frame by 6-DOF LM on ray
  residuals from Step 1 if wanted — start without refinement) through
  `img_coord_batch` with the seed calibrations, RMS vs observed pixels.
  Keep the same `view_gate_px=1.0` default — now model-consistent, so the
  gate again tests labelling, not modelling error.
- **Single-camera views** (frame seen by one camera only): keep `pnp_pose`
  for the seed pose, but score it with the same exact-model reprojection RMS
  instead of the pinhole residual. Tilt gate (gate 2) and cross-camera
  agreement gate (gate 3) are unchanged — they operate on poses/agreement,
  not on the camera model.
- **Seeds:** camera poses for the reference frame and plate poses for free
  frames come from PnP as today when no seed cals are given. With seed cals,
  camera seeds come from the seed calibrations converted to
  `plate_bundle`'s rvec/tvec convention (`calibration_from_intrinsics` already
  does the inverse mapping), and plate seeds from the rigid fits — both
  consistent with the refractive model the bundle will refine.
- When `seed_cals is None` or multimedia is all-ones, behaviour is exactly
  today's (existing tests pin this).

**2b. Callers.** `prepare_bundle` callers (GUI calibration flow +
`fit_shared_cc` seeding at `plate_multiplane.py:502,514`): pass the current
calibration as `seed_cals` when the workflow has one (recalibration after rig
adjustment — the common case given ground rule 1). `fit_shared_cc`'s own
per-view PnP seeds stay pinhole (it estimates the shared focal length from
in-air-style views; leave untouched in this step).

### Testing Step 2

- **Synthetic tilted-glass experiment** (`synthetic_rig.TruthRig` with tilted
  front/back normals + thick glass): generate labelled plate views through
  the glass stack. Demonstrate both failure modes of the status quo —
  (a) pinhole gate-1 rejects correctly labelled views at thick/tilted glass,
  (b) PnP seeds are biased by a measurable rotation/translation offset —
  then assert the ray-based gate keeps the views and seeds land within
  tolerance of truth (rotation < 0.1°, translation < 1 mm, exact numbers from
  the experiment, recorded in the test).
- **Regression:** existing `test_plate_multiplane.py` passes unchanged
  (in-air path untouched when `seed_cals=None`); add a case with seed cals
  supplied on an in-air synthetic (all-ones multimedia) asserting identical
  `BundleSetup` gates/seeds as the pinhole path.
- **Real rig smoke:** `test_cavity` plate views through its glass/water
  setup — `prepare_bundle` with seed cals keeps ≥ as many views as the
  pinhole path at the same 1 px gate, and downstream
  `bundle_plate_poses` converges in fewer iterations (report both numbers).

## Sequencing, risks, acceptance

Order: **Step 1 first** (self-contained, measurable in an afternoon:
`loco` helpers → `selfcal` flag → synthetic benchmark), then Step 2 (depends
on Step 1 only for the optional per-frame LM refine; the triangulation+Kabsch
seed works without it).

Risks / watch-points:

- Ray-residual basis flips (Step 1) — mitigated by the continuity test and,
  if needed, freezing the basis from initial rays for the whole fit.
- Finite-difference Jacobians through `ray_tracing_batch`: the kernel has
  clamp branches (Snell argument clamping, TIR NaNs) that are non-smooth at
  grazing incidence. Mitigation: residuals return a large finite value
  (not NaN) for unrefractable observations, mirroring AquaCal's penalty
  handling; test with grazing synthetic rays.
- Step 2's seed cals must themselves be refractive-capable (glass vector +
  multimedia set) — if a rig's seed calibration is pinhole-only, the ray path
  silently degenerates to straight rays; gate the branch on
  `cpar.mm` being non-trivial and document it.
- Behaviour change discipline: both steps are opt-in at first
  (`residual_mode`, `seed_cals=None` defaults = today's behaviour). Promotion
  to default happens only on the benchmark evidence, in a follow-up change.

Acceptance criteria:

- Step 1: ray mode recovers synthetic truth parameters at least as accurately
  as reprojection mode on cavity + tilted-glass rigs; fit wall-time ≤
  reprojection mode **without** an MmLut present; default path bit-identical
  (existing tests green).
- Step 2: tilted-glass synthetic plate views pass gate 1 under ray scoring
  at the default 1 px where pinhole scoring rejects them; seeds within the
  recorded tolerances; in-air regression unchanged.

## References

- AquaCal (`1ed0096`): `core/refractive_geometry.py` (Newton forward, vector
  Snell back-projection), `core/interface_model.py`,
  `calibration/extrinsics.py` (pose graph, refractive PnP),
  `calibration/frame_rejection.py`, `calibration/_observability.py`,
  `triangulation/triangulate.py`, `docs/guide/refractive_geometry.md`,
  `experiments/e7_interface_ablation.py`, `experiments/e5_index_sensitivity.py`.
- COLMAP Underwater (`5b73ae1`): `sensor/models_refrac.{h,cc}`,
  `sensor/ray3d.h`, `estimators/cost_functions.h` (virtual-camera BA residual),
  `estimators/generalized_pose.cc`, `sfm/incremental_mapper.cc`,
  `tools/eval_refrac_{abs,rel}_pose.cc`. She et al., IROS 2024.
- OpenPTV2 (`0414e35c`): `src/openptv2/loco.py`, `selfcal.py`, `bundle.py`,
  `plate_multiplane.py`, `plate_bundle.py`, `autocalibration.py`,
  `algorithms/ray_tracing.py`, `algorithms/imgcoord.py`,
  `algorithms/multimed.py`, `synthetic_rig.py`.
- Stack-branch precedent (not on `main`): PR #79 (MmLut validity/stale-table
  handling, `selfcal` LUT drop) — Step 1's prerequisite fix is ported from there.
