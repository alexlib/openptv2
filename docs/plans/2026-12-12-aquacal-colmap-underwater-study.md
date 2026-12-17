# Learning from AquaCal and COLMAP Underwater: refractive calibration concepts for OpenPTV2

> **Status 2026-12-17:** Study done; ray residuals built (#85). Open: shared-interface fit, depth-binned scale check, conditioning audit; see the [open-work plan](2026-12-17-open-work.md), section 3.

Status: **study, 2026-12-12. No code changed.** Branch `explore/aquacal-colmap-underwater`,
based on `origin/main` (`0414e35c`). Companion work on the VSC stack branch
(`feat/volume-self-calibration`, PR #80/#81) is referenced where it matters but is
*not* in this worktree's base — `main` has no `vsc/` package yet.

Study clones (shallow, siblings of the repos, not part of this tree):

- AquaCal @ `1ed0096` — `/Users/alex/Documents/Github/AquaCal-study` (McGrathLab/AquaCal, MIT)
- COLMAP Underwater @ `5b73ae1` — `/Users/alex/Documents/Github/colmap_underwater-study`
  (MDSKiel/colmap_underwater, mirror of the Kiel GitLab original; COLMAP BSD-3, She et al. IROS 2024)

Line references below are to those clones.

## TL;DR — what to adopt, ranked

1. **Shared-interface reparameterization** (AquaCal's central result): for cameras
   looking through one flat surface, optimise *one* plane coordinate instead of
   per-camera interface distances. Per-camera distances are degenerate with camera
   heights (`water_z − C_z` is all that enters), and the degeneracy is invisible in
   reprojection RMS while scattering recovered heights by mm–cm (AquaCal E7).
   OpenPTV2's multimedia self-calibration should offer the same structural fix.
2. **Exact Snell ray tracing as the physical backend, virtual cameras as the
   compute backend** (COLMAP-UW): back-projection by sequential vector Snell is
   exact and cheap; forward projection is an iterative inversion and must be kept
   out of optimisers. Per-observation *virtual pinhole cameras* derived from the
   refracted ray let all existing pinhole machinery (triangulation, PnP,
   relative pose, kernels) be reused unchanged. This is the principled version of
   OpenPTV2's MmLut surrogate idea.
3. **Freeze thickness/indices/radius; refine only normal + distance (or dome
   centre).** Both projects converge on this. OpenPTV2's selfcal already has the
   parameter-group machinery; it should adopt the same conservative subsets and
   sphere/tangent parameterisation for normals.
4. **Validation that can actually falsify a calibration**: whole-frame holdout,
   per-frame independent-pose scoring (not joint-fit residuals), depth-binned
   *signed* known-distance bias (RMS cannot see a wrong refractive index — E5),
   and a conditioning/correlation audit (interface-vs-height and focal-vs-standoff
   blocks). OpenPTV2 has pieces (LOCO consistency, RCM, held-out checks on the
   stack branch) but not the depth-binned scale check or conditioning audit.
5. **Initialization**: bipartite camera↔frame pose graph with best-first chaining
   and chordal averaging, plus refractive PnP (pinhole seed → apparent-depth
   scale → exact LM refine) — for rigs whose cameras barely overlap (PTV-relevant).
6. **Importers are cheap**: both projects' camera files can enter through the
   existing resampling door (`calibration_import.resample_foreign_model`), the
   same way pyOpenLPT/MyPTV/proPTV already do.

## Part I — AquaCal

AquaCal calibrates **cameras in air looking through one flat water surface**
(top-down arrays above a tank/river surface), not housings. Two media only:
`n_air = 1.0`, `n_water = 1.333`, both fixed forever. No glass, no thickness,
no tank walls.

### Camera/interface model

- Interface: horizontal plane `Z = water_z` in world coordinates (`src/aquacal/core/interface_model.py`,
  `docs/guide/refractive_geometry.md`). `water_z` is a *world coordinate*, not a
  camera-relative distance; camera *i*'s air gap is `h_c = water_z − C_z,i`.
- **One shared `water_z` for the whole rig** in production. Per-camera distances
  exist only as an ablation (`interface.shared_interface: false`), explicitly
  "not a recommended production setting".
- Optional tilt is 2 DOF (reference-camera Rodrigues `rx, ry` only, ±0.2 rad);
  the batch projector itself only supports a flat `[0,0,-1]` normal — tilt is
  represented by rotating the reference camera against a horizontal gauge plane.
- Camera: OpenCV pinhole + distortion (`[k1,k2,p1,p2,k3]`, rational 8-coeff, or
  fisheye equidistant, fisheye cameras must be *auxiliary* — see below).

**Forward projection** (`core/refractive_geometry.py`, scalar + batch twin):
1D Newton on the interface crossing radius $r_p$ solving
$n_{air} r_p/\sqrt{r_p^2+h_c^2} = n_{water} (r_q-r_p)/\sqrt{(r_q-r_p)^2+h_q^2}$,
seeded by the straight-line crossing, clamped to $[0, r_q]$, ≤10 iterations,
tol $10^{-9}$ m (measured: median 4, max 6 iterations, no non-convergence in a
105 600-point sweep to 57.5° incidence). Then the *interface point* (not the
object point) is projected through the ordinary pinhole model. A scalar Brent
path exists for arbitrary normals but is not the production path.

**Back-projection** is exact vector Snell: camera ray → intersect plane →
refract into water. Ray origin convention is *on the interface* — the same
convention OpenPTV2's `ray_tracing` and COLMAP-UW use.

### Pipeline

1. **Stage 1, in-air intrinsics** per camera (`cv2.calibrateCamera`, seeded with
   `K_guess` from image size — OpenCV's homography auto-init can land 2–3× off
   in focal length and poison everything downstream). View-diversity gate
   (p90 board tilt ≥ 15°, recommend ±30°), distortion auto-simplification ladder.
   Intrinsics are then **kept fixed** in the underwater BA by default.
2. **Stage 2, pose-graph extrinsic initialization**: bipartite graph
   (camera nodes ↔ frame nodes, edge = board seen). Best-first traversal
   (priority = corner count): popping a camera resolves all its frames via PnP
   and composes board-in-world; popping a frame resolves its cameras. One
   multi-frame averaging pass (chordal rotation mean + weighted translation).
   Refractive PnP variant: plain PnP seed → scale `tvec_z` by `n_water`
   (apparent depth) → LM refine on exact refractive residuals, with a
   self-projection guard (some degenerate `solvePnP` "successes" return
   ~10¹² m translations).
3. **Stage 3, joint BA**: parameters = [tilt?] + [extrinsics 6·(N−1)] +
   [**one shared** `water_z`] + [board poses 6·F] (+ intrinsics 4N in an
   optional second pass, default off). Distortion and indices never refined.
   Huber loss (f_scale 1 px), bounds only on `water_z` [0.01, 2] m, tilt and
   (second-pass) focal/principal point — no priors; fixing is structural.
4. **Automatic frame rejection**: frames scored by RMS against *independently
   refined per-frame poses* (cameras fixed), threshold
   `max(5 × median, 5 px)`, suppressed entirely if >25 % would be rejected
   (guardrail against rejecting good data en masse). Stage 3 then reruns.
5. **Auxiliary cameras**: fisheye/wide cameras are excluded from Stages 2–3 and
   registered afterwards against fixed board poses + shared `water_z`.
6. **Active re-calibration** (beta): refine extrinsics (+ shared `water_z`,
   optional intrinsics ±10 %) from fixed 3D point correspondences — the closest
   analogue to PTV trajectory self-calibration, but points are *not* optimised.

### Numerical/observability machinery (the transferable core)

- **Structural column grouping**: each residual touches ≤13 columns (camera 6 +
  shared `water_z` 1 + board 6; 17 with intrinsics). AquaCal builds *structural*
  groups attaining that bound (extrinsics share 6 slots across cameras, board
  poses share 6 across frames, …) instead of SciPy's greedy grouping, which
  degraded (20 vs 17 groups at 72 % visibility on a 12-camera rig). FD Jacobian
  cost becomes rig-size independent: 43–100× reduction measured.
- **Pinhole continuation for invalid points**: points above the interface are
  continued by plain pinhole projection (continuous extension, gradient intact
  for other parameters) rather than a flat 100 px penalty (zero Jacobian =
  absorbing null region). Only behind-camera points get the penalty.
- **Degeneracy taxonomy at the solution**: every unprojectable point is classified
  by *cause* (above interface / behind camera / interface below camera) × *fate*
  (extended / penalized), summed independently — diagnostics, with a synthetic-only
  gate `count > 0 → degenerate`. Production example: 198/73 975 = 0.27 % flagged.
- **Conditioning audit** (opt-in): blocked QR → SVD of R → condition number,
  numerical rank, and parameter correlations from the truncated inverse
  (e.g. `water_z` vs each camera `tvec_z`), plus **per-block optimality**
  decomposition (SciPy's scalar optimality mixes bound regimes and is not
  comparable across blocks; pinned-vs-travelled classification).

### Validation methodology

- **Whole-frame holdout** (20 %, seeded), never per-corner splits.
- Holdout board poses estimated *independently* per frame (cameras fixed), so a
  bad frame cannot hide by bending joint poses.
- **Depth-binned signed inter-corner distance error** against known square size:
  the scale-sensitive check RMS cannot provide. Real rig (12+1 cameras):
  holdout reprojection RMS 0.928 px, distance MAE 0.258 mm / RMSE 0.628 mm
  (frame-clustered bootstrap), shared `water_z` recovered to 0.42 mm mean abs.
- No hard accuracy gate in production; gates exist for frame rejection,
  degeneracy counts (synthetic), and point-refinement acceptance (holdout
  RMS ≤ 1 px **and** translation drift ≤ 50 mm **and** rotation drift ≤ 2°).

### Experiments E1–E7 (the evidence base)

- **E1** refractive vs naive pinhole on synthetic data: at 2.5 m test depth
  (beyond calibration depths) naive XY/Z RMSE explodes to 59/258 mm vs
  0.88/2.15 mm refractive — but both are only licensed for the tested geometry.
- **E5 index sensitivity**: ±0.01 index error changes reprojection RMS by
  ~0.002 px (invisible) while scale bias moves only ~±0.011 percentage points —
  *reprojection RMS cannot detect a wrong refractive index*; you need known
  lengths at multiple depths.
- **E7 shared-vs-per-camera ablation** (the headline result): with ground-truth
  intrinsics frozen, per-camera interfaces still scatter camera heights
  (mean drift 1.98 mm, max 5.36 mm; conditioning κ≈1216, corr(water_z, t_z)≈−0.8)
  while shared stays at 0.76 mm (κ≈735, corr≈−0.1…−0.4) — at *identical* RMS
  (0.500 px both). Unlocking intrinsics adds a focal↔standoff coupling
  (r≈0.92) and worsens both arms ~7 mm. RMS is a control, not evidence.
- **E4 scaling**: 16 cams × 200 frames peaks ~12 GB / 204M Jacobian elements —
  dense Jacobian memory, not residual evaluation, is the scaling wall.

Stated limitations: single flat interface only (no glass/thickness/walls/dome),
batch projector assumes horizontal plane, `water_z` bounds hard-coded
[0.01, 2] m, distortion never refined underwater, fisheye auxiliary-only,
active recalibration beta, OpenCV-version sensitivity of published numbers.

## Part II — COLMAP Underwater (Refractive COLMAP, She et al. IROS 2024)

A COLMAP fork adding **housing** refraction (flat port and dome port) to SfM.
No axial camera model — domes are handled by the explicit spherical-interface
model. The in-air camera (any of COLMAP's 12 models) and the housing are
*factorised*: `refrac_model_id` + `refrac_params` stored independently of the
in-air model (database schema extended; files incompatible with stock COLMAP).

### Models (exact sequential Snell back-projection)

- **Flat port** (8 params): unit normal, centre→inner-plane distance `int_dist`,
  thickness, indices (fixed). Back-projection: ray from centre → intersect
  plane → Snell (vector form) → advance thickness to second parallel plane →
  Snell into water. Ray origin returned on the *outer* surface.
- **Dome port** (8 params): sphere centre in camera frame, inner radius,
  thickness (concentric shell), indices. Same pattern with
  ray–sphere intersections; normals from sphere geometry. Perfectly centred
  dome ⇒ no bending, reduces to in-air camera.
- **Forward projection is iterative inversion** in both cases: seed with the
  in-air projection, fix $d=\|X\|$, Newton/Gauss–GN ≤100 iterations on
  $(x,y)$ minimising $\|\text{backproject}(x,y,d)-X\|$ with central-difference
  Jacobian (5 back-projections per iteration). Exact (round-trip tests to
  1e-6) but far too expensive inside an optimiser — hence:

### Virtual cameras (the central idea)

Per observation, COLMAP-UW builds a **virtual SimplePinhole camera** from the
refracted ray:

- virtual centre = intersection of the refraction axis (interface normal, or
  dome-centre direction) with the backward extension of the water ray
  (exact for planar/spherical symmetry);
- virtual principal point chosen so pinhole projection along the ray lands
  exactly on the observed pixel; focal = mean focal length.

Uses, in increasing subtlety:

1. **Triangulation / PnP / relative pose**: precompute one virtual camera per
   observation → a generalised-camera rig → *all* standard pinhole solvers
   (DLT triangulation, GP3P, GR6P) reused unchanged.
2. **Bundle adjustment**: virtual camera rebuilt *per iteration from the
   observed ray* (depends on current in-air + housing params); residual =
   virtual-pinhole projection of the point − observed pixel. Zero iff the point
   lies on the refracted ray — geometrically exact, but no nested Newton
   inversion, and AutoDiff-friendly through the Snell code. (Caveat in their
   code: uses `camera_params[0]` as a single focal for both axes.)
3. **Exact reprojection** (iterative forward) only for non-optimising checks:
   track merge/complete/filter decisions.

### Pose estimation

- **Relative pose**: production path is *best-fit bootstrapping* — fit an
  ordinary in-air OpenCV camera to 1000 sample pixels back-projected
  refractively at an assumed fixed depth (**5 m hard-coded**), run standard
  essential-matrix RANSAC on the best-fit cameras, optionally refine with exact
  per-match Sampson error. Alternatives implemented for evaluation: GR6P
  generalised minimal solver (per-match virtual cameras as a rig) and Hu et
  al.'s refractive essential matrix (linear elimination + SVD, 17-point).
- **Absolute pose**: generalised PnP (GP3P RANSAC + Ceres refine) over
  per-observation virtual cameras; intrinsics/refraction frozen during
  registration.

### SfM integration & parameter strategy

- Refraction behind independent toggles (matcher / mapper / BA), default off;
  rig BA is *not* refractive-aware (known gap).
- **Scale is physical**: with `int_dist` in metres, reconstruction normalisation
  is disabled (scale = 1) and no camera translation component is fixed for gauge.
- Optimisable housing subset only: flat = normal (on a sphere manifold) +
  distance; dome = centre. Thickness, radius, indices **never** refined.
  In-air groups have independent toggles (focal on, principal point off by
  default, extra/distortion on); refractive refinement can be frozen until
  enough images are registered (`ba_fix_refrac_params_until_num_images`).
- Recommended protocol: calibrate intrinsics **in air** first, then housing
  parameters **underwater** against a target, joint-refine last; if no
  calibration, iterate the whole reconstruction feeding back parameters.
- BA: Ceres AutoDiff everywhere (Snell code templated on scalar type), losses
  Trivial/SoftL1/Cauchy, Schur solvers by problem size, pose priors as extra
  residuals (navigation data — the fork's second feature).

Known rough edges: total internal reflection unhandled (NaNs), centred-dome
axis degeneracy in virtual-centre computation, BA residual focal-length
shortcut, no timing/RMS numbers in-repo (only 1e-6 round-trip tests).

## Part III — OpenPTV2 calibration today (on `main`)

Inventory (this worktree's base; the VSC stack in PR #80 adds `vsc/` on top):

- **Models**: one `Calibration` (Exterior/Interior/Glass/AddedPar Brown-affin)
  + global `MmNp` multimedia (parallel layers, radial-shift formulation,
  MmLut-accelerated forward projection, exact iterative fallback) in
  `algorithms/calibration.py`, `multimed.py`, `imgcoord.py`. No dome, no
  non-parallel interfaces, no exact vector-Snell runtime model — the *generator*
  (`synthetic_rig.TruthRig.air_direction`) is more exact (vector Snell through
  two possibly non-parallel planes, Gauss–Newton inversion) than the
  calibration model can represent. That mismatch is quantifiable today and
  currently unquantified.
- **Calibration sources** (`calibration_registry.py`): calblock (surveyed 3D
  body + sortgrid), OpenCV/COLMAP/Metashape pinhole import, universal points
  files, rig look-at seed — all funnel into `CalibrationPointSet` →
  `autocalibration._refine_and_select` (progressive distortion flag-sets,
  lowest RMS wins). Plate free-pose (`plate_bundle.bundle_plate_poses`,
  CV-style multi-view), known-translation multiplane (`plate_multiplane`),
  wand/dumbbell (`pipeline/calibration.calib_dumbbell`, `selfcal.Dumbbell`).
- **Importers** (`calibration_import.py`, #75/#76): OpenCV, proPTV Soloff
  (polynomial), MyPTV Tsai + extended Zolof (polynomial), pyOpenLPT
  (PINHOLE/POLYNOMIAL/PINPLATE incl. a ported 1-D Snell forward solver),
  pycalib — with algebraic doors where conventions match and a **resampling
  door** (`resample_foreign_model`: sample a volume grid through the foreign
  projector → DLT seed → bundle fit) where they don't.
- **Bundle core** (`bundle.py`, #77): one sparse-Jacobian + `least_squares`
  wrapper shared by five drivers (joint plate, free-pose plate, tracer
  selfcal, camera selfcal, dumbbell), numeric Jacobian with sparsity colouring.
- **Self-calibration on `main`**: `selfcal.joint_self_calibrate` (cameras +
  points, priors per parameter group, Huber annealing, sparse Jacobian via
  `bundle.py`), `calibration_consistency.self_calibrate_from_store`
  (odd/even frame split, improvement + matching-yield gates), tracer
  self-calibration in `autocalibration.py`. (The stack branch adds the full
  `vsc/` model-selection/anchoring machinery on top of this.)
- **Diagnostics**: per-camera reprojection RMS + residual fields
  (`calibration_diagnostics`), cross-camera RCM, LOCO leave-one-camera-out
  jump analysis with verdicts (`calibration_consistency`), sortgrid radius
  check. No whole-frame holdout discipline, no depth-binned signed-distance
  scale check, no Jacobian conditioning/correlation audit.
- **MmLut**: fixed 2 mm grid on `main` (the adaptive-spacing/validation work
  is in PR #79, merged to the stack branch, not yet on `main`).

## Part IV — Gap mapping

| Concept | AquaCal | COLMAP-UW | OpenPTV2 today |
|---|---|---|---|
| Interface parameterisation | **shared plane coordinate** (+2 tilt DOF), per-camera = ablation | per-camera normal+distance, thickness/index fixed | per-camera glass vector + global MmNp indices/thickness; interface *position* implicit per camera — the degenerate parameterisation AquaCal E7 warns against |
| Forward projection | 1-D Newton on crossing radius (flat, horizontal only in batch) | Newton inversion of back-projection (≤100 iter, FD Jacobian) | radial-shift iteration (40 iter, tol 1e-3 mm) or MmLut bilinear |
| Back-projection | exact vector Snell | exact sequential vector Snell (flat stack / spherical shell) | sequential Snell in `ray_tracing` (parallel layers) |
| Optimiser residuals | refractive reprojection | **virtual-camera reprojection** (exact, no nested inversion) | reprojection via radial model; ray-mismatch in VSC (stack) |
| Triangulation/PnP engine | point-to-ray LSQ on water rays | per-observation virtual pinholes → standard solvers | LSQ on rays (orientation), GP3P-style PnP absent (plate pose via pinhole PnP in `plate_multiplane`) |
| Bootstrap | **pose graph** best-first + chordal averaging; refractive PnP | best-fit-at-5 m in-air camera + standard RANSAC; optional exact refine | manual 4-point click / existing .ori seed; DLT seeds in plate drivers |
| Dome / non-parallel interfaces | ✗ | ✓ spherical shell, exact | ✗ (parallel layers only) |
| Parameter freezing | distortion+indices always; intrinsics default frozen underwater | thickness/radius/indices always; normal/distance or centre only; staged unfreezing | group priors exist; multimedia groups optional in selfcal; no staged freeze-by-default policy |
| Validation | whole-frame holdout; independent-pose frame scoring; depth-binned signed distances; conditioning audit | round-trip tests 1e-6; eval harnesses (results not in repo) | LOCO jumps, RCM, per-camera RMS/residual fields; no depth-binned scale check, no conditioning audit, no per-frame independent scoring |
| Scale/gauge | shared `water_z` structural; known square size checks | **metric `int_dist` anchors scale** (no normalisation, no gauge fix) | anchors = plate/dumbbell in VSC (stack); on `main`, selfcal priors + held camera |

## Part V — Recommendations (prioritised, PTV-shaped)

### P0 — cheap, high value, do first

1. **Shared-interface option in multimedia self-calibration.** Add a
   parameterisation where tank-wall/water-surface geometry is *shared* across
   cameras (one plane + optional tilt) instead of per-camera glass distances,
   in `selfcal.joint_self_calibrate` (and the stack's VSC when it lands).
   AquaCal E7 is the evidence: same RMS, mm-level height scatter removed.
   Validate on `synthetic_rig` truth rigs with tilted planes (generator already
   supports non-parallel front/back normals the model cannot represent — first
   quantify that mismatch, then fit).
2. **Depth-binned signed-distance diagnostic.** Extend
   `calibration_consistency`/`calibration_diagnostics`: for wand/dumbbell or
   known-length track segments, signed length error binned by depth (and XY),
   reported per camera set. This is the only check that sees a wrong refractive
   index or a soft height mode (AquaCal E5/E7). Cheap: reuses existing
   track/point plumbing.
3. **Conditioning audit as a diagnostic, not a gate.** Blocked-QR/SVD of the
   final Jacobian at the solution (we already build sparsity in `bundle.py`),
   reporting condition number, numerical rank, and the specific correlations
   interface↔height and focal↔standoff. Opt-in, memory-capped, like AquaCal's.
   Reading rule to copy: quote optimality to one significant figure.
4. **Whole-frame holdout + independent-pose frame scoring** in plate/wand
   calibration entry points (`autocalibration.calibrate_dataset`,
   `plate_bundle`): score frames against per-frame independent fits, reject
   leverage frames with a fraction guardrail (AquaCal defaults: `k=5`,
   floor 5 px, suppress if >25 % flagged).

### P1 — model/engine upgrades

5. **Exact Snell backend behind the existing interfaces.** Sequential vector
   Snell through an arbitrary parallel plane stack (and optionally one
   spherical shell for dome ports), used by `ray_tracing` (already sequential)
   and by forward projection via the 1-D Snell-length bisection already ported
   in `calibration_import._pyopenlpt_refracted_exit_points` — promote that
   solver from importer to runtime model, with the radial MmLut kept as the
   *surrogate* for kernels (validated adaptive grid, stack branch PR #79).
   Success metric: on `synthetic_rig` tilted-plane truth, reprojection error
   of the calibrated model vs truth generator → ~0 by construction.
6. **Virtual-camera residuals in `bundle.py` drivers.** Add a ray-based
   residual type (point-to-ray distance, or COLMAP-UW's per-observation virtual
   pinhole) so refractive fits avoid nested forward-projection inversion.
   This also unlocks refractive PnP (5) and triangulation reuse.
7. **Best-fit virtual pinhole bootstrapping, volume-aware.** Replace any
   fixed-depth assumption with a fit over the actual measurement volume
   (we have `resample_foreign_model` + `volume_grid` for exactly this):
   bake a fast equivalent pinhole (+ distortion) per camera for epipolar
   search/tracking kernels, exact model for final triangulation/refinement,
   deviation validated over the volume (budget ≪ epipolar band). This is the
   "compile exact model to fast surrogate" pattern from the MmLut discussion,
   generalised beyond radial symmetry.
8. **Importers**: AquaCal (`calibration.json` + config YAML) and COLMAP-UW
   (`cameras.txt` FLATPORT/DOMEPORT params) via the resampling door; algebraic
   door for COLMAP-UW flat/dome where conventions allow. Registry entries in
   `calibration_registry.py` following the existing seven-source pattern.

### P2 — initialization & workflow

9. **Pose-graph initialization** for plate/wand calibration when cameras share
   few simultaneous views: bipartite camera↔frame graph, best-edge-first
   chaining, chordal multi-frame averaging (AquaCal Stage 2, minus refraction
   PnP initially). Maps onto `plate_bundle`/`plate_multiplane` seeding.
10. **Refractive PnP** (pinhole seed → apparent-depth scale → exact LM refine,
    with self-projection guard) for plate-pose estimation through windows.
11. **Staged parameter policy** in self-calibration: freeze indices/thickness
    always; freeze intrinsics until geometry converges, then optionally unlock
    `fx, fy, cx, cy` only (AquaCal second pass) — with the E7 warning attached
    (unlocked intrinsics measurably worsen height recovery; default off).
    Normal parameterised in a local tangent 2-DOF form (no manifold support in
    SciPy least_squares; AquaCal's rx/ry trick), never as a free 3-vector.
12. **Auxiliary camera registration**: wide/fisheye/overview cameras registered
    post-hoc against fixed structure instead of joining joint BA
    (AquaCal pattern; PTV rigs with a context camera are the use case).

### P3 — methodology/assets

13. **Synthetic benchmark harness à la AquaCal E1–E7**: seed sweeps on
    `synthetic_rig` truth (including tilted/non-parallel planes and a dome
    variant once the model exists), with expectations gates (degenerate-count
    == 0 on synthetic), conditioning reports, and a calibration record JSON
    (versions, git SHA, solver config, problem shape, diagnostics) — we have
    most plumbing (`benchmarking.py`, `calibration_registry` metadata).
14. **Index-sensitivity reporting**: every refractive calibration report states
    scale bias per ±0.01 index error at the rig's depths (E5 formula
    Δdepth/depth ≈ Δn/n as the analytic shortcut, verified by the harness).

Explicitly **not** recommended: Hu et al. refractive essential matrix (evaluation-only
in COLMAP-UW, 17-point minimal solver — PTV has ≥3 calibrated views, no need);
COLMAP-UW's hard-coded 5 m best-fit depth (volume-aware replacement in 7);
AquaCal's horizontal-plane-only batch projector (tilt via reference rotation is
a gauge trick that conflicts with OpenPTV2's world-frame conventions);
per-camera interface distances as a production mode (ablation only, per E7).

## Open questions for the user

1. Which physical setups matter most: cameras behind flat tank walls (shared
   interfaces — AquaCal/shared-plane case), camera housings with flat/dome
   ports (COLMAP-UW case), or open water surface viewed from above (AquaCal's
   exact case)? This decides whether P1's dome work is needed at all.
2. Is there a real rig with fisheye/wide auxiliary cameras today (item 12)?
3. Should the shared-interface parameterisation (item 1) become the default for
   multimedia self-calibration, or an opt-in mode for tank rigs?

## References

- AquaCal repo (clone @ `1ed0096`): `docs/guide/refractive_geometry.md`,
  `docs/guide/optimizer.md`, `docs/guide/coordinates.md`,
  `experiments/e7_interface_ablation.py`, `experiments/e5_index_sensitivity.py`,
  `experiments/e1_refractive_comparison.py`, `experiments/results/*`.
- COLMAP Underwater @ `5b73ae1`: `src/colmap/sensor/models_refrac.{h,cc}`,
  `src/colmap/sensor/ray3d.h`, `src/colmap/scene/camera.{h,cc}`,
  `src/colmap/estimators/{cost_functions.h,bundle_adjustment.cc,two_view_geometry.cc,refrac_relative_pose.cc}`,
  `src/colmap/sfm/incremental_{mapper,triangulator}.cc`,
  `src/colmap/tools/eval_refrac_{abs,rel}_pose.cc`. Paper: She et al.,
  *Refractive COLMAP*, IROS 2024.
- OpenPTV2 (this worktree @ `0414e35c`): `src/openptv2/bundle.py`,
  `selfcal.py`, `autocalibration.py`, `calibration_import.py`,
  `calibration_registry.py`, `plate_bundle.py`, `plate_multiplane.py`,
  `calibration_consistency.py`, `calibration_diagnostics.py`,
  `synthetic_rig.py`, `algorithms/{calibration,multimed,imgcoord,ray_tracing}.py`.
- Key papers named in the study repos: Jordt & Köser (virtual camera / refractive
  geometry), Agrawal et al. (flat-port exact models), Hu et al. IJCV 2023
  (refractive essential matrix), Maas/Kotowski (multimedia photogrammetry),
  Wieneke (MyPTV multimedia calibration).
