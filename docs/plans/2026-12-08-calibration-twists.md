# Five calibration twists: plan and results (2026-12-08)

Goal (user): fewer ghosts; longer, better Lagrangian trajectories; more accurate 3D positions, velocities and
accelerations; an error budget for each. Starting point: the VSC branch `feat/volume-self-calibration` at
`10add007` (model choice, anchored correction, bootstrap trust, dumbbell, layout study).

Decisions already made (not revisited here): the fluid index `n3` is a measured input and is never fitted; the
calibration keeps its depth (block) points; the block anchor share is 20 % by default and user-adjustable; a
correction may change velocities by up to 1 %.

## Why a new twist, and where it should aim

The measured error budget (wp2, per point) says the calibration geometry is no longer the largest error:

| Source | Size today | What it hurts |
|---|---|---|
| Centroid noise (0.25 px independent + 0.25 px shared) | lateral 50-65 um, depth 130-160 um | position, velocity, acceleration |
| Calibration, statistical | 40-70 um, mostly depth | all, but small |
| Calibration, systematic (block lighting, plane depth, index, window) | ~100 um, ~0.5 % depth scale | scale, gradients |
| Ghosts at 1 px band | ~1 % with good cameras, ~10 % at 0.5 px error | tracks, accelerations |
| Real matches lost at a 1 px band | ~20 % of what a 2 px band finds | track length |

Depth is 2.5-3x worse than lateral everywhere (cameras on one side, small angles). The levers are how the noise
is handled and the recall-against-ghosts trade-off of the epipolar band.

Why proPTV may see fewer ghosts after VSC and we do not (hypothesis, not checked in their code): they start from
a Soloff polynomial that extrapolates poorly in depth, so VSC has more to give; and a better calibration removes
ghosts only if the band is narrowed with it (our band sweep: ghost share scales with band width).

## The five twists, each on its own branch and worktree

All branches start from `10add007`. Each is tested first on the truth benchmark (`vsc.benchmark`, moving
particles, where ghosts, positions, velocities and accelerations are known), then on real `wp2` where it makes
sense (track lengths, short-lived points, dumbbell where available). Commit locally per step; nothing is pushed.

| # | Branch | Idea | Truth metric |
|---|---|---|---|
| 1 | `vsc/twist1-track-matching` | Match 2D tracks, not single-frame blobs | ghost share and recall against band width, per frame vs over K frames |
| 2 | `vsc/twist2-ray-uncertainty` | Calibrate the error: a covariance per ray; statistical (Mahalanobis) matching test, weighted triangulation | ghost share at equal recall; position error |
| 3 | `vsc/twist3-trajectory-ba` | Fit each trajectory to the image centroids of all cameras (bundle adjustment of the track) | position, velocity, acceleration error |
| 4 | `vsc/twist4-ray-field` | A smooth correction of each pixel's ray (origin and direction) on top of the refractive model, gauge-fixed by the block | bowed-window and index-type cases: 3D error, dumbbell scale |
| 5 | `vsc/twist5-measured-band` | The matching band per camera from the measured consistency of the recording | ghost share after correction at equal recall |

### 1. Match tracks, not blobs

Each frame is matched on its own today, so a ghost has to pass the epipolar test once. A particle's blobs form a
2D track in each camera that needs no calibration. If a candidate is accepted only when the same combination of
2D tracks is a candidate in several frames (and its disparity stays the same along the track), a ghost has to
stay consistent K times. A ghost made of blobs of neighbouring particles drifts apart by about K x (velocity
gradient) x (spacing). This would let the band be wider (recall) without letting ghosts in.

The earlier attempt (`vsc.disparity.persistent`) failed for implementation reasons: one missed detection breaks a
2D track (with detection probability 0.88 per camera a four-camera track survives K frames with 0.6^K), and the
test asked only whether tracks met, not whether they stayed consistent.

Steps:
1. 2D tracks that survive missed detections (gap closing of one or two frames).
2. Candidates per frame within a wide band (`vsc.disparity.candidates`, every combination, not the greedy
   matcher); for each, the 2D tracks of its blobs; a track combination's support is the number of frames in
   which it is a candidate, and its disparity's spread over those frames.
3. Truth-scored: ghost share and recall for the per-frame test at bands 0.5-4 px, against the track test at the
   same bands, at K = 2..8.
4. If it works: compare with openptv2's own matching + 3D tracking (do the 3D tracker's links already remove
   these ghosts?), and on real wp2 the share of short-lived points.

### 2. Calibrate the error, not only the geometry

Calibration outputs camera parameters; everything after it assumes all rays are equal (constant band, unweighted
triangulation, isotropic track fit). With the per-blob centroid noise, the propagated calibration covariance
(`vsc.design`, `vsc.trust`) and the geometry of the rays, each candidate gets a covariance of its disparity.
Matching then accepts on a chi-square test instead of a fixed band, triangulation weights the cameras, and the
3D covariance (elongated in depth) goes with the point.

Steps: (1) per-ray disparity covariance from centroid noise + calibration covariance; (2) on the truth benchmark,
chi-square test against fixed band: ghost share at equal recall; (3) weighted triangulation: position error; (4)
real tracers: does the centroid noise depend on blob size and brightness (the cheap check that says whether
per-blob weights have anything to work with).

### 3. Fit trajectories to the image points

Fit a smooth curve in time (a low-order polynomial per window) directly to the blob centroids in all cameras.
Uses frames where only 2-3 cameras saw the particle, avoids per-frame triangulation noise, weights each
observation by its own uncertainty. Acceleration noise is set by position noise, so this is where it should gain.

Steps: (1) truth trajectories with known velocity and acceleration; (2) per-frame triangulation + polynomial fit
(today's way) against the image-space fit; (3) errors of position, velocity, acceleration, with and without missing
cameras.

### 4. A ray-space correction field, anchored by the block

Pixel-space corrections cannot represent depth-dependent errors (the bowed window stayed at 423 um while the
disparity fell to 0.03 px). A smooth correction to each pixel's ray, origin and direction, on top of the refractive
model is depth-aware. The block points fix its scale and frame; the dumbbell tests it.

Steps: (1) the ray model (low-order polynomial in pixel coordinates for the change of ray origin on the window
and the change of direction); (2) fit to tracer disparities + block anchors; (3) truth: bowed window, wedge, warp,
drift: 3D error and dumbbell scale against the best camera model of `vsc.select`.

### 5. A band set from the measured consistency

Set the matching band per camera (pair) from the residuals the recording actually has (a robust quantile of the
disparity of the clean four-camera matches), so a better calibration automatically narrows the band.

Steps: (1) band from disparity quantile; (2) truth: ghost share and recall with the band from the data against the
fixed 1 px band, before and after correction.

## Results

All five were run on 2026-12-08. Details are in `docs/plans/2026-12-08-twistN-results.md` on each branch.

| # | Verdict | Main number |
|---|---|---|
| 1 track matching | no gain on a calibrated rig | same recall: no fewer ghosts; helps only with ~1 px camera error |
| 2 ray uncertainty | no gain | real residual 0.16-0.22 px for all blob sizes; odd-camera test changes nothing |
| 3 trajectory fit | small gain, conditional | 5-20 % with missed detections, up to 40 % with many wrong blobs; about 2 % on wp2 |
| 4 ray field | not ready | helps for a curved window; on wp2 unverifiable without a measurement in the volume |
| 5 measured band | **works** | after correction: 98.5 % recall, 0.8 % ghosts, whatever the start (fixed 1 px, 0.5 px drift: 54 %, 7 %) |

Two findings that matter more than the twists:

1. **The current correction (`correct_with_fixed_points`, used by `vsc.run`) barely repairs the 3D error of a camera
   drift**: at 1 px drift 276 um becomes 249 um; a joint fit of the same parameters to the same data gives 43 um
   (twist 4 branch, `vsc.rayfield.joint_camera_fit`).
2. **Wrong matches are mostly not phantoms** on a calibrated rig at this density: 118 of 124 are a real particle with
   one wrong blob, 110 um from it instead of 57 um (twist 1).

Also: depth error is 5-6 times the lateral error in position, velocity and acceleration (twist 3), and a calibration
block inside the measurement volume would halve its systematic error (twist 4).

Proposed next: put the joint fit and the measured band into `vsc.run` (not done: it changes what the command
returns, and on wp2 the joint fit changes velocity gradients by 1.3 %, above the 1 % limit).

## Follow-up: joint fit and measured band in `vsc.run` (branch `vsc/run-joint-band`)

Done 2026-12-08, the 1 % velocity limit now a warning. How to use it and the wp2/wp1 numbers:
`docs/vsc-routine-use.md` on that branch. Simulation: a 1 px camera drift leaves 39 um (previous method: 249 um).
Real wp2/wp1: better held-out block error (268 against 304 um) but, at the default block share 0.2, fewer matches and
a wider band than the previous method; at share 0.05 as good or better on both. **Open: the default share.**
Twist 3 can be seen with `vsc.trajshow` (twist 3 branch).
