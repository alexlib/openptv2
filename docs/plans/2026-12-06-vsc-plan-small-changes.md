# Plan: detect and correct small camera and window motion from the tracers

> **Status 2026-12-17:** Steps 1, 4, 5 done (#80). Open: steps 2, 3, 6, 7; see the [open-work plan](2026-12-17-open-work.md), section 3.

Status: steps 1, 4 and 5 (fixed points, held-out, model choice) done 2026-12-06 (results below), branch `feat/volume-self-calibration`. Follows the research note
[2026-12-06-vsc-research-direction.md](archive/2026-12-06-vsc-research-direction.md) (goal, assumptions,
what we learned). Each step is a commit; each is judged by tracking quality and the 3D change, never
by disparity alone.

Assumed: a good manual 3D calibration with known points (finite, not covering the whole view); after
it, small and possibly time-dependent changes: camera jitter or vibration, motion of the
air/glass/water path.

## Step 1. Measure the motion (diagnosis only)

`openptv2.vsc.motion`. For every camera and frame of a finished run, from the points seen by all
cameras: the residual of each blob against the position triangulated **without** that camera
(leave-one-camera-out, so a camera does not pull the point towards itself), reduced per frame to a
2D image shift, rotation and scale (robust fit). Then per camera:

- the static part (mean over time): an error of the calibration;
- the time-varying part: its RMS, its spectrum (vibration shows as a peak, drift as low frequencies),
  and whether it is above the noise of a frame's mean (from the points' scatter);
- the spatial residual map after removing the per-frame motion: where the target did not reach.

Only relative motion is visible: a motion common to all cameras (the whole rig, or a window in front
of all of them moving the same way) cannot be seen from the tracers (docs/vsc-disparity-and-3d.md).

Run on wp2, wp1 (1072 frames each) and lv_multi, read-only. **Passes when** it reports, per camera, the
static error and the time-varying motion with their uncertainty, and the result is reproducible on two
halves of the frames.

### Step 1 results (2026-12-06)

Tool: `uv run python -m openptv2.vsc.motion <parameters.yaml>`; it reports the leave-one-camera-out
motion per camera and frame, and an attribution that tries "only camera k moved" for each camera and
names a camera only if its per-frame shift varies beyond the noise.

**Sensitivity (benchmark, wp2 geometry, 1200 particles):** a camera vibrating with 0.02 px amplitude
is seen (correlation 0.83 with the imposed motion), 0.05 px clearly (0.94-0.96), 0.2 px exactly
(0.99-1.00), and the right camera is named. Without motion no camera is named. The leave-one-camera-out
table alone leaks a moving camera's motion into the others (their points are triangulated with it),
which is why the attribution is needed. Test: `test_the_vibrating_camera_is_found_from_the_tracers`.

**Real recordings (read only):** wp2, wp1 (1072 frames, about 700 four-camera points per frame) and
lv_multi wp5 (lv_multi wp4's store has no targets and was skipped).

| | wp2 | wp1 | lv_multi wp5 |
|---|---|---|---|
| frame-to-frame motion of any camera | none: 1.3-1.6 × noise (the no-motion benchmark gives 1.3-1.5) | none: 1.4-1.6 × | none: 1.1-1.3 × |
| noise of one frame's shift | 0.011-0.013 px | 0.011-0.013 px | 0.013-0.015 px |
| slow drift, 200-frame means, static field removed | 0.002-0.006 px (2-6 × noise) | 0.002-0.009 px (2-9 ×) | too few frames |
| static mean shift per camera | 0.03-0.11 px | 0.03-0.06 px | 0.06-0.22 px |
| **static smooth field per camera** (3rd-order fit) | **0.18-0.26 px RMS** | **0.19-0.26 px RMS** | not yet measured |

What it says:

- **No camera vibrates measurably** in these recordings: any frame-to-frame motion is below about
  0.02 px. A slow relative drift of a few thousandths of a pixel over hundreds of frames may be real,
  but it is far too small to matter for tracking.
- **The inconsistency is static and spatial**: each camera's residual against the other three follows
  a smooth field over the image of about 0.2 px RMS, the same in wp1 and wp2 (same calibration).
  Leave-one-camera-out residuals are larger than the usual all-camera residuals, so the field in
  ordinary disparity is smaller, but it is ten times the motion.
- So, for these recordings, step 3 (per-frame correction) has nothing to correct. The work moves to the
  static field: where it is (inside or outside the region the target covered), whether the camera
  model can represent it (step 5) or a correction field is needed, and how much narrower the band can
  then be (step 4).

Revised order: map the static field against the target coverage, then step 5 with the target
anchored, then step 4. Step 3 waits for a recording that shows motion (step 1 is the check to run on any
new recording).

### Step 1b. The other datasets in test_data (2026-12-06)

Same tool on every dataset that has, or can be given, detections of four cameras. Datasets with
no run store were detected and matched in scratch copies (the synthetic sets ship legacy
`*_targets` text files, imported into a store by a throwaway script); `test_data` itself was not
changed. Residual = one camera's blob against the point triangulated from the other three,
robust (median, 90th percentile), in px.

| dataset | frames | 4-camera points | median residual | 90th pct | after constant shift | after smooth field (deg 3) |
|---|---|---|---|---|---|---|
| wp2 (real) | 1072 | 748 109 | 0.34 | 0.68 | 0.33 | 0.25 |
| lv_multi wp5 (real) | 20 | 12 850 | 0.40 | 0.77 | 0.37 | 0.28 |
| test_cavity (real) | 2 | 759 | 1.15 | 2.96 | 1.14 | 1.03 |
| test_splitter (real) | 5 | 6 185 | 1.50 | 2.73 | 1.49 | 1.46 |
| synthetic_turbulent_1k, media order fixed | 20 | 19 001 | 0.33 | 0.36 | **0.02** | 0.005 |
| synthetic_turbulent_1k, as shipped | 20 | 7 282 | 4.66 | 8.92 | 4.65 | 4.64 |

No dataset shows a camera moving beyond the noise (the synthetic ones have none by construction,
and the tool reports 0.0005 px of frame-to-frame scatter on them; the real sets with only 2-5
frames cannot say much about time). What they do show:

1. **Real rigs differ a lot in how consistent their cameras are.** wp1, wp2 and lv_multi agree to
   0.3-0.4 px (median) and a smooth field explains about a quarter of it. test_cavity and
   test_splitter are at 1.1-1.5 px and a smooth field explains almost none of it: the cause there is
   not a static smooth error that a field correction would take away (few frames, so noise and wrong
   matches cannot be separated yet).
2. **The synthetic turbulent sets (the cross-tracker benchmark data) are consistent to a constant
   shift per camera, not to a motion or a field**: with the media order fixed, one image shift per
   camera (0.15 to 0.43 px, the same in all three variants, as they share a calibration) removes 93 %
   of the residual, which then drops to 0.02 px. So the generator and the loader differ by a
   constant image offset per camera; not yet traced to its cause.
3. **The synthetic sets ship with glass and water refraction indices in the wrong order for the
   loader.** `benchmarking/experiment.py` writes `mmp_n2: 1.33` (water) and `mmp_n3: 1.46` (glass),
   the loader (and every real fixture: test_cavity 1.46/1.33, test_rembg 1.49/1.33,
   tracking_synthetic 1.46/1.33) reads `mmp_n2` as the window and `mmp_n3` as the medium. Effect,
   measured with the true particle identities (5 frames, 4 832 particles):

   | | reprojection | 3D error vs truth | scale |
   |---|---|---|---|
   | as shipped | 17.6 px | 2.59 mm (after shift+rotation 1.25 mm) | -1.4 % |
   | media order swapped | 0.21 px | 0.029 mm | 0.0 % |

   Matching is hit too: four-camera points per frame in synthetic_turbulent_1k 364 as shipped, 950
   with the order fixed (fine: 170 vs 589; the 220-particle synthetic_turbulent: 8 vs 184). It is
   the same effect as in the study (docs/vsc-disparity-and-3d.md), reached by a wrong model instead
   of a drift: the kept matches agree to 0.3 px while the true particles disagree by 17 px, so
   **the residual tool sees only what the matching lets through**, and a mismatch beyond the band
   shows up as lost matches, not as a large residual. Affected: `synthetic`, `synthetic_turbulent`,
   `_1k`, `_fine` (all written by that generator). Not changed here (tests and benchmark baselines
   may depend on it); decision with the user.
4. `pyptv_track` (1 target per camera, two cameras) and `test_rembg_small` (1-4 four-camera points
   per frame) are too sparse to say anything; `burgers`, `track`, `tracking_synthetic*`,
   `complex_dense_turbulent`, `test_rembg` and `single_cam` were not measured (single camera, 12
   particles, or only a generator).
5. The `openptv2-convert-legacy` entry point in `pyproject.toml` names a module
   (`openptv2.storage.legacy`) that does not exist, so the legacy text files cannot be converted with
   the shipped command.

Consequence for the plan: the check "does a camera move" is cheap and done; the useful next
measurement on real data is the **fraction of true particles that are lost** to the inconsistency
(matched yield against band width), because that is what hurts tracking and it is not visible in the
residuals of the kept matches. That is step 4 (band sweep), which should go first.

### Step 4 results: the band against ghosts (2026-12-06)

Tool: `uv run python -m openptv2.vsc.bandsweep --experiment <parameters.yaml> --box ...`. wp2
geometry, 1500 particles, 3 frames, 0.15 px detection noise, band `eps0` given in pixels. Right
matches, as a share of the particles seen by all cameras (recall), and the share of four-camera
matches that are wrong (ghosts):

| calibration error | band 0.5 px | band 1 px | band 2 px | band 4 px |
|---|---|---|---|---|
| exact | 89 % / 0.5 % | 99.5 % / 0.9 % | 99.5 % / 2.4 % | 99.5 % / 7.0 % |
| camera drift 0.1 px | 78 % / 0.6 % | 99.2 % / 1.1 % | 99.2 % / 2.5 % | 99.2 % / 7.3 % |
| camera drift 0.25 px | 29 % / 2.2 % | 97 % / 2.0 % | 98 % / 3.9 % | 98 % / 8.5 % |
| camera drift 0.5 px | 0 % | 53 % / 7.3 % | 91 % / 9.5 % | 91 % / 14.8 % |
| camera drift 1.0 px | 0 % | 0 % | 63 % / 23.6 % | 63 % / 37.7 % |
| smooth distortion 0.25 px | 31 % / 1.8 % | 93 % / 2.2 % | 97 % / 4.3 % | 97 % / 9.1 % |
| smooth distortion 0.5 px | 2 % | 39 % / 8.2 % | 91 % / 8.2 % | 92 % / 14.0 % |

(cells are recall / ghost share). With detection noise of 0.15 px a perfect calibration already
needs a band of about 1 px; each 0.25 px of calibration error costs about a factor 2 in ghosts at
the band that recovers the particles, and an error of 0.5 px or more cannot be repaired by a wider
band (recall stops at 91 %, ghosts reach 10-15 %). **A calibration that agrees to 0.1 px lets the
band stay at 1 px with about 1 % ghosts; at 0.5 px the same particles cost 10 %.**

Real wp2 (6 frames, no truth): the YAML's own band is 1 px (694 four-camera matches per frame);
2 px adds 22 % more (846) with 0.5 % suspicious (reprojection RMS > 1 px), 4 px adds 37 % with 10 %
suspicious. So a part of the real particles is lost at the default band, as in the benchmark.

### Step 5 results: correction with fixed points, on frames it was not fitted on (2026-12-06)

Tool: `uv run python -m openptv2.vsc.heldout <parameters.yaml> --train 40 --test 6 --track 500:60`.
Cameras are fitted to the points of 40 frames spread over the recording (fixed points, robust loss, no
calibration target available here), then other frames are matched again and the tracker is run on a
stretch of frames not used for the fit. 3D positions move by tens of micrometres; shift, rotation
and scale of the volume do not change measurably.

| | as calibrated | exterior only | + principal point | + interior and lens |
|---|---|---|---|---|
| wp2, 4-camera matches/frame at band 0.5 px | 314 | 348 | 402 | **490** |
| wp2, at 1 px (the YAML's band) | 687 | 700 | 728 | **764** |
| wp2, at 2 px | 844 | 848 | 853 | 852 |
| wp2, median leave-one-camera-out px (1 px band) | 0.343 | 0.318 | 0.296 | **0.263** |
| wp2, 3D change of the same blobs, total um | | 41 | 37 | 71 |
| wp1, matches at 0.5 px / 1 px | 331 / 719 | 360 / 723 | 414 / 747 | 499 / 781 |
| lv_multi wp5 (only 12 training frames), at 1 px | 624 | 644 | **666** | 580 |
| lv_multi wp5, at 2 px | 892 | 901 | 902 | **767** |

Tracking on 60 frames of wp2 never used for fitting (band 1 px, two_phase, YAML tracking settings):

| | as calibrated | exterior only | + principal point | + interior and lens |
|---|---|---|---|---|
| points per frame | 1114 | 1117 | 1130 | **1161** |
| long tracks (>= 20 frames) | 1068 | 1056 | 1112 | **1140** |
| mean length of tracks >= 5 frames | 23.1 | 23.5 | 24.2 | **25.1** |
| share of points in tracks >= 10 frames | 77.8 % | 78.1 % | 79.2 % | **80.0 %** |
| points in tracks of 1-2 frames, per frame | 137 | 138 | 135 | 136 |

(wp1 with a different split, 40 frames tracked: long tracks 782, 790, 810, **867**; the tracks are cut
by the window, so lengths are lower bounds.) What this says:

1. **The correction helps real data on frames it never saw**: +56 % four-camera matches at a half
   band, +11 % at the YAML's band, +7-11 % long tracks, and the short-lived (ghost-prone) points do
   not grow. wp1 and wp2, which share a calibration, agree closely.
2. **It leaves the volume where the calibration put it**: the 3D points move by 40-70 um (about
   1/1000 of the volume); shift, rotation and scale of the whole set are below 10 um and 3e-4. Whether
   the volume was right to begin with is not tested here: that needs an independent length (step 7).
3. **Which camera model is best depends on the recording, not on the number of frames.** (This
   corrects an earlier reading, "more parameters need more data": wp2 with only 4 training frames, 2 800
   points, still prefers the lens terms, see the model choice below.) lv_multi loses matches with the
   lens terms; its points cover a narrower part of the images (camera 1: x 91-367 of 512, against
   80-476 in wp2; 37-47 % of its points in the outer ring of cells, against 52-62 %).
4. The correction removes about a third of the leave-one-camera-out residual (0.34 to 0.26 px). The
   rest is detection noise plus whatever a smooth camera model cannot represent.

Not yet done: a correction that uses the calibration target points in the same fit (so regions the
target covered stay tied to it), the 3D check against an independent length, and the choice of the
model from the data.

### Automatic choice of the camera model (2026-12-06)

Tool: `uv run python -m openptv2.vsc.select <parameters.yaml> --frames 40` (`vsc.select.choose_model`).
Cross-validation over blocks of frames: the cameras are fitted to the points of all but one block
(fixed points), the held-out block's frames are matched again from their detections at bands 0.5, 1
and 2 px, and the score is the log ratio of *consistent* four-camera matches (all blobs within 1 px of
the match's reprojection) against the starting cameras. The simplest model within one standard error
of the best is chosen, "as calibrated" unless the best gains 2 %.

The first version scored the leave-one-camera-out residual of the held-out points instead. It chose
the lens terms for lv_multi, where they lose 7-12 % of the matches at wider bands: the residual only
covers points the starting calibration already matched, so it cannot see what a model loses elsewhere.
The residual is still printed.

| recording | frames | chosen | consistent matches vs as calibrated (0.5 / 1 / 2 px) |
|---|---|---|---|
| wp2 | 40 | exterior + interior + lens (by matches alone; since 2026-12-07 refused by the velocity criterion below, principal point chosen) | +59 % / +11 % / +1 % |
| wp2 | 4, 8, 16 | exterior + interior + lens | +58-60 % / +9-11 % / +1-2 % |
| wp1 | 40 | exterior + interior + lens | (same as wp2) |
| lv_multi wp5 | 20 | **exterior + principal point** | +55 % / +7 % / +2 % (lens terms: +54 % / -7 % / -12 %) |
| wp2, training points restricted to x in 25-70 % of each image | 40 | exterior + principal point | lens terms: +9 % / -30 % / -36 % |

The last row is a control: restricting where the training points lie makes the lens terms lose a
third of the matches at wide bands, and flips the choice, while their held-out residual still looks
best (0.305 px against 0.323 px). On the truth benchmark (wp2 rig) the choice is no correction for
an exact calibration, exterior for camera drifts (0.25 and 0.5 px: the three models tie), and the
lens terms for a smooth distortion (+22 / +27 / +30 % and +77 / +100 / +116 % for the three models).

Tracking check for lv_multi (fitted on 8 frames, tracked frames 13-20 which the fit never saw; only 8
frames, so tracks are short): points per frame 1301 as calibrated, 1314 exterior, **1324 with the
principal point**, 1240 with the lens terms (-5 %); points in tracks of 1-2 frames 482, 482, 471, 465.
The model `vsc.select` chose (principal point) is the one that gains on tracks, and the lens terms it
rejected lose points, as it predicted.

**Second criterion: the velocity change a correction induces (2026-12-07).** The velocity study showed
the match score alone can take the lens terms for a smooth distortion although they raise the strain
error. `vsc.select.velocity_effect` measures, from the held-out blobs triangulated with the old and the
new cameras (no truth, noise cancels), the gradient of the displacement the correction gives the points:
a velocity `v` becomes `(I + grad D) v`, so this gradient *is* the change every velocity undergoes.
It is reported as a uniform scale, an anisotropic part (stretch, shear, rotation) and the spread of the
local gradient about its mean (what differs from place to place and so moves strain and vorticity).
A model whose largest part exceeds `max_velocity_change` (default 0.5 %; `--max-velocity-change`,
negative or `None` switches it off) is refused.

On the truth benchmark (wp2 rig, 15 cases) the induced change of 0.5 % or more went with a *worse* true
velocity error in 3 of 4 cases (lens terms on a 0.3 and a 0.5 px smooth distortion: 0.54 and 0.81 %,
strain error 1.6 to 2.3 % and 2.7 to 3.6 %; the exterior model on the 0.3 px one: 0.75 %), one flagged
case was not worse (0.53 %), and one worse case was missed (the exterior model on a 0.5 px cylinder,
0.38 %); below 0.1 % (camera drift, wedged window) a correction never did harm.

| recording | exterior | + principal point | + interior and lens |
|---|---|---|---|
| wp2 (scale / rest / varying, %) | +0.07 / 0.26 / 0.03 | +0.01 / 0.22 / 0.22 | +0.02 / 0.19 / **0.69** (refused) |
| lv_multi wp5 | -0.14 / 0.43 / 0.06 | +0.09 / 0.39 / 0.36 | +0.05 / 0.15 / **0.57** (refused) |

The spatially varying part separates the models: about 0.05 %, 0.2-0.35 % and 0.6-0.7 %. **This
changes the choice for wp2**: the lens terms (+59 % matches at a 0.5 px band, +11 % at 1 px) are refused
and the principal-point model is chosen (+30 % / +5 %); lv_multi keeps the principal point (its lens
terms were refused on matches already). Whoever prefers matches to the velocity guarantee raises the
tolerance (`--max-velocity-change 0.01` takes the lens terms back). The criterion is a policy, not a
proof: it cannot tell a change towards the truth from one away from it, only that a change that large
is not safe to make without an independent length to say so (the target points, step 7).

What is still open: the choice trusts consistent matches at three bands as the criterion; whether the
model that wins this criterion also wins on tracking was checked for wp2 (lens terms) but not for
lv_multi (too few frames to track); the target points are not used in the fit.

## Next: what the 3D error does to the velocity (kept for future development, 2026-12-06)

The user's goal is fluid mechanics, so the 3D error that matters is the part that reaches the
velocity. Idea from Ling et al. 2026 (error split into bias and random part, normalised by the
largest velocity: RMS^2 = bias^2 + sigma^2 per component). Expectation to test:

| part of the 3D error (`vsc.frame.frame_error`) | effect on velocity |
|---|---|
| shift of the volume | none |
| rotation | rotates the velocity vectors by the same small angle |
| scale | all velocities scaled by the same fraction (a scale of -1.4 % gives velocities 1.4 % low) |
| linear deformation (stretch, shear) | bias of each component by the deformation, same everywhere |
| non-linear deformation | bias that varies with position: error in gradients, strain, vorticity |
| random position noise | random velocity error that grows with 1/dt; larger still in accelerations |

How: the truth benchmark has moving particles with a known smooth flow (`Setup.step_mm`,
`benchmark.flow`). Track them (or just difference the true links) with the true cameras and with
each wrong-camera case (drift, wedge, warp) before and after correction, and report per velocity
component bias and random error against the flow, normalised by its maximum, next to the
shift / rotation / scale / linear / non-linear split of the 3D error. Also gradient quantities
(strain rate, vorticity), where a smooth deformation matters most. Result to aim for: a rule of
which parts of "small disparity, large 3D error" must be controlled for fluid mechanics (scale and
non-linear deformation) and which may be ignored (shift).

### Results: what the 3D error does to the velocity (2026-12-06)

Tool: `uv run python -m openptv2.vsc.velocity --experiment <parameters.yaml> --box ...` (wp2 rig,
1500 particles moving through a known smooth flow, RMS step 0.5 mm per frame, true particle identities
so no tracking error is mixed in). The systematic velocity error is the linear map `v_meas = a + G v_true`,
as a mean flow of zero makes a mean "bias" meaningless (a scale error cancels in the mean): an offset,
the isotropic gain, the rest of the gain (stretch, shear, rotation) and a residual no linear map
explains; strain rate, vorticity and divergence are local (24 neighbours). All in % of the largest
true velocity (strain and vorticity: relative error of the local quantity).

**Pure changes of the 3D positions (no noise), as predicted:**

| change | offset | gain, isotropic | gain, rest | residual | strain | vorticity |
|---|---|---|---|---|---|---|
| shift 1 mm | 0 | 0 | 0 | 0 | 0 | 0 |
| rotation 0.5 degree | 0 | 0 | 1.23 % (= sqrt 2 times the angle) | 0 | 1.0 % | 0.8 % |
| scale +1 % | 0 | **+1.00 %** | 0 | 0 | **0** | 0 |
| stretch x +1 % | 0 | +0.33 % | 0.82 % | 0 | 0.7 % | 0.7 % |
| shear xy 1 % | 0 | 0 | 1.00 % | 0 | 0.7 % | 0.7 % |
| non-linear, 0.3 mm over one box | 0.05 % | +0.38 % | **4.6 %** | 0.85 % | **4.5 %** | **3.0 %** |

A shift of the volume never reaches the velocity. A scale error scales every velocity by the same
fraction but leaves strain and vorticity untouched (positions and velocities scale together).
Everything that deforms the volume reaches the velocity and its gradients, and a non-linear
deformation of 0.3 mm (300 um over one wave across the box) already gives 4.5 % strain error.

**Wrong cameras (velocity measured without noise):**

| error | 3D error um (non-linear part) | disparity | gain iso / rest | strain | vorticity |
|---|---|---|---|---|---|
| camera drift 0.5 px | 134 (4) | 0.5 px | +0.03 / 0.04 % | 0.1 % | 0.0 % |
| camera drift 1 px | 269 (9) | 1 px | +0.06 / 0.08 % | 0.1 % | 0.1 % |
| wedged window 0.5 px | 175 (53) | 0.5 px | +0.18 / 0.40 % | 0.5 % | 0.4 % |
| smooth distortion 0.3 px | 206 (132) | 0.3 px | -0.03 / 0.60 % | 1.6 % | 0.8 % |
| smooth distortion 0.5 px | 343 (219) | 0.5 px | -0.05 / 1.00 % | 2.7 % | 1.3 % |

1. **The size of the 3D error is not what matters; its non-linear part is.** A camera drift of 1 px
   moves the volume by 270 um, almost all of it a shift, and changes velocities by 0.1 %. A smooth
   distortion of 0.3 px moves it by 206 um, 132 of them non-linear, and gives 1.6 % strain error.
   So "small disparity, large 3D error" is harmless for velocity when the error is a shift, and
   harmful when it is a deformation.
2. **The free joint fit (today's selfcal) is the harmful one**: for the smooth distortion it ends with
   a 10 mm 3D error and a 1.4 % scale error, so every velocity is 1.9 % low (isotropic gain -1.94 %,
   rest 2.1 %, strain 2.7 %); for a wedged window the gain goes from 0.4 % to 0.9 %.
3. **Fixed points keeps the scale** (gain isotropic -0.13 %) **but does not help the gradients**, and
   for a smooth distortion makes them worse: with the lens terms the disparity falls from 0.30 to
   0.14 px and the non-linear part of the 3D error rises from 132 to 173 um, strain 1.6 to 2.3 %
   (0.5 px: 2.7 to 3.6 %). With the exterior parameters only, or with the principal point, the
   disparity falls less (0.21, 0.18 px) and the strain error stays at 1.7 % and 1.6 %. For a wedge or a
   camera drift the lens terms do no harm (strain 0.4-0.5 % and 0.1 %).
4. **Noise sets the scale of all of this**: the position noise of the true cameras (48 um per axis, 0.15
   px) gives a random velocity error of 7.8 % of the largest velocity at 0.5 mm per frame, and 16 % on
   the local strain. The systematic effects above (0.1 to 4.5 %) are an order smaller for the velocity,
   and comparable only for gradients averaged over many particles. At a larger step the noise falls
   in proportion (1/step) and the systematic part does not.

What it means for the plan: (a) the frame (shift, rotation) does not need an independent check for the
velocity, the scale and the non-linear part do; (b) a correction must be reported with the change of
the non-linear part of the 3D points, not only the disparity and the matches: for the real
recordings the lens terms move the points by 41-74 um, almost all non-linear; by the line above this is
about 1 % strain error for a wave across the box, below the noise, but not negligible for gradient
statistics; (c) `vsc.select` chooses by matches only and would take the lens terms for a smooth
distortion even though the exterior parameters give the better gradients: a second criterion is
needed (see below).

### Correction anchored to the calibration target, and an independent 3D check (wp2, 2026-12-06)

The wp2 folder holds its calibration block (`cal/atrium_calblock_new.txt`, 135 points, 80 x 70 x 60 mm,
z -70 to -10) and its calibration images. The block's dots were detected in the images and paired with
their known points by the sortgrid association (radius 10 px, the current `.ori`): 46-64 pairs per
camera, 92 distinct points, 46 of them seen by three or more cameras (the pairing used the current
calibration, so it is biased towards it, which understates what the target fits gain).

**Coverage, the user's concern, measured:** the tracers lie at z -18 to +18 mm, the block at z -70 to
-10. Only 10 % of the tracers are inside the block's bounding box; the median tracer is 32 mm from the
nearest known point (90th percentile 43 mm). The calibration extrapolates over most of the volume.

`vsc.correct.correct_with_fixed_points(..., anchors=..., anchor_share=...)` fits the target points
(known xyz, detected pixels, never triangulated) together with the particles; `fit_to_anchors` fits the
target alone. The target points are left out of each fit by *point* (5 folds, across all cameras), so
their reprojection and their triangulated 3D position (known xyz) are an **independent check**; the
tracer columns are four frames not used for the fit (consistent matches, 1 px tolerance).

| cameras | target 2D residual, held out (median / rms px) | target 3D error, held out (rms / median um, 46 points) | tracer matches 0.5 px | 1 px | tracer 3D change um |
|---|---|---|---|---|---|
| current calibration | 1.10 / 1.23 | 356 / 269 | baseline (1264) | baseline (2838) | 0 |
| tracers only, principal point | 1.06 / 1.28 | 367 / 296 | +32 % | +4 % | 37 |
| tracers only, + lens | 1.04 / 1.24 | 356 / 284 | **+61 %** | +10 % | 72 |
| target only, principal point | 0.47 / 0.60 | 280 / 188 | -98 % | -79 % | 198 |
| target only, + lens | 0.39 / 0.52 | 202 / 157 | **-97 %** | -77 % | 132 |
| tracers + target (50 % weight), + lens | 0.58 / 0.73 | 280 / 169 | +53 % | +9 % | 67 |
| tracers + target (20 % weight), + lens | 0.66 / 0.78 | 290 / 189 | +59 % | +9 % | 69 |

1. **The tracer-only correction does not move the volume away from the target**: the known points are
   as well placed after it as before (3D error 356 um rms either way, residual 1.04 against 1.10 px),
   while the tracer matches rise 61 % at a 0.5 px band. This is the independent check the literature
   does not make: the correction's 72 um change of the tracer points is not a drift away from the
   physical frame, at least where the target is.
2. **The target alone cannot calibrate the measurement volume**: fitted to the target it agrees with
   the held-out target points much better (3D error 202 um, residual 0.39 px) and loses 97 % of the
   tracer matches at the 0.5 px band, because the target does not reach the tracers. The finite target
   is the reason VSC is needed.
3. **Together, they cost almost nothing against each other**: with the target at 20 % of the weight the
   tracer gain is +59 % / +9 % (against +61 % / +10 %) and the held-out target residual falls from
   1.04 to 0.66 px, its median 3D error from 284 to 189 um. A 50 % weight moves that further
   (169 um) at +53 %. Whether the volume *between* the target and the tracers is better placed cannot
   be tested with this target; a target (or a plane) inside the tracer volume could.
4. The current wp2 `.ori` files (dated 2025-11-21; the `.bak` files are from 2010 and unrelated) place
   the block's points at a median 1.1 px from where they are seen: they are not the plate calibration
   but a later one, which the target now disagrees with by about three times the tracer scatter
   (0.34 px).

**lv_multi wp5 (12 training frames, 4 test frames; 76-93 target pairs per camera, 104 distinct points,
77 triangulated from three or more cameras)** behaves differently where the rig does:

| cameras | target 2D residual (median / rms px) | target 3D error (rms / median um) | tracer matches 0.5 px | 1 px |
|---|---|---|---|---|
| current calibration | 0.50 / 0.66 | 234 / 161 | baseline (934) | baseline (2494) |
| tracers only, principal point | 0.58 / 0.76 | 221 / 170 | +51 % | +8 % |
| tracers only, + lens | 0.46 / 0.65 | 208 / 159 | +50 % | -6 % |
| target only, principal point | 0.49 / 0.67 | 251 / 155 | -14 % | -4 % |
| target only, + lens | 0.38 / 0.54 | 157 / 126 | +11 % | -1 % |
| tracers + target (20 %), principal point | 0.52 / 0.72 | 227 / 165 | +43 % | +7 % |
| tracers + target (20 %), + lens | 0.41 / 0.57 | 184 / 140 | +47 % | -6 % |

Its current calibration already agrees with the target (0.50 px, 234 um), the target alone does not
destroy the tracer matches (the target is nearer the tracers than in wp2), the tracer-only correction
again leaves the held-out target points where they were (221 against 234 um), and again the lens terms
lose matches at 1 px where the principal point gains (the model choice of `vsc.select`, confirmed by
the target). A joint fit costs it little (+43 % against +51 %, 227 um).

Also found: `autocalibration._cam_view` split the calibration image into four views whenever
`ptv.splitter` was true, although wp2 has single-view calibration images; detecting the targets of wp2
failed with a reshape error unless `splitter` was set to false in a copy of the YAML. Fixed on the
branch `fix/cam-view-single-view-cal` (off main): an image that already has the camera's size is used
as it is, only a larger multiplexed frame is split (the rule `selfcal` already used).

### A curved window in the truth benchmark (2026-12-06)

Idea from Ling et al. 2026 (a cylindrical window is anisotropic and a free lens polynomial is
radial). `vsc.benchmark.CurvedRig` / error kind `"cylinder"`: the truth rig's window is a cylinder
(axis along world z, or y where the window is perpendicular to z, which it is in wp2 and the cavity
rig) of the given curvature, tangent to each camera's flat window at the point nearest the middle of
the volume; the calibration is the flat model. The forward projection is a Gauss-Newton solve of the
ray through the two cylinders (Snell at each normal). wp2 rig, 1500 particles moving through the known
flow, velocity measured without noise; every camera model is fitted by fixed points to blobs of the
curved truth:

| window radius | disparity before / after the best correction | 3D error um (non-linear part), before / after | scale | velocity gain iso / rest | strain |
|---|---|---|---|---|---|
| 1846 mm | 0.30 px / **0.033** (lens terms) | 422 (157) / 423 (161) | -0.54 % | +0.69 % / 1.0 % -> +0.65 / 0.98 % | 0.9 -> 1.0 % |
| 1105 mm | 0.50 px / **0.146** | 704 (261) / 710 (267) | -0.90 % | +1.16 / 1.7 % -> +1.13 / 1.7 % | 1.5 -> 1.7 % |
| 549 mm | 1.00 px / 0.91-0.94 | 1414 (520) / 1402-1496 | -1.8 % | +2.3 / 3.4 % -> +2.3 / 3.4 % | 2.9 -> 3.1 % |

1. **This is "small disparity, large 3D error" with a physical cause.** For a window bowed by a radius
   of 1.8 m (0.3 px of disparity), the lens terms bring the disparity to 0.033 px, far below the
   centroid noise, and the 3D error stays at 423 um, a scale error of 0.5 %, velocities 0.65 % too large
   and strain 1.0 % off. Nothing in the disparity, the matches or the held-out residuals shows it. The
   three models (exterior, + principal point, + lens) give the same 3D error and the same velocity error.
2. A stronger curvature (R about 550 mm) is not absorbed at all (disparity 1.0 to 0.9 px), and
   `vsc.select` then picks the exterior parameters only, the others being no better.
3. The error is a scale error plus an anisotropic part (the rest-gain is larger than the isotropic gain)
   and a non-linear part: exactly the parts the velocity study found harmful (scale and non-linear).
   It is also what the target-anchored fit would see only where the target is.
4. So a curved or bowed window cannot be diagnosed from the tracers; it needs an independent length
   (step 7: a scale bar or the held-out target points, which in wp2 lie away from the tracers) or its
   physical model. The radii are small curvatures (0.5-2 m); a round vessel (R of 50-200 mm) would
   be seen at once as several pixels of disparity.

## The standard correction: one command (2026-12-07)

`uv run python -m openptv2.vsc.run <parameters.yaml> --out <folder> [--frames 40] [--test 4] [--folds 4]`
(`vsc/run.py`, `vsc/anchors.py`, `vsc/select.py`). The fluid index is not fitted (decision: n3 stays a
measured input). Steps: (1) the calibration block's dots are found in the calibration images and paired
with their known positions (`selfcal.known_body_from_calibration`): the **anchors**; (2) `choose_model`
cross-validates over frames *and* block points: the cameras are fitted with the particles of three
quarters of the frames and three quarters of the block (points held fixed, the block carrying 20 % of each
camera's weight), scored on the left-out frames (consistent matches at 0.5 / 1 / 2 px) and the left-out
block points (their 3D error against the known positions); a model is refused if it would change the
velocities by more than 0.5 % or leave the left-out block more than 5 % worse than the starting cameras;
(3) the chosen model is fitted to everything and checked on `--test` frames no fit used; (4) corrected
`camN.tif.ori` / `.addpar` and `vsc_report.md` go to `--out`, never over the experiment's files; with no
block found it says the correction is anchored to nothing; with no model allowed it writes nothing.

Real recordings (read only, 23 s for wp2):

| | wp2 | lv_multi wp5 |
|---|---|---|
| anchor points | 70 | 95 |
| model chosen | exterior + principal point | exterior + principal point |
| refused | exterior (velocity change 0.61 %), + lens (0.60 %) | + lens (velocity change 0.70 %, matches -6 % / -10 %) |
| held-out block 3D error, start -> chosen | 350 -> 313 um (-11 %) | 229 -> 224 um (-2 %) |
| unseen frames, consistent matches at 0.5 / 1 / 2 px | +28 % / +3 % / +1 % | +43 % / +7 % / +3 % |
| tracer points move | 45 um (scale +0.00007) | 35 um (scale -0.00034) |
| velocities change (scale / rest / varying) | +0.01 / 0.38 / 0.17 % | +0.08 / 0.27 / 0.25 % |

With the block anchored and the lens terms refused, wp2 trades the unanchored study's +59 % at 0.5 px
(lens terms) for +28 % (principal point); the lens terms would take the held-out block a little further
(-13 %) but change the velocities by 0.6 %. `--max-velocity-change 0.01` takes them back.

### Ghosts, bootstrapping and consensus voting; how well is the correction determined (2026-12-08)

The user's idea: tracers are always questionable because of ghosts; bootstrap the VSC and let the fits vote
on which tracer points are real, to trust the calibration more. Tested on the truth benchmark (wp2 rig,
1500 particles, 12 frames, every wrong quadruplet known; `vsc.correct` with the principal-point model):

| case (matching band) | ghosts in the matches | AUC ghost vs real: start / one corrected fit / bootstrap out-of-bag residual / vote | ghosts left keeping 95 % of the real ones: start -> corrected |
|---|---|---|---|
| warp 0.3 px (1 px) | 3.1 % | 0.52 / (0.70) / 0.70 / 0.51 | 2.9 -> 2.5 % |
| warp 0.3 px (3 px) | 7.2 % | 0.81 / 0.88 / 0.88 / 0.78 | 2.9 -> 2.4 % |
| camera drift 0.5 px (2 px) | 9.4 % | 0.51 / 0.945 / 0.945 / 0.68 | 7.4 -> 1.7 % |

1. **Ghosts do not damage the correction.** Fitted to all matches (3-9 % ghosts) or to the real matches only
   the cameras came out the same: 3D error 199 / 200, 198 / 199, 133 / 134 um (disparity 0.176 / 0.175,
   0.174 / 0.173, 0.015 / 0.005). The robust loss and the inlier test absorb them. The correction is not what
   ghosts threaten.
2. **A corrected camera set separates ghosts from real matches far better than the starting set** when the
   start is wrong (AUC 0.51 -> 0.945, ghosts 7.4 -> 1.7 % at the same recall): a ghost's reprojection
   residual is uniform up to the band, a real match's is noise, and the start's error hides the difference.
   This is the band study again: a consistent calibration lets the band, and so the ghosts, shrink.
3. **Bootstrapping and voting add nothing to that**: one corrected fit and the bootstrap out-of-bag median give
   the same AUC to three digits, and the consensus vote is worse (0.68-0.78). Not built into the matching.
4. What a bootstrap is good for is **trust in the correction**: `vsc.trust.bootstrap_correction` refits the
   chosen model to random halves of the frames (and of the block points) and reports the correction's size
   against its standard error (for half-samples the scatter equals the standard error of the fit to all the
   frames), and the same for the velocity change it induces. `vsc.run --bootstrap 12` prints it. Real
   recordings: wp2 43 um, standard error 10 um, 4.4 standard errors, velocity change rest-of-gradient
   +0.36 +- 0.02 %, varying +0.17 +- 0.01 %; lv_multi 36 um, 12 um, 3.1 standard errors. Benchmark: a bowed
   image 13 standard errors; nothing to correct 0.7; a camera drift about 1 (a drift is nearly a pure shift
   in 3D, which the fixed-points correction leaves alone). Fewer than 8 check blobs: "not computed".

The block's weight in the fits is now an option, `--anchor-share` (default 0.2): on wp2 with the chosen
model 5 % of the weight gave +32 % matches on unseen frames and a held-out block 10 % better, 50 % gave +23 %
and 9 %: it hardly matters there.

**Refitting on the points of long tracks (2026-12-08, real data, read only).** Idea (the DLR approach of Schanz
et al.): points on tracks of many frames are almost never ghosts, so correct, re-match, track, keep the tracked
points, refit, and see whether trajectories get longer. Protocol: the standard correction (principal-point model,
block anchors at 20 %) is fitted on 40 spread frames; with it a 60-frame refit window is matched and tracked; the
cameras are fitted again from the original ones either on the points of tracks of 10 frames or more (89 % of
the matches are) or on all matches of that window (same number of frames, same model); each set of cameras
then matches and tracks a separate 60-frame test window no fit used (two-phase tracker, the YAML's
settings):

| cameras fitted on | wp2: points/frame, long tracks (>= 20 frames), mean length | wp1: points/frame, long tracks, mean length |
|---|---|---|
| starting cameras | 1114, 1068, 23.1 | 1137, 1060, 21.5 |
| standard correction (40 spread frames) | 1123, 1094, 23.9 | 1146, 1064, 22.1 |
| all matches of the refit window | 1126, 1099, 24.2 | 1150, 1078, 22.2 |
| points on tracks >= 10 frames of the refit window | 1127, 1095, 24.2 | 1149, 1074, 22.2 |
| spread frames + tracked points | 1126, 1096, 24.0 | 1149, 1070, 22.2 |
| lens terms, spread frames (refused by the velocity criterion) | 1164, 1142, 24.8 | |

1. **Restricting the fit to tracked points does nothing**: 1095 against 1099 (all matches) and 1094 (standard)
   long tracks on wp2, 1074 against 1078 and 1064 on wp1. Ghosts were never the limit of the correction
   (see above) and 89 % of the matches are on tracks anyway. Not built.
2. **The cost of the velocity criterion is visible in tracks**: the principal-point model gains +2.4 % long tracks
   on wp2 (+0.4 to +1.7 % on wp1); the lens terms, which the criterion refuses (they change the velocities by
   0.61 % in the part that varies in space, against 0.16 % for the principal point), gain +6.9 % long tracks and
   +4.5 % points per frame. Whether those extra tracks are right or an artefact of bending the images cannot be
   told from tracks; the benchmark shows lens terms raising the strain error for smooth distortions. The
   tolerance (`--max-velocity-change`, default 0.5 %) is the policy that decides.

**Decision (the user, 2026-12-08): the velocity-change tolerance is 1 %** (`select.MAX_VELOCITY_CHANGE`,
`--max-velocity-change`, was 0.5 %): without a ground truth a tighter guard refuses models for a risk that
cannot be confirmed, and 1 % is below the per-particle noise (8 % of the largest velocity at 0.5 mm per
frame). The block veto (5 %) and the match score stay. Result of `vsc.run` with the new default:

| | wp2 | lv_multi wp5 |
|---|---|---|
| model chosen | exterior + interior + lens | exterior + principal point (the lens terms lose 6-10 % of the matches at wider bands) |
| unseen frames, consistent matches 0.5 / 1 / 2 px | +58 % / +10 % / +2 % | +43 % / +7 % / +3 % |
| held-out block 3D error | 350 -> 304 um (-13 %) | 229 -> 224 um (-2 %) |
| tracer points move | 67 um, 7.1 standard errors | 35 um, 3.1 standard errors |
| velocities change (scale / rest / varying) | +0.01 / 0.35 / 0.60 % | +0.08 / 0.27 / 0.25 % |

### The 0.2-0.3 mm floor at the calibration block is detection noise, not calibration error (2026-12-08)

The held-out block points stay 0.2-0.3 mm from their known positions after the correction. Three candidate
causes were separated on the real blocks (each camera fitted to all its block points with exterior, interior
and lens terms; `scratch/vsc_scripts/floor.py`, 92 / 104 points, 46 / 77 seen by three cameras or more):

| | wp2 | lv_multi wp5 |
|---|---|---|
| residual of the dots about a smooth camera model (median / rms) | 0.37 / 0.47 px | 0.35 / 0.51 px (the tracers agree to 0.34 px) |
| one pixel in object space | 184 um | 173 um |
| 3D error that pure detection noise of that size predicts (rms) | 240 um | 212 um |
| measured offsets of the points seen by >= 3 cameras (rms; x / y / z) | 173 um (53 / 50 / 157) | 148 um (52 / 49 / 129) |
| share of the residual explained by one 3D offset per point (chance for noise alone) | 72 % (47 %) | 72 % (42 %) |
| neighbour correlation of those offsets (random pairs) | +0.20 (+0.02) | +0.47 (+0.06) |
| plane means explain the z offset (chance) | 15 % (7 %) | 11 % (4 %) |
| z offset against z | +2.1 um/mm (+0.21 %), 1.5 standard errors | +2.3 um/mm (+0.23 %) |
| residual against dot size / distance from the image centre | no trend | no trend |

1. **The floor is the detection noise of the dots, amplified by the triangulation geometry**: 0.35 px per
   camera (the same as the tracers, so it is the centroid detector, not the block) is about 65 um laterally
   and, with the cameras on one side at small angles, 130-157 um in depth. The measured offsets are 70-72 %
   of what that noise predicts (the fit absorbs some).
2. **No excess to explain**: the plane means explain 11-15 % of the z offsets (chance 4-7 %), the offsets
   are not smooth in space (neighbour correlation 0.2-0.5, a smooth model error would give 1), the residual
   does not depend on dot size or position. There is no evidence of errors in the block's coordinates or of
   plane-level depth errors; the depth-scale slope of +0.2 % is within two standard errors.
3. *(Corrected 2026-12-08, after the centroid test below: points 1 and 2 overstated "noise".)* The floor
   is **about half independent noise and half structure**, and the structure is not the centroid detector.

**Centroid alternatives (real calibration images, `scratch/vsc_scripts/centroids.py`).** Dots of 50-150 px
area, measured on the raw and on the high-pass-filtered image, scatter about a smooth camera model (in-sample
median / rms; held-out 5-fold median in brackets):

| centroid | wp2 | lv_multi |
|---|---|---|
| the repo detector (on the high-pass image) | 0.370 / 0.467 (0.419) | 0.350 / 0.494 (0.389) |
| weighted grey-level centroid, raw / high-pass | 0.431 / 0.578, 0.431 / 0.594 | 0.411 / 0.590, 0.399 / 0.567 |
| Gaussian fit, raw | 0.358 / 0.475 (0.405) | 0.359 / 10.5 (one dot failed) |
| contour ellipse centre, raw / high-pass | 0.344 / 0.447 (0.407), 0.354 / 0.450 (0.399) | **0.313 / 0.474 (0.350)**, 0.325 / 0.485 (0.363) |

The repo detector is as good as the Gaussian fit and better than a weighted centroid; the best alternative
(the ellipse centre) improves the held-out median by under 10 %. **A better centroid does not lower the
floor.**

**The residuals are not independent**: the residual vector of a dot and that of its nearest neighbour in the
same plane correlate at +0.58 / +0.46 (wp2 / lv_multi), a random dot of the plane at +0.22 / +0.13; the
per-plane mean residual explains 29 % / 20 % of the scatter (chance 7 % / 5 %). In 3D, the cameras agree on
per-plane mean offsets of 40-130 um (x, y, z up to 70, 36, 126 um; they explain 20 % of the variance,
chance 5-9 %) and a linear function of position within each plane explains 47 % / 28 % of the offsets
(chance 26 % / 16 %). So perhaps half of the 0.35 px is shared between neighbouring dots and planes, and
the other half independent noise (about 0.25 px). The shared part is a few tens to about a hundred
micrometres in object space and the cameras agree on it, which fits either (a) the block's real dot and plane
positions differing from the file by that much, or (b) a refraction effect common to the cameras that depends on
depth (the non-transversal distortion of Treibitz et al.); the data cannot tell them apart.

**What the user knows about the block (2026-12-08):** the dot positions within a plane are good; finding the
centroid under improper lighting is difficult, and some dots are imaged off their nominal position because of the
light angles and other imperfections; the block is solid and CNC-machined, so the plane depths are better known,
but could easily be wrong by about 100 um. This fits the structure found above: a dot lit from one side
shifts its apparent centre in a way that is smooth over neighbouring dots and, with the cameras on one side
sharing the lighting, looks like the same 3D shift in every camera (the cameras agreeing on a per-point offset,
72 % against 42-47 % for noise); and plane depths uncertain by about 0.1 mm are the size of the per-plane z
offsets measured (12-126 um). So the block's apparent accuracy is about 0.1-0.15 mm, and the held-out block error
cannot resolve changes below that; the corrections themselves (35-67 um, 3-7 standard errors) are determined
by the tracers, not the block. Consequences: (1) the block is a good *frame* anchor (scale, depth to about 0.1 mm)
and a poor *fine* reference; (2) the way to a better anchor is the lighting of the block images (diffuse, ring
or coaxial light, or the same dot imaged under several light directions and averaged), an experiment-side
change; (3) the block lies 30-80 mm from the tracers, so what it anchors is extrapolated into the volume: a
known length (a dumbbell) moving through the flow volume would be a check where the tracers are.

### A dumbbell as an independent length check in the volume: synthetic model and test case (2026-12-08)

`vsc.dumbbell` (`make_poses`, `analyse`, `sensitivity`; `uv run python -m openptv2.vsc.dumbbell`): two points a
known distance L apart, moved through the measured volume in random positions and orientations, observed by
the truth rig with the setup's centroid noise (0.15 px) and detection probability, triangulated with the cameras
under test. The relative length error against the pose's orientation is a straight line in u_z^2 (u_z: the
component along the viewing axis): intercept = the scale across the viewing axis, intercept + slope = the scale
along it. Same data format as `selfcal.Dumbbell`, so a real recording read with `selfcal.dumbbell_from_store`
goes through `analyse` unchanged. wp2 rig, 20 mm dumbbell, 300 poses, cameras of the model:

| error of the cameras | scale across the viewing axis | along it | single pose | detected |
|---|---|---|---|---|
| none (exact) | +0.02 +- 0.03 % | -0.03 +- 0.05 % | 0.3 % | no (0.6 sigma) |
| camera drift 0.5 px | +0.02 +- 0.03 % | -0.03 +- 0.05 % | 0.3 % | no (0.6 sigma) |
| wedged window 0.5 px | +0.08 +- 0.05 % | +0.38 +- 0.09 % | 0.6 % | yes (4.3 sigma) |
| smooth distortion 0.3 px | +0.10 +- 0.05 % | -0.20 +- 0.08 % | 0.5 % | borderline (2.5 sigma) |
| bowed window 0.3 px | +0.44 +- 0.04 % | +1.05 +- 0.07 % | 0.5 % | yes (16 sigma) |
| bowed window 0.9 px | +1.28 +- 0.08 % | +3.26 +- 0.14 % | 1.1 % | yes (24 sigma) |
| fluid index +1 % | +0.02 +- 0.03 % | -1.07 +- 0.05 % | 0.5 % | yes (20 sigma) |
| fluid index +2 % | +0.01 +- 0.03 % | -2.09 +- 0.05 % | 0.7 % | yes (40 sigma) |

1. **It sees what disparity cannot** (the bowed window and the index error are 0.02-0.3 px of disparity) and
   **says nothing about what does not matter** (a camera drift is a shift: no length, no velocity changes).
2. **A wrong index is a pure depth stretch** (about -1 % along the axis per +1 % of index in this
   configuration where the cameras were not recalibrated; nothing across), a bowed window a scale error in
   both directions, larger along the axis. The length error averaged over orientations of the bowed window,
   about +0.6 %, equals the velocity gain measured for the same case (+0.69 %), so the dumbbell reproduces the
   velocity bias directly.
3. **Design** (standard error of the scale along / across the viewing axis, exact cameras, 0.15 px noise):

   | dumbbell | 30 poses | 100 poses | 300 poses | 1000 poses |
   |---|---|---|---|---|
   | 5 mm | 0.68 / 0.48 % | 0.38 / 0.22 % | 0.20 / 0.13 % | 0.12 / 0.07 % |
   | 10 mm | 0.34 / 0.24 % | 0.19 / 0.11 % | 0.10 / 0.06 % | 0.06 / 0.04 % |
   | 20 mm | 0.17 / 0.12 % | 0.10 / 0.06 % | 0.05 / 0.03 % | 0.03 / 0.02 % |
   | 40 mm | 0.09 / 0.06 % | 0.05 / 0.03 % | 0.03 / 0.02 % | 0.01 / 0.01 % |

   A 20 mm dumbbell with 100 poses sees a 0.3 % depth-scale error at 3 sigma; with 1 px of centroid noise
   (a poorly lit image) the same 100 poses give 0.76 % / 0.48 %. The dumbbell must fit in the volume (the
   wp2 box is 72 x 76 x 40 mm) and be imaged as sharply as the tracers.
4. Tests: `tests/unit/test_vsc_dumbbell.py` (the one-sided rig of `test_data/test_splitter`: exact cameras and a
   drift not seen, an index error of +2 % seen as a -2 % depth stretch, a bowed window as a scale error,
   precision improves with poses and length, and a `selfcal.Dumbbell` goes through the same analysis).

## Step 2. Benchmark with time-dependent motion and partial coverage

Extend `vsc.benchmark`: camera vibration (per-frame image shift or small rotation with a chosen
spectrum and size), a moving window, and a calibration made from target points that cover only part of
the volume (the rest extrapolated). **Passes when** step 1 recovers the imposed motion within its stated
uncertainty.

## Step 3. Per-frame correction of what moves

For the cameras whose time-varying motion is above noise only: a per-frame image shift (and rotation
if step 1 shows it), smoothed in time, applied to the blob positions before matching (no change to the
calibration files). Cameras without significant motion are left alone (Wieneke 2018). **Judged** on
held-out frames of the benchmark and of the real runs: ghost share, matched yield, long-track count,
acceleration noise, 3/4-camera jump, and the 3D change.

## Step 4. A narrower band, fewer ghosts

With the corrected consistency, sweep `eps0`: ghost share and recall against band width (benchmark with
truth; real runs with yield and track length). This is the direct path to fewer ghosts.

## Step 5. The static part, anchored

Static residuals that remain: correct with fixed points (`vsc.correct`) together with the target points
(`selfcal.KnownBody`), so regions the target covered stay tied to it. Report the coverage map and the 3D
change; refuse a correction that moves the volume beyond its uncertainty.

## Step 6. Particles-only disparity maps (larger errors)

Only if steps 1-5 leave errors beyond the matching band: maps from tracked particles, with 2D tracks
that survive missed detections and the requirement that a candidate's disparity stays constant along
its track.

## Step 7. Independent 3D check

Held-out target points, a dumbbell or scale bar, a traverse, or a wall seen in the images; needed before
any correction is used for absolute numbers.
