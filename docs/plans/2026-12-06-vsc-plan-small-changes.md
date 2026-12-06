# Plan: detect and correct small camera and window motion from the tracers

Status: step 1 done 2026-12-06 (results below), branch `feat/volume-self-calibration`. Follows the research note
[2026-12-06-vsc-research-direction.md](2026-12-06-vsc-research-direction.md) (goal, assumptions,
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
