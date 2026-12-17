# Volume self-calibration (VSC): survey and plan

Status: superseded in direction by [2026-12-06-vsc-research-direction.md](2026-12-06-vsc-research-direction.md) (read that first). Approved 2026-12-05, branch `feat/volume-self-calibration` (from `main`; rebase after
PR #74 merges). Decided: correction A first and B only on evidence; command-line tool first; OTF
after the camera part; the benchmark imitates the real recording wp2. No dumbbell or plate recording
named yet, so step 3 can show consistency, not scale, until there is one.

Inputs: an AI-generated summary (LeapSpace, 2026-12-05) of the workflow and its references; the
source of proPTV, MyPTV and OpenLPT as of this date (read, not run; all MIT licensed).

## The method (Wieneke 2008, Exp. Fluids 45, 549)

1. Detect particles; build candidate matches across cameras with a **wide** epipolar band, so the
   true match is among them even when the calibration is poor.
2. Triangulate each candidate; its disparity in camera c is `d_c = observed - projected`.
3. Divide the volume into sub-volumes. In each, accumulate the disparities of all candidates per
   camera. True matches pile up at one point; ghosts spread out. Take the **peak**, not the mean.
4. Fit a smooth correction to the peaks, update the cameras, and repeat from 1 with a narrower band.
5. Check against something independent: a small disparity does not prove a correct volume.

Later extension: fit the particle image shape per sub-volume (optical transfer function, Schanz et
al. 2013, Meas. Sci. Technol. 24), used by iterative particle reconstruction.

## What exists

| | openptv2 today | proPTV | MyPTV | OpenLPT |
|---|---|---|---|---|
| Candidates | clean 4-camera points matched with the current cameras | epipolar matches | long trajectories, lowest triangulation error | isolated particles on long tracks, balanced over voxels |
| Disparity peaks per sub-volume, ghosts included | **no** | no: the *mean* per sub-volume | no (diagnostic plots only) | no |
| What is corrected | exterior, principal point, k1 k2 p1 p2; joint bundle adjustment, scale anchors | Soloff polynomial refitted to shifted marker projections, per camera | one camera's extended Soloff refitted to its own points | exterior/intrinsics/distortion, or cameras and window planes (refraction) |
| Non-parametric correction field | only the opt-in alignment of 3-camera points | (through the polynomial) | (through the polynomial) | no |
| OTF | no | no | no | Gaussian shape per grid cell |
| Notes | `selfcal.py`, `calibration_consistency.py`, `autocalibration.tracer_self_calibrate` | as shipped, `refine_calibration.py` calls `sys.exit()` before refining | | the online C++ VSC is switched off (`skip_vsc = true`); a Python service does it |

None of the four implements Wieneke's disparity-peak self-calibration. openptv2's bundle adjustment
is comparable to OpenLPT's optimizer. What is missing:

1. **Capture range.** Every current route starts from matches made with the current cameras. If the
   error exceeds the epipolar band, there is nothing clean to fit.
2. **Spatially local error.** A pinhole-plus-flat-window model cannot represent a bent window or
   other smooth distortions. On the real recording wp2 the held-out leave-one-camera-out residual
   stayed at 0.25 px after the joint fit.
3. **An iteration loop** with re-matching and a shrinking band and grid.
4. **OTF** (later).

## What accuracy can be promised

Two numbers, to be reported separately:

- **Systematic disparity** (the peak of a sub-volume). Its statistical error is about
  `sigma / sqrt(N)`: with 0.1 px centre noise and 1000 true matches, 0.003 px. So 0.01-0.02 px is
  statistically reachable *for the peak* on dense or long recordings. What limits it in practice is
  bias: peak locking, overlapping blobs, and a correction too stiff or too loose for the real error.
  A VSC with a correction field has been reported to reach average disparities below 0.02 px
  (Michaelis and Wieneke, ISPIV 2021; from a search summary, full text not read).
- **Single-particle residual.** Bounded below by the centre-finding noise (typically 0.05-0.2 px).
  No calibration reduces it.

And neither is 3D accuracy: any change of the cameras that moves all rays consistently (a
translation, rotation, scale, and approximately smooth deformations) leaves disparities unchanged.
openptv2 has measured this: unanchored fits stretched real volumes by 0.3-1 %.

## Proposed design

A calibration tool, not a run stage: reads detected targets from a run store, writes a new
calibration folder and a report. Toolkit-free, in `openptv2.vsc`.

- **Candidates:** all epipolar candidates within a wide band, from the existing matcher with the
  candidate limit raised, for 2 or more cameras.
- **Peaks:** per camera and sub-volume, a Gaussian-splat accumulator with a sub-pixel peak
  (mean shift), a significance test against the ghost background, and an adaptive grid (cells merged
  until they hold enough). Frames are summed.
- **Correction, in two levels:**
  - A. Refit the existing camera parameters to virtual correspondences (sub-volume centres with the
    peaks removed). No change to any projection code.
  - B. A smooth field `delta_c(X)` per camera (low-order, regularised) for what A leaves. It must be
    applied wherever a 3D point is projected. openptv2 inlines projection in several compiled
    kernels, so B is a much larger change; do it only if A's residual maps show structure that is
    real on held-out frames.
- **Gauge:** remove from the update any component equivalent to a global motion or affine
  deformation; use `KnownBody` / `Dumbbell` anchors when available; report the volume stretch.
- **Acceptance:** judged on held-out frames: disparity, 4-camera matching yield (not lower),
  ray miss distance, and anchor error. Never written over the old calibration.

## Steps and checks

| Step | Delivers | Passes when |
|---|---|---|
| 0. Truth benchmark and baseline | synthetic rigs with known camera errors of 0.5, 1, 2, 5 px and a smooth window-like distortion; realistic centre noise and ghosts; baseline of the current self-calibration | the baseline's capture range and floor are measured |
| 1. Disparity maps | candidates, accumulator, peaks, maps and plots (diagnosis only) | on synthetic, peaks within 0.02 px of the true disparity where a cell has 1000 or more true matches, at all error levels |
| 2. Loop with correction A | iterate match, peaks, refit | recovers 5 px errors; systematic disparity below 0.05 px for camera-parameter errors; 3D error against truth reported |
| 3. Real data | wp1, wp2, lv_multi: held-out scores, tracking before and after, scale against anchors | no loss of matching yield or long tracks; decision on B from the residual maps |
| 4. Correction field B (if 3 asks for it) | field, applied in every projection path | window-like distortion recovered to below 0.05 px; identical results with a zero field |
| 5. OTF (optional) | particle shape per sub-volume | defined after 4 |

## Open decisions

1. Levels: A first and B only on evidence (recommended), or B from the start.
2. Scope of the first release: calibration tool and CLI (recommended), or also a GUI button.
3. Anchors: do you have a dumbbell or plate recording for the real datasets? Without one, step 3
   can show consistency, not scale.
4. Which real recording matters most to you (it sets the volume size, density and error to
   reproduce in step 0)?
5. OTF: in scope now, or after the camera part works (recommended).

## Caveats on the input summary

Its equations and workflow match the method above. Its code is illustrative only: as extracted from
the PDF it lost the indices in `vsc_update` (probably eaten as citation markers), it corrects each
camera alone with no gauge condition, and its 0.25 px histogram bins without a sub-pixel peak
cannot support the target accuracy.

## References

Wieneke (2008) Exp. Fluids 45, 549, doi:10.1007/s00348-008-0521-5. Wieneke (2018) Meas. Sci.
Technol., doi:10.1088/1361-6501/aacd45. Discetti and Astarita (2014) Meas. Sci. Technol. 25, 084001
(more cameras can hurt self-calibration). Cornic et al. (2016) doi:10.1088/0957-0233/27/9/094004
(within a pinhole-Scheimpflug model). Schanz et al. (2013) Meas. Sci. Technol. 24 (OTF). Barta,
Liberzon and Shnapp (2025) doi:10.1088/1361-6501/adc6a2 (calibration methods for PTV). Apart from
what is stated above, these are cited from the input summary and a web search; their full texts were
not read.

## Step 0 results: today's self-calibration against the truth (2026-12-05)

`uv run python -m openptv2.vsc.benchmark` (module `openptv2.vsc.benchmark`). 8 frames, centre noise
0.15 px, detection probability 0.88, 5 % spurious blobs; merged blobs and pixel locking are not
simulated. "Disparity" is measured with exact observations, so it is the systematic error only.
"Forced" takes the fitted cameras even when the method's own acceptance test declines; up to three
match-and-fit rounds.

wp2 geometry and recording (512 px views, `eps0` 0.02 mm, about 1 px; 1500 particles; the rig is
built from the experiment's calibration with `--experiment ... --box -12 60 -11 65 -20 20`):

| error | disparity px: start → selfcal → forced | right matches: start → forced | 3D error um: start → forced | shape um: start → forced |
|---|---|---|---|---|
| drift 0.5 px | 0.50 → 0.056 → 0.007 | 54 → 99 % | 134 → 81 | 0.5 → 3 |
| drift 1, 2, 5 px | unchanged: 7-12 usable points | 0 % | | |
| wedge 0.5 px | 0.50 → 0.026 → 0.026 | 33 → 99 % | 175 → **1883** | 6 → **56** |
| wedge 1 px | unchanged: 130 usable points | 2 % | | |
| warp 0.3 px | 0.30 → **0.15** → **0.14** | 87 → 97 % | 206 → **11520** | 109 → 159 |

In-repo cavity rig (1280 × 1024, `eps0` 0.04 mm, about 3 px; 900 particles):

| error | disparity px: start → selfcal → forced | right matches: start → forced | 3D error um: start → forced | shape um: start → forced |
|---|---|---|---|---|
| drift 0.5 px | 0.50 → 0.50 (declined) → 0.010 | 96 → 99.9 % | 144 → 68 | 3 → 2 |
| drift 1 px | 1.00 → 0.010 → 0.010 | 85 → 99.9 % | 289 → 94 | 5 → 2 |
| drift 2 px | 2.00 → 0.79 → 0.79 | 0 → 88 % | 578 → 221 | 10 → 31 |
| drift 5 px | unchanged: 144 usable points | 0 % | | |
| wedge 0.5 px | 0.50 → 0.50 (declined) → 0.014 | 98 → 99.8 % | 121 → 44 | 8 → 8 |
| wedge 1 px | 1.00 → 0.021 → 0.021 | 92 → 99.8 % | 243 → 148 | 16 → 14 |
| warp 0.3 px | 0.31 → 0.31 (declined) → 0.14 | 99 → 99.6 % | 170 → 227 | 55 → 109 |

What this says:

1. **Capture range is the gap.** Today's method works only while matching works: up to about half of
   the epipolar band. On wp2 it cannot start at 1 px. Steps 1 and 2 address this.
2. **Where it starts, it is already accurate** for camera-parameter errors, and for a wedged window:
   0.007-0.026 px systematic disparity.
3. **A smooth distortion stays at 0.14 px** on both rigs: the camera parameters cannot represent it.
   This is the first evidence for correction B.
4. **A small disparity can hide a large 3D error.** On wp2 the fits that fixed the disparity moved
   the volume by 2 mm (wedge) and 11 mm (warp). The gauge condition and anchors are not optional.
5. The acceptance test declines good fits for a handful of matches ("0.0 % fewer 4-camera matches")
   on the cavity rig at 0.5 px; the loop of step 2 needs a tolerance there.
