# Twist 4, a ray-space correction field: results (2026-12-08)

> The code of this study (`vsc.rayfield`) is not merged; it stays on branch `vsc/twist4-ray-field`.

Code: `vsc.rayfield` (`fit_ray_field`, and the control `joint_camera_fit`).
`uv run python -m openptv2.vsc.rayfield --experiment <yaml> --box -12 60 -11 65 -20 20`

The field adds to every pixel's refracted ray a polynomial change of its origin and direction (degree 1: 12 numbers
per camera), fitted jointly: tracers must meet, calibration block points must lie on their rays.

## The main finding is about the correction we already have

`correct_with_fixed_points` (used by `vsc.run`) holds the triangulated points fixed while it fits each camera, so
the known block points can only pull a little in each of its 4 rounds. It removes the disparity but hardly the 3D
error. A joint fit of the same camera parameters to the same data (tracers triangulated inside the residual) does.

Camera drift after the block calibration, openptv2 matching (2 px band), ideal block outside the volume, RMS 3D
error in the volume [um]:

| drift | no correction | current correction (full model) | joint fit (full model) |
|---|---|---|---|
| 0.25 px | 72 | 66 | 41 |
| 0.5 px | 137 | 126 | 40 |
| 1 px | 276 | 249 | 43 |

This was not visible in the earlier checks, which looked at disparity, yield and held-out block points.

## The block sets the floor

Start cameras calibrated on the same imperfect block, then corrected (RMS 3D error um, 3 seeds):

| block | no change since calibration | drift: current | drift: joint |
|---|---|---|---|
| ideal, outside the volume (z -70..-25) | 28 | 719 | 28 |
| plane depths wrong by 0.1 mm | 139 | 685 | 136 |
| dots biased by lighting, 0.25 px | 126 | 683 | 133 |
| both, outside | 227 | 648 | 232 |
| both, **inside** the volume (z -20..20) | 99 | 575 | 99 |

(a larger drift than in the table above)

**The same block placed inside the measurement volume halves the systematic error.**

## What the ray field adds

- Errors of the optics that were there during the block calibration (tilted window face, 1 % wrong index) are mostly
  absorbed by the block calibration itself; no tracer correction improves them.
- A curved window is the exception: ray field degree 1 gives 102 um against 178-214 um (0.3 px), and 251 um against
  505-576 um (0.9 px), ideal block.
- Degrees 2 and higher extrapolate badly from the block into the volume.

## Real wp2 (70 block points, 4-fold held out; 7000 tracers of unseen frames)

| method | tracer rays miss um | held-out block 3D error um | tracers move um | velocity gradient change % |
|---|---|---|---|---|
| current cameras | 42.5 | 426 | 0 | 0 |
| current correction | 31.4 | 360 | 69 | 0.72 |
| joint camera fit | 32.7 | 291 | 322 | 1.29 |
| block only, full camera model | 125 | 195 | 118 | 1.24 |
| ray field degree 1 | 35.6 | 248 | 967 | 4.95 |
| ray field degree 2 | 26.7 | 165 | 626 | 3.43 |

Only the degree-2 field agrees with both the block and the tracers. But it moves the volume by 0.6 mm where nothing
measures whether that is right, and it exceeds the 1 % velocity limit. The stored cameras reproject these block
detections at 0.85-1.65 px, so these block points disagree with the calibration in use; why is not known
(different calibration images, or the detection used here).

**Verdict:** the ray field is not ready: useful in principle for curved windows, unverifiable on wp2 without a
known length or points *in* the volume. The joint fit is the thing to take over.
