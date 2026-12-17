# Twist 2, calibrate the error (per-ray uncertainty): results (2026-12-08)

> The code of this study (`vsc.oddcamera`) is not merged; it stays on branch `vsc/twist2-ray-uncertainty`.
>
> **Correction (2026-12-08, later):** blob size does matter at the ends. With all 1072 frames of wp2, blobs of 12
> pixels or more (6 %) have 1.7-2.2 times the typical error, blobs under 5 pixels 1.1-1.4 times; this study binned too
> coarsely to see it. `trajectory_fit` now weights blobs by their size class (docs/vsc-applicability.md).

## Per-blob weights: nothing to work with

Real wp2, 167 000 blobs of four-camera matches (60 frames): the per-axis reprojection residual is 0.16-0.22 px over
all quintiles of blob size and brightness, 0.18 px over all quintiles of the distance to the nearest blob, and
0.17-0.19 px between the cameras. Weights from this would change the result by a few percent at most, so weighted
triangulation was not built.

## The odd-camera test: no gain

Tool: `uv run python -m openptv2.vsc.oddcamera --experiment <yaml> --box -12 60 -11 65 -20 20`. A four-camera match
loses one camera when leaving it out lowers the chi-square of the residuals by more than a threshold (2 dof).

| cameras | test | right matches flagged | one-wrong-blob matches flagged | 3D error median / 90 % / rms um |
|---|---|---|---|---|
| exact, 1 px band | all four | - | - | 58 / 133 / 83 |
| | threshold 13.8 | 0.6 % | 27 % | 58 / 134 / 84 |
| | threshold 6 | 15 % | 53 % | 62 / 149 / 93 |
| drift 0.5 px, 2 px band | all four | - | - | 139 / 253 / 173 |
| | threshold 13.8 | 0.0 % | 1 % | 139 / 253 / 173 |

**Verdict: no gain.** The wrong blob lies inside the band, so it is rarely significantly inconsistent; and with a
miscalibration the residual noise estimate absorbs it. Since these matches are about 1 % of all points, even a
perfect detector would change the position error by about 1 %.

**Conclusion for the error budget: at this seeding density (1500 per frame, wp2 geometry) wrong matches are not a
significant source of position error.** Centroid noise in depth and the calibration are.
