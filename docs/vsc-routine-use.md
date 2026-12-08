# Correcting the cameras from the recording: routine use

```bash
uv run python -m openptv2.vsc.run <parameters.yaml> --out <folder> [--anchor-share 0.2]
```

Needs: a run store with the detections of the recording (detection done), the calibration images and the
calibration block file named in the parameter file. It reads; it writes only into `--out`.

What it does: finds the block's dots; chooses the camera model by leaving frames and block points out; fits all
cameras and particle positions together, with the block holding the volume; checks on frames it did not use;
measures the epipolar band the corrected cameras need; writes new `.ori`/`.addpar` files and `vsc_report.md`.

To use the result, in a **copy** of the experiment folder: copy the new `.ori`/`.addpar` files into its calibration
folder, set `criteria: eps0:` to the value in the report, run correspondences and tracking again.

Read in the report before using it:

| Line | What to look for |
|---|---|
| consistent matches, corrected cameras | more than with the starting cameras |
| held-out block 3D error | not larger than "as calibrated" |
| velocity change | above 1 % there is a warning: compare with something of known size in the volume |
| standard error of the correction | under 2 standard errors the volume's position is not determined by this data |

When to run it again: after the cameras, window or tank were touched, or when the matched points per frame drop.

## The band

The matcher accepts a blob of another camera when it is closer than `eps0` (mm on the sensor) to the epipolar line,
and a four-camera match needs all six camera pairs to pass. The report sets `eps0` to 4.7 times the median of that
distance over the matches, which keeps 99 % of the true ones if the errors are Gaussian. Use it only together with
the cameras it was measured with.

## On wp2 and wp1 (2026-12-08)

| wp2 / wp1 | starting cameras | previous method (points held fixed) | joint fit, block share 0.2 | joint fit, share 0.05 |
|---|---|---|---|---|
| consistent matches, 0.5 px | - | +58 / +51 % | +42 / +32 % | +63 / +54 % |
| consistent matches, 1 px | - | +10 / +10 % | +8 / +7 % | +11 / +10 % |
| held-out block 3D error um | 350 / 350 | 304 / 303 | 268 / 268 | 289 / 288 |
| measured band px | 1.23 / 1.23 | 0.90 / 0.91 | 1.00 / 1.04 | 0.89 / 0.90 |
| tracer points move um (standard error) | 0 | 67 (9) | 309 (160) | 295 (160) |
| velocity change, varying part % | 0 | 0.60 | 0.99 | 1.01 (warns) |

The previous method's small standard error means that it hardly moves the volume, not that the volume is right: in
simulations it left most of a camera drift's 3D error (docs/plans/2026-12-08-twist4-results.md). The joint fit moves
the volume by 0.3 mm here, and these recordings determine that only to 0.16 mm. The default block share (0.2) was
chosen with the previous method; 0.05 gives more matches with the joint fit and a little less block agreement.
