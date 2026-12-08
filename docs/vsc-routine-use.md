# Better cameras and better trajectories from the recording itself: routine use

Two commands. The first runs after detection, the second after tracking. Both only read the experiment and write
into `--out`. Where each applies and where not: [vsc-applicability.md](vsc-applicability.md).

## 1. Correct the cameras and set the matching band

```bash
uv run python -m openptv2.vsc.run <parameters.yaml> --out <folder> [--anchor-share 0.05]
```

Needs: a run store with detections, the calibration images and the block file named in the parameter file.

It finds the block's dots, matches the particles again with a first correction, chooses the camera model by leaving
frames and block points out, fits cameras and particle positions together with the block holding the volume, checks
on unused frames, measures the epipolar band, and writes new `.ori`/`.addpar` files and `vsc_report.md`.

To use the result, in a **copy** of the experiment folder: copy the new `.ori`/`.addpar` into its calibration folder,
set `criteria: eps0:` to the value in the report, run correspondences and tracking again.

Read in the report before using it:

| Line | What to look for |
|---|---|
| consistent matches, corrected cameras | more than with the starting cameras |
| held-out block 3D error | much larger than "as calibrated": did the cameras move, or is something wrong? |
| residual shared by neighbouring particles | above 0.07 px the camera model leaves a patterned error |
| velocity change | above 1 % there is a warning: compare with something of known size in the volume |
| standard error of the correction | under 2 standard errors the volume's position is not determined by this data |

Run it again after cameras, window or tank were touched, or when the matched points per frame drop.

## 2. Positions, velocities and accelerations

```bash
uv run python -m openptv2.trajectory_fit <parameters.yaml> --out <folder> [--length 9] [--order 3]
```

Fits, for every linked point, a cubic over 9 frames to the blob centres of all cameras. Writes `trajectory_fit.npz`
(per point: `traj`, `frame`, `row`, `pos` mm, `vel` mm/frame, `acc` mm/frame^2, `sigma_pos`, `sigma_vel`,
`sigma_acc`, `cameras`, `residual_px`, `flag`) and `trajectory_fit.md`.

```python
d = np.load("trajectory_fit.npz")
good = d["flag"] == 0          # centred window, nothing suspicious
vel = d["vel"][good] * fps     # mm/s
```

Flags: 1 = at a track's end (larger errors), 2 = not fitted (short track), 4 = poor window (probably a wrong link).

Check in the report: no warning about the window; if there is one, use a shorter `--length`.

The standard errors cover what the residuals can show. A shift, scale or bend of the whole volume that all cameras
agree on is not in them.

## What it gave on wp2 and wp1 (150 frames each, 2026-12-08)

| wp2 / wp1 | as calibrated | new cameras and new band |
|---|---|---|
| matched points per frame | 1162 / 1176 | 1223 / 1246 |
| points per frame in tracks of 5 frames or more | 977 / 989 | 1050 / 1063 |
| mean length of those tracks, frames | 25.0 / 25.2 | 27.5 / 27.4 |
| centroid error seen by the trajectory fit, px | 0.24 / 0.24 | 0.17 / 0.17 |
| depth standard error of a position, um | 122 / 120 | 83 / 85 |

The new band (0.87 px) with the new cameras gives the same tracks as the old 1 px band with fewer poor windows
(1.8 / 1.3 % against 3.0 / 2.2 %).
