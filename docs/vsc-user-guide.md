# Volume self-calibration: user guide

Step by step, with two worked recordings: [vsc-how-to.md](vsc-how-to.md).

Volume self-calibration (VSC) uses the particles of a recording to check and repair the camera calibration, and then
to get positions, velocities and accelerations with honest error bars. This guide says what to do, in the lab and at
the computer, to get the best out of it. Where each step applies and where not, with the tests behind it:
[vsc-applicability.md](vsc-applicability.md).

## The idea in four sentences

The calibration block tells where the volume is; the particles tell whether the cameras still agree with each other.
A particle seen by four cameras gives four rays that should meet in one point: where they miss, the cameras are a
little off. `vsc.run` fits the cameras to thousands of particles and to the block together, so that the rays meet
again and the volume stays where the block says. Then `trajectory_fit` fits each track as a smooth curve to the blobs
of all cameras and says how uncertain every position, velocity and acceleration is.

## What it gives, on two real recordings (wp1, wp2, 2026-12-08)

| | as calibrated | after VSC |
|---|---|---|
| matched particles per frame | 1162 | 1223 |
| mean length of tracks of 5+ frames | 25.0 frames | 27.5 frames |
| centroid error seen by the trajectory fit | 0.22 px | 0.17 px |
| matching band `eps0` | 1.00 px (by hand) | 0.87 px (measured) |
| held-out block points, 3D error | 350 um | 281 um |
| depth standard error of one position | 112 um | 78 um |

## The workflow

1. **Calibrate** with the block as usual (manual orientation, then the GUI or `calib.py`).
2. **Record, detect, match and track** as usual. VSC needs the run store (`res/run.zarr`) with the detections.
3. **Correct the cameras:**
   ```bash
   uv run python -m openptv2.vsc.run <parameters.yaml> --out <folder>
   ```
   Writes new `cam_N.tif.ori` / `.addpar` files and `vsc_report.md` into `<folder>`. Reads the experiment; changes
   nothing in it. Takes about 25 s for four cameras and 40 frames.
4. **Use the result in a copy** of the experiment folder, so that the old results stay:
   - copy the new `.ori` and `.addpar` files over the ones in the copy's `cal/` folder;
   - in the copy's parameter file set `criteria: eps0:` to the value the report gives (the band belongs to the new
     cameras: never use it with the old ones);
   - run correspondences and tracking again (detection need not be repeated).
5. **Positions, velocities, accelerations:**
   ```bash
   uv run python -m openptv2.trajectory_fit <parameters.yaml> --out <folder>
   ```
   Writes `trajectory_fit.npz` and `trajectory_fit.md`.
6. **Run VSC again** after anything touched the cameras, the window or the tank, or when the matched particles per
   frame drop.

## What to update to get the best results

The full list, in the lab and at the computer, is in the
[calibration best practices](calibration_best_practices.md#volume-self-calibration-what-to-update-to-get-the-best-results).
The short version: a deep, well-measured block placed inside the volume, block images taken without moving anything
afterwards, rigid cameras, a measured fluid index, a dumbbell recorded in the volume, clean surfaces, and the new
camera files plus the measured `eps0` used together.

## Settings

### Options of `vsc.run`

| Option | Default | When to change |
|---|---|---|
| `--anchor-share` | 0.05 | the block's share of the fit. 0.01-0.5 give nearly the same 3D error; higher makes the cameras agree less with each other. Raise it only if you trust the block much more than the cameras' agreement. |
| `--no-anchors` | off | no usable block: the cameras are made consistent, the volume stays where the old calibration put it. |
| `--frames`, `--test` | 40, 4 | frames used for the fit and kept for the check; more frames for sparse seeding. |
| `--max-velocity-change` | 0.01 | the velocity change above which the report warns. |
| `--bootstrap` | 12 | fits to random halves, to see how well the correction is determined; 0 to skip. |

### Options of `trajectory_fit`

| Option | Default | When to change |
|---|---|---|
| `--length` | 9 frames | from `--window-sweep` (smallest total acceleration error): long for noisy blobs and gentle motion (wp2: 21), short for precise blobs and curved paths (case 352: 5). |
| `--window-sweep` | off | fit a sample with windows of 5-21 frames first and recommend the length. |
| `--cameras` | | fit the same tracks with other camera files (e.g. from `vsc.run`), to compare without re-matching. |
| `--order` | 3 (cubic) | rarely. |
| `--first`, `--last` | all | to fit part of the recording. |

## Reading the VSC report

| Line | Look for |
|---|---|
| block points used | "too flat" or "only N points": the block cannot hold the volume well |
| model table, **chosen** | the camera model picked by leaving frames and block points out |
| consistent matches, corrected cameras | more than with the starting cameras (if fewer, nothing is written) |
| held-out block 3D error | much worse than "as calibrated" means the cameras moved after the block images, or something is wrong |
| residual shared by neighbouring particles | above 0.07 px the camera model cannot describe everything (curved window, lens, lighting); 3D keeps a patterned error |
| velocity change | above 1 %: check against a known size before trusting velocity magnitudes |
| standard error of the correction | under 2 standard errors the shift of the volume is not determined by this recording |
| matching band | "Do not set": the cameras disagree by more than 2 px; recalibrate |

## Using the trajectory fit

```python
import numpy as np

d = np.load("trajectory_fit.npz")
END, SHORT, POOR, STILL = 1, 2, 4, 8
good = (d["flag"] & (SHORT | POOR | STILL)) == 0     # keep track ends; drop unfitted, suspicious and stuck points
vel = d["vel"][good] * fps                           # mm/s; acc * fps**2 in mm/s^2
```

Per point: `traj`, `frame`, `row` (to find it in the run store), `pos` [mm], `vel` [mm/frame], `acc` [mm/frame^2],
`sigma_pos`, `sigma_vel`, `sigma_acc` (standard errors), `cameras`, `residual_px`, `flag`.

| Flag | Meaning | Usually |
|---|---|---|
| 1 `END` | first or last frames of a track: the window is not centred | keep, errors larger |
| 2 `SHORT` | track under 5 frames, or too few blobs: stored position, no velocity | drop for statistics |
| 4 `POOR` | many blobs far from the curve: probably a wrong link | drop |
| 8 `STILL` | the whole track (15+ frames) does not move sideways | drop if you study the flow: stuck particles, fixed bright spots. A very slow fluid particle near a wall looks the same, so it is your choice. |

The standard errors use how fast a blob's error fades along a track, measured from the recording (on wp2 still 76 %
the same after 4 frames): what does not fade stays in the positions, what fades slowly reaches the velocities and
accelerations. Blobs whose size class has a larger error (merged or very small blobs) are weighted down by it. The
standard errors do not include a shift, scale or bend of the whole volume that all cameras agree on: no residual can
show that. Depth errors are 5-6 times the sideways ones.

## Checking the velocity scale with a dumbbell

Record a rigid dumbbell (two particles or dots a known distance apart) moved through the volume, with the same
cameras. After detection:

```bash
uv run python -m openptv2.vsc.dumbbell --recording <dumbbell parameters.yaml> --length 20 --cameras <vsc.run --out>
```

It compares the measured length with the known one, across and along the viewing axis, for the experiment's cameras
and for the corrected ones. The cameras whose length error is closer to zero give the better velocity scale.

## Optional: the incompressibility check

```bash
uv run python -m openptv2.divergence_check <trajectory_fit.npz> [--compare <other trajectory_fit.npz>]
```

How far the time-averaged velocity field is from divergence-free, how much of that the noise explains, how large a
camera error the test could see (wp2: about 30 % in the velocity gradients; case 352: 10 %), a comparison of two sets
of cameras on the same tracks, and `suspect` points in cells with significant divergence (a post-filter to inspect;
uneven sampling of an unsteady flow also produces them).

## What VSC cannot do

- correct the block itself, or the fluid's index;
- correct cameras that move *during* the recording;
- tell where the volume is if the cameras moved after the block images (it still repairs the matching);
- remove errors the camera model has no terms for (curved window, uneven lighting of particles): it warns;
- work with two cameras (the band) or with cameras more than about 2 px off (it says to recalibrate).

## Further reading

- [calibration_best_practices.md](calibration_best_practices.md): what to change for the best results
- [vsc-applicability.md](vsc-applicability.md): each method's limits and the tests behind them
- [vsc-disparity-and-3d.md](vsc-disparity-and-3d.md): why particles alone cannot place the volume
- `docs/plans/archive/2026-12-08-calibration-twists.md` and the `twistN-results.md` notes: the studies this came from
