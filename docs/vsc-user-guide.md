# Volume self-calibration: user guide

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
| how far the blobs are from their particle's rays | 0.24 px | 0.17 px |
| matching band `eps0` | 1.00 px (by hand) | 0.87 px (measured) |
| held-out block points, 3D error | 350 um | 281 um |
| depth uncertainty of one position | 122 um | 83 um |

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

In order of what they gain, as far as we know.

### In the lab

| Do | Why |
|---|---|
| **Know the block's depth coordinates well** (the CNC drawing, the plane positions) | VSC cannot correct the block: after VSC the volume is as accurate as the block, no better. A plane 0.1 mm off and dots biased by lighting leave about 230 um; an ideal block about 30 um. |
| **Put calibration points inside the measured volume**, or spread over its whole depth | In simulation this halves the systematic error (227 to 99 um). A block in front of the volume has to extrapolate. |
| **A deep block**: depth at least a tenth of its width, 40 points or more | A flat or thin block cannot say where the volume is in depth; VSC then does not use it. Under 40 points the report warns. |
| **Light the block's dots evenly** | Dots centred wrongly by uneven light are the second largest error of the block. |
| **Take the block images just before (or after) the recording**, with nothing moved in between | If the cameras move after the block images, VSC still makes them agree again (the matching recovers), but the position of the volume stays as wrong as the movement made it. |
| **Fix the cameras rigidly** | VSC fits one set of cameras for the whole recording; cameras that vibrate during it are not corrected. |
| **Measure the fluid's refractive index** (refractometer) and put it in `mmp_n3` | VSC does not fit it: it cannot be told apart from a camera change. |
| **Record a dumbbell or any object of known size** in the volume | The only check of the velocity scale that does not rely on the block. On wp1/wp2 VSC changes velocities by about 1.5 % from place to place, and nothing in those recordings can confirm it. |
| **Particle images of 3 to 5 px**, not 2 | wp2's blobs are 2-3 px. Their centres carry an error that repeats from frame to frame (84 % of it), which no fit in time removes. Larger images (slight defocus) usually centre better. |
| **Clean walls and the pipe; avoid stuck particles** | 15 % of wp2's points do not move: particles on the pipe and the walls. They are flagged afterwards (below), but they also enter matching and tracking. |

### In the parameter file

| Setting | What to set |
|---|---|
| `criteria: eps0` | the value from the VSC report, after VSC. Before VSC, about 1 px (`eps0` = pixel size in mm). |
| `cal_ori: fixp_name` and the calibration images | must be the block and images of this setup: VSC reads them to find the block. |
| `mmp_n3` | measured, see above. |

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
| `--length` | 9 frames | shorter when the report warns that the window is too long for the motion (fast or strongly curved flow). |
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

The standard errors include the part of the centroid error that repeats from frame to frame (it stays in the
positions; velocities and accelerations average the rest). They do not include a shift, scale or bend of the whole
volume that all cameras agree on: no residual can show that. Depth errors are 5-6 times the sideways ones.

## What VSC cannot do

- correct the block itself, or the fluid's index;
- correct cameras that move *during* the recording;
- tell where the volume is if the cameras moved after the block images (it still repairs the matching);
- remove errors the camera model has no terms for (curved window, uneven lighting of particles): it warns;
- work with two cameras (the band) or with cameras more than about 2 px off (it says to recalibrate).

## Further reading

- [vsc-applicability.md](vsc-applicability.md): each method's limits and the tests behind them
- [vsc-disparity-and-3d.md](vsc-disparity-and-3d.md): why particles alone cannot place the volume
- `docs/plans/2026-12-08-calibration-twists.md` and the `twistN-results.md` notes: the studies this came from
