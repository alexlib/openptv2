# Volume self-calibration in practice: does it help my recording, and how to apply it

A worked recipe. It reproduces, on the wp1/wp2 recordings, this result (150 frames re-matched and re-tracked):

| wp2 / wp1 | as calibrated | corrected cameras and measured band |
|---|---|---|
| centroid error seen by the trajectory fit | 0.22 / 0.22 px | 0.17 / 0.17 px |
| depth standard error of one position | 112 / 113 um | 78 / 80 um |
| matched particles per frame | 1162 / 1176 | 1223 / 1246 |
| mean length of tracks of 5+ frames | 25.0 / 25.2 frames | 27.5 / 27.4 frames |

and shows, on the synthetic case 352, a recording where the right answer is to change nothing.

Background: [vsc-user-guide.md](vsc-user-guide.md). What to change in the lab:
[calibration best practices](calibration_best_practices.md#volume-self-calibration-what-to-update-to-get-the-best-results).
Limits and their tests: [vsc-applicability.md](vsc-applicability.md).

## 1. Does my recording have a problem VSC can solve?

VSC repairs one thing: cameras that no longer agree with each other (moved, warmed up, a window shifted, a calibration
that was never quite right), while the block still says where the volume is. Signs, and how to see them:

| Sign | How to see it | What VSC can do |
|---|---|---|
| fewer matched particles than the detections suggest; many points seen by only 2-3 cameras | the batch log; `trajectory_fit` report (cameras per point) | more matches, longer tracks |
| the band (`criteria: eps0`) had to be widened by hand to get matches | the parameter file; `vsc.run` report: "the recording asks for X px with the starting cameras" larger than about 1 px | narrower band, fewer ghosts |
| blobs sit further from their particle's rays than the detection noise | `vsc.run` report: held-out residual; consistent matches at 0.5 px much fewer than at 1 px | cameras that agree again |
| the cameras, the tank or the window were touched after the calibration | your lab book | correct the cameras (but where the volume is stays as the old block images say) |
| velocities, accelerations need error bars | | `trajectory_fit` gives them |

Signs that VSC has **nothing to do** (case 352): every camera model gains less than 2 % consistent matches and the
report writes no correction; the band measured is far below the one in use but the distances have a long tail. Then
the calibration is already as good as the detection, and the report says so.

The first look costs nothing: `vsc.run` only reads the experiment.

```bash
uv run python -m openptv2.vsc.run <experiment>/parameters_Run1.yaml --out <experiment>_vsc
```

## 2. Read the report and decide

| Report says | Decide |
|---|---|
| a model **chosen**, consistent matches up (wp2: +73 % at 0.5 px, +14 % at 1 px) | apply it (step 3) |
| "No correction is written" | keep the cameras; you may still use the band, if one is offered |
| block "too flat" or "only N points" | the correction holds the cameras together but not the volume's depth; improve the block next time |
| held-out block 3D error much larger than as calibrated | the cameras moved after the block images (then expected), or something is wrong: check before applying |
| residual shared by neighbouring particles above 0.07 px (wp2: 0.12) | apply, but expect a remaining error that varies with place (optics, pipe, lighting) |
| velocity change above 1 % (wp2: 1.4 %) | apply for matching and tracking; check velocity magnitudes with a dumbbell (step 6) |
| standard error under 2 (wp2: 1.8) | the shift of the volume is weakly determined: velocities and gradients are fine, absolute positions less so |
| "Set criteria.eps0 = ..." | use that band with the new cameras |
| "Do not set this band" (long tail, or above 2 px) | keep the band you have |

## 3. Apply it, in a copy of the experiment

The detections stay; only matching and tracking are redone. Images need not be copied.

```bash
cp -R <experiment>/cal <experiment>/parameters_Run1.yaml <experiment>/man_ori.dat <copy>/
mkdir <copy>/res && cp -R <experiment>/res/run.zarr <copy>/res/
cp <experiment>_vsc/cam_*.tif.ori <experiment>_vsc/cam_*.tif.addpar <copy>/cal/
# in <copy>/parameters_Run1.yaml: criteria: eps0: <value from the report>
uv run openptv2-batch <copy>/parameters_Run1.yaml <first> <last> --mode match
uv run openptv2-batch <copy>/parameters_Run1.yaml <first> <last> --mode tracking
```

On wp2 (frames 1-60) this gave 1235 matched particles per frame instead of 1177 and 1057 links per frame instead of
987. In the GUI: open the copy, replace the camera files, set the band, run correspondences and tracking.

## 4. Positions, velocities, accelerations

```bash
uv run python -m openptv2.trajectory_fit <copy>/parameters_Run1.yaml --out <copy>_traj --window-sweep
```

`--window-sweep` fits a sample with windows of 5 to 21 frames and recommends the length with the smallest total
acceleration error (noise against smoothing of the real motion). Run again with `--length <recommended>` when it
differs from 9:

| Recording | blob noise | recommended window | why |
|---|---|---|---|
| wp2 | 0.22 px | 21 frames for accelerations | noisy blobs, gentle motion: noise dominates up to 15 frames |
| case 352 | 0.024 px | 5 frames | precise blobs, strongly curved paths: longer windows bend the path |

The window matters most for accelerations; for positions the per-frame triangulation can already be better than any
fit when the blobs are very precise (case 352: 2.6 um per frame, 2.9 um with a 5-frame fit, 3.5 um with 9, against the
ground truth).

Keep, for flow statistics, the points whose flag has none of `SHORT` (2), `POOR` (4), `STILL` (8):

```python
d = np.load("<copy>_traj/trajectory_fit.npz")
good = (d["flag"] & (2 | 4 | 8)) == 0
```

## 5. Did it help? Compare before and after

The same two numbers as in the table at the top:

```bash
uv run python -m openptv2.trajectory_fit <experiment>/parameters_Run1.yaml --out before_traj
uv run python -m openptv2.trajectory_fit <copy>/parameters_Run1.yaml --out after_traj
```

Compare "Centroid error measured from the recording" and the depth standard error in the two reports; the matched
particles per frame and the track lengths come from the batch logs (or `trajectory_fit.npz`: count points per frame,
points per `traj`).

To see what the new cameras alone do to the **same** tracks (no re-matching):

```bash
uv run python -m openptv2.trajectory_fit <experiment>/parameters_Run1.yaml --cameras <experiment>_vsc --out same_tracks_new
uv run python -m openptv2.divergence_check before_traj/trajectory_fit.npz --compare same_tracks_new/trajectory_fit.npz
```

The incompressibility check says which set of cameras gives the more nearly divergence-free flow, and how large a
camera error it could see at all: on wp2 only errors of about 30 % in the velocity gradients, on case 352 about 10 %.
So it catches gross errors, not the 1.5 % a correction typically makes. Its `suspect` points (cells with significant
divergence) are a post-filter to look at, not to apply blindly: on wp2 they are 35 % of the points, mostly from
averaging an unsteady, unevenly sampled flow; on case 352 6 %.

## 6. Check the velocity scale with a dumbbell

Nothing in a tracer recording checks the scale of the velocities: the block is the only length. Record a dumbbell of
known length moved through the volume, detect it, then:

```bash
uv run python -m openptv2.vsc.dumbbell --recording <dumbbell>/parameters_Run1.yaml --length 20 --cameras <experiment>_vsc
```

## 7. Choosing the parameters

| Parameter | Default | How to choose |
|---|---|---|
| `--anchor-share` (vsc.run) | 0.05 | the block's weight against the particles. 0.01-0.5 give nearly the same 3D error; higher makes the cameras agree less with each other. Leave it unless you trust the block far more than the particles. |
| `--frames` / `--test` (vsc.run) | 40 / 4 | more frames for sparse seeding (under about 300 particles per frame) |
| `--no-anchors` (vsc.run) | off | when the block images do not belong to this setup |
| `criteria: eps0` | report | the measured value with the new cameras; keep yours when the report says "Do not set" |
| `--length` (trajectory_fit) | 9 | from `--window-sweep` |
| flags to drop | | `SHORT`, `POOR` always; `STILL` for flow statistics |
| `--cell` (divergence_check) | 4 mm | at least 30 points per cell over the recording; larger for sparse data |

## Two recordings, two outcomes

**wp2 (real, four cameras, silicone pipe in glycerol and water).** Starting band 1.23 px measured against 1.00 px set:
the cameras disagree. The full camera model is chosen (+73 % consistent matches at 0.5 px), the band drops to
0.87 px, held-out block error 350 to 281 um. After re-matching and re-tracking: the table at the top. Warnings that
stay: 1.4 % velocity change (check with a dumbbell), 0.12 px of place-dependent error left, 14.5 % of the points
stuck on the pipe and walls.

**Case 352 (synthetic, piv.jp, three cameras nearly in a line).** The calibration is at the noise floor: every camera
model gains under 1 % and all are refused; no correction is written. The band from the median would be 0.13 px, but the
distances have a long tail (95th percentile 7.3 times the median): the report keeps 0.5 px. Against the ground truth that
was right: 0.13 px loses 2 % of the true particles (recall 0.950 against 0.971), 0.5-0.7 px is the best band (F1 0.929).
For the trajectory fit the sweep recommends 5 frames, as the ground truth confirms.
