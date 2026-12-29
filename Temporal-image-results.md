# OpenPTV3 | Does a faint peak follow the predicted motion?

[Previous reassignment study](Reassignment-results.md) · [Research plan](OpenPTV3-research-plan.md) · [Measurements](scripts/holistic/temporal_results/)

## Decision

Use temporal image support as evidence when comparing competing assignments. A moving peak alone cannot establish a distinct particle. Keep saturated neighborhoods separate. Estimate and validate view-specific projection errors before judging motion.

![Five-frame raw intensity measurements](scripts/holistic/temporal-peaks.png)

The panels follow the predicted image path. The first and last examples have isolated peaks. The middle one has an adjacent saturated region that follows the prediction too. The display follows the local projected velocity. Scoring uses the exact projection at each frame.

## Method

Use the earlier geometry-ranked replacements of two-view points by triples. Focus on the subset that keeps one original detection and changes its partner. Neither position uses the omitted camera directly. The original inventory of available detections was constructed with all cameras, so the exclusion is conditional.

For each proposed triple, form up to three image paths per contributing view across five frames. Estimate a common 3D velocity for each combination by least squares with projection Jacobians. Minimize mean squared image velocity error plus one quarter of the mean squared local path cost. Require a finite combination. Project the selected constant 3D velocity at offsets −2 through +2 into the omitted camera. No calibrated optical transfer function is used.

Keep the previous grayscale rule. The central 3×3 maximum must equal the 5×5 maximum and exceed the 15×15 median by at least 20 levels. Require the central frame and three of the four other frames to pass. The old-position control uses the same 3D velocity starting at the old point. Additional controls freeze the prediction, run the path backward against unchanged images or displace it eight pixels in 16 directions. The reversed-path control deliberately mismatches time. It is distinct from reversing both observations and tracking direction.

## February 15 recordings

| Sequence | Partner changes | Usable motion | Center peak | Five-frame pass | Old position | Stationary | Reversed | Displaced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 24 | 11 | 11 | 11 | 0 | 0 | 0 | 22/176 |
| 7 | 15 | 8 | 5 | 2 | 0 | 0 | 0 | 0/128 |

Of 39 proposed changes, 19 supplied motion from all three contributing cameras. Among those 19, 16 had no listed detection within one pixel of the omitted prediction. Ten of the 16 passed, eight in Sequence6 and two in Sequence7. All ten had peaks in all five frames. Missing motion in the other 20 proposals cannot be treated as successful verification.

Seven of these ten had a saturated pixel within a 25×25 neighborhood in the center frame. In three cases the central 3×3 region itself saturated. Missing a detection within one pixel can therefore reflect a displaced centroid or overlap. The three isolated examples were Sequence6 frame 43 camera 2 and Sequence7 frames 80 and 81 camera 0. The latter two windows overlap and likely follow the same feature. Windows are not independent particle counts.

## February 14 recordings and self-calibration diagnostic

Sequences 1 and 2 had 37 and 23 partner changes, with 30 and 16 usable velocities. Every complete test omitted zero-based camera 1. The original calibration produced no passing paths for these changes. The other three cameras often showed motion support.

For each sequence separately, take early centers 3–48, using only triples retaining both original detections. Form all offsets from predicted image positions to detected positions in camera 1. Start at the modal 4-pixel bin, select offsets within 7 pixels, and fit an affine correction by least squares with successively tighter gates. The shift-only control uses the initial inlier median. Evaluate centers 53–98. No image frames overlap the fitting interval. This was exploratory because the offset pattern was noticed on the full recordings.

| Sequence | Median shift (u,v), px | Median nearest detection distance before / after, px | Original | Shift only | Affine | Old position after correction |
|---|---|---:|---:|---:|---:|---:|
| 1 | −44.78, −27.48 | 28.53 / 0.30 | 0/13 | 9/13 | 9/13 | 2/13 |
| 2 | −68.86, −48.26 | 68.92 / 0.24 | 0/6 | 4/6 | 5/6 | 1/6 |

Stationary, reversed and all 304 displaced paths failed on this subset. All 14 successful corrected paths already had a nearby center detection. This is evidence for projection alignment. It adds no new faint-particle recoveries. The omitted view supplied early calibration data and later evaluation pixels. The correction absorbs errors in the relative camera model, which can originate in more than one camera. Physical camera parameters and original files remain unchanged.

The offset CSVs contain the two-component median shift in the first numeric row. The last three rows form a 3×2 matrix A. Correct a row vector (u,v) by adding [u,v,1] A in pixels. This diagnostic mapping is specific to the sequence and sampled region. Do not apply it directly to ray tracing or another sequence.

## Next test

Fit a physically consistent camera correction with independent spatial and temporal validation. For close peaks, compare the measured separation and relative motion over time against a single broad image feature. Require corroboration from another view before counting two particles. Evaluate on known overlapping synthetic images and additional jet recordings before promoting a GUI setting.

## Reproduction

The Mac worktree uses precomputed stores at ../jet_dec28/hp1/r0, ../jet_dec28/seq2/r0, ../jet_cal/conventional and ../jet_cal/sequence7. The first two runs used different original detection settings. Keep the sequences separate.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../temporal_trials_repeat
python -m scripts.holistic.temporal_pixels "$out" 1 2 6 7
python -m scripts.holistic.temporal_alignment "$out"
python -m scripts.holistic.temporal_summary "$out"
python -m scripts.holistic.temporal_figure "$out"
python -m pytest -q tests/unit/test_temporal_pixels.py tests/unit/test_reassign.py tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

The selected suite passed 87 tests. The summary CSV lists paired evaluations, with the number of passing shifted controls in ring. Candidate rows lacking usable motion are excluded from temporal scores. The figure script regenerates the tracked PNG.

The physical camera test and batch results are in [Pose-iteration.md](Pose-iteration.md).
