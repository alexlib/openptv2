# OpenPTV3 | Trajectory-based camera pose and missing observations

[Previous pixel experiment](Temporal-image-results.md) · [Measurements and fitted poses](scripts/holistic/pose_results/)

## Decision

Use the fitted poses for further February 14 experiments in isolated copies. Keep raw intensity centroids separate from accepted detections. Their offsets are predictable on some tracks, but direct equal-weight refitting degraded local consistency.

## Physical camera model

For each recording, keep cameras 0, 2 and 3 fixed. Fit camera index 1 with the OpenPTV refractive projection model. Intrinsics, lens distortion and interface geometry remain fixed. Initialize matches from the earlier modal displacement and affine pixel fit. Within each early frame keep unique target matches within three pixels of the affine prediction. Only proposals retaining both original detections enter the calibration fit. Use robust soft-L1 reprojection loss with scale 0.6 pixels and a regularization residual of 0.5 per 2 mm or 0.01 rad change.

Compare rotation alone against rotation plus translation using training centers 3–28 and validation centers 33–48. Both sequences selected the full pose by median distance to the nearest detection. Refit through center 48, save and reload the orientation and additional parameters. Test centers 53–98. These are previously explored sequences and late frames can contain the same particles. A fitted pose can absorb errors in the other cameras. It does not establish that camera 1 physically moved.

| February 14 | Early matches | Test projections | Original median | Affine median | Saved pose median | Saved within 1 px |
|---|---:|---:|---:|---:|---:|---:|
| Sequence1 | 210 | 164 | 51.72 px | 0.49 px | 0.48 px | 117 |
| Sequence2 | 159 | 146 | 84.01 px | 0.41 px | 0.88 px | 88 |

The distances measure proximity to the nearest detected spot. The identity is unknown. Sequence2 has a 143.34 px 90th percentile, also seen with the affine model. Missing detections, poor geometry and wrong source correspondences remain possible. On the late Sequence2 sample rotation alone achieved 0.74 px. The validation-selected full pose was retained to avoid test-set model selection.

## Four controlled OpenPTV2 runs

Rerun the baseline and fitted orientation in separate work folders for both sequences, 100 frames each. Use the same executable, YAML within each pair, two_phase tracker, both directions, zero holistic rounds, shared correction off. Verify identical target counts, order and x,y coordinates for 800 camera-frames. Sequence1 and Sequence2 retain different original detection settings. Compare within each sequence.

| Frames 53–98 | Links before / after | Links with ≥3 views at both ends | Chains ≥20 frames | Median vertical displacement, mm/frame |
|---|---:|---:|---:|---:|
| Sequence1 | 705 / 1,127 | 160 / 778 | 7 / 20 | 0.1790 / 0.1780 |
| Sequence2 | 560 / 1,061 | 44 / 560 | 6 / 19 | 0.2417 / 0.2405 |

Clip to the late interval, split at gaps, retain chains of at least five consecutive positions. All-frame links were 1,728 → 2,551 and 1,291 → 2,517 respectively. Counts measure yield. They cannot establish identity precision, ghost rate or superiority to OpenLPT.

## Missing image observations

For each five-frame trajectory window centered in 53–98, project into each camera omitted from all five stored correspondences. Selection still depends on the original tracking pipeline. Require the earlier 20-level peak rule at the center and at least three neighboring frames. Compare stationary, reversed and sixteen displaced paths. In pose runs, 150 and 144 moving windows passed on complete comparisons. Stationary and reversed passed zero. Summing the average ring success per window gave 1.81 and 8.06 respectively. Overlapping windows are correlated.

For a candidate centroid require the prediction and the measured centroid to be more than three pixels from the nearest stored target, no saturation within a 25×25 patch, and the maximum of a 9×9 patch in its central 3×3 region. Weight intensities above the local median plus five and reject duplicate claims within three pixels. This yielded 55 and 67 candidate image observations across 15 track IDs in each sequence. Of these, 105 have another candidate in the same view and track at an adjacent frame. They are additional measurements of existing tracks.

Test equal-weight triangulation by a linearized least-squares update on the original rays and added centroids. Compare with the midpoint of unchanged adjacent positions for 110 interior track positions. Sequence1 median deviation increased from 12.4 to 29.6 µm, Sequence2 from 8.8 to 21.5 µm. Only 24 improved. Midpoint agreement measures smoothness and can penalize true acceleration. No positions were overwritten.

For each centroid with at least two same-track, same-camera observations five or more frames away, estimate the median residual from those other observations. Across 53 cases in six track-camera groups, median image residual changed from 0.959 px to 0.294 px. A camera-wide median using other tracks gave 0.999 px. The local estimate improved 48 cases. This is a conditional, offline diagnostic. It uses available future and past observations and does not prove improved 3D accuracy.

## Next experiment

Test whether the offsets generalize across nearby independent trajectories at similar depth. Compare a spatial correction with a track-specific correction and a zero-correction control on unseen tracks. Evaluate with synthetic position and acceleration truth as well as a separate camera before permitting a centroid to move a point.

## Reproduction on the research Mac

The feature worktree and sibling directories must preserve the layout used by the previous study. The setup needs ../temporal_trials/paths1.csv and paths2.csv and the original stores and image links under ../jet_dec28/hp1/r0 and ../jet_dec28/seq2/r0. Use a new destination for a repeat.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../pose_trials_repeat
for stage in iteration audit observations support offsets
do
  python -m "scripts.holistic.pose_$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_pose_iteration.py tests/unit/test_temporal_pixels.py tests/unit/test_reassign.py tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

The selected suite passed 90 tests. Existing prepared GUI runs are in ../pose_trials/seq1 and ../pose_trials/seq2, with baseline1 and baseline2 beside them. Open each from its own experiment directory using openptv2-gui parameters_Run1.yaml. Each has its own calibration and res/run.zarr. Source TIFFs are symlinks. Candidate observations are stored only in ../pose_trials/centroids.csv and the committed copy.

Cross-track and cross-recording tests are in [Volume-transfer.md](Volume-transfer.md).
