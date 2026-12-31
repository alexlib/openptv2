# OpenPTV3 | Can a residual correction transfer to another trajectory?

[Prior pose experiment](Pose-iteration.md) · [Measurements](scripts/holistic/volume_results/)

## Decision

A smooth three-dimensional field predicts some camera residuals across independent recordings. The measurement process matters. Use the field to predict where to search and retain the original physical camera files. Keep conventional targets and recovered raw centroids separate until a common localization method is validated. A correction learned from assigned detections worsened predictions for recovered faint peaks.

![Cross-sequence results for camera 2](scripts/holistic/volume-transfer.png)

## Four-view observations in the February 15 jet

Rotate the omitted camera over all four views. Reconstruct each position from the other three refracted rays followed by two least-squares reprojection steps. Predict the omitted pixel coordinate and measure its vector residual to the original target. Original four-camera matching can bias the sample toward small errors. The field measures relative prediction error and includes errors from the three contributing cameras. It is unsafe to apply four such fields simultaneously as independent physical calibrations.

For each camera fit on frames 1–48. Evaluate on frames 53–100 after excluding every tracked ID in the fitting sample. Repeat with the other sequence supplying the early training points. A different track ID can still be a fragment of the same particle. Test populations comprise 1,316 four-view positions on 197 tracks in Sequence6 and 1,187 on 243 tracks in Sequence7. Each position contributes four predictions.

Fit two residual components using all linear and quadratic terms in standardized coordinates, regularized least squares and four robust iterations. Compare constant median, image-plane quadratic, 3D quadratic and a distance-weighted average over 32 nearby observations.

| Median error in pixels | Original | Constant | 2D | 3D | Local |
|---|---:|---:|---:|---:|---:|
| Sequence6, earlier tracks | 0.415 | 0.375 | 0.380 | 0.337 | 0.328 |
| Sequence7, earlier tracks | 0.463 | 0.426 | 0.459 | 0.342 | 0.395 |
| Sequence6, trained on 7 | 0.415 | 0.389 | 0.396 | 0.323 | 0.492 |
| Sequence7, trained on 6 | 0.463 | 0.452 | 0.466 | 0.395 | 0.353 |

The 3D model improved the median per-track error on 284 of 440 IDs across recordings. Performance varied. Camera 2 in Sequence6 worsened from 0.379 to 0.388 px with earlier-track training. On the earlier February 14 sample of 122 recovered centroids, only 118 had at least three other tracks from the same camera and sequence. A median of the nearest observations from three different tracks improved 59 of 118 cases. The overall median dropped from 0.946 to 0.795 px. Median nearest distance was 6.75 mm. These sparse observations provide limited evidence for nearest-neighbor interpolation.

## Unused fourth views and faint observations

Select late windows with the same three contributing cameras for five consecutive frames. Exclude track IDs in the early four-view sample. Reconstruct from only those three cameras. Require the center and three surrounding frames to have a local peak with contrast at least 20 grayscale levels. There were 6,205 eligible windows. The original predictions passed in 5,910, the earlier-track 3D correction in 5,953 and the cross-recording model in 5,931. Shifted controls by eight pixels horizontally and vertically passed in 8 and 24 windows respectively. These windows overlap. The signal is concentrated in camera index 2.

For camera 2, require the nearest listed target to be more than 3 pixels away. Search within an 11×11 patch around the original prediction, independently of whether it passed the narrow peak test. Exclude saturation within 25×25 pixels, border peaks and contrast below 20. Estimate a weighted centroid around the maximum in a 9×9 patch. The original projection guides the search, so these are conditional image observations. The 5,528 samples do not represent 5,528 new particles.

| Test recording | Observations | Original | 3D from assigned | Constant from faint | 2D from faint | 3D from faint |
|---|---:|---:|---:|---:|---:|---:|
| Sequence6 | 2,975 | 0.603 | 0.852 | 0.330 | 0.322 | 0.294 |
| Sequence7 | 2,553 | 0.656 | 0.994 | 0.303 | 0.301 | 0.270 |

All models use the other recording. The faint 3D model improved 401 of 451 per-track medians against the original projection, and 264 of 451 against the faint constant offset. Most improvement came from a constant correction. Depth and other spatial terms provided an additional 0.03–0.04 px on the pooled median.

### Localization control

Remeasuring the same original camera 2 training targets with the faint centroid estimator shifted their centers by a median 0.457 and 0.464 px. On the common training subsets, test errors improved from 0.841 to 0.451 px in Sequence6 and from 0.986 to 0.696 px in Sequence7. The latter still exceeds the original 0.656 px. This implicates localization method and selection. It does not prove that the remaining bias is optical.

## 3D and temporal checks

Refit the same three measured targets plus the candidate fourth centroid with equal weights. Across 2,369 and 2,088 consecutive triples, median second-difference magnitude in µm/frame² fell from 14.03 to 12.98 and from 11.42 to 10.38. The change was nearly identical with and without the correction. Correcting the faint measurements reduced median displacement from the three-camera estimate from roughly 14 µm to 5 µm. Neither proximity nor smoothness establishes position or acceleration accuracy.

On synthetic test_STB keep matched four-camera assignments fixed. Use even truth IDs on five early frames for training and odd IDs on frames 52–64 for evaluation. With 40,962 test positions and 19,042 consecutive triples, apply a known perturbation in camera 1 with normalized coordinates (a,b,z) = X/20 mm and displacement (0.6z + 0.25ab, −0.45z + 0.15b²) pixels. This is a positive control within the quadratic model family. Truth supplies labels and the perturbation only.

| Median position error in µm | Original | 2D correction | 3D correction |
|---|---:|---:|---:|
| Unmodified detections | 2.198 | 2.201 | 2.201 |
| With known depth bias | 6.781 | 3.479 | 2.202 |

Median second-difference error with injected bias changed from 4.828 to 4.826 µm/frame². This test measures localization on fixed matches and cannot establish track recovery or superiority to OpenLPT.

## Next decision

Compare a common subpixel estimator for assigned and weak observations on an unseen recording. Match samples by image location, depth, intensity and overlap before attributing residuals to camera calibration. Compare against a constant offset and a 2D correction. Require validation with independently known positions before changing the reconstruction defaults.

## Reproduction

From the feature worktree use the compiled environment, prior pose and jet stores, and test_STB manifest and assignment cache.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../volume_trials_repeat
for stage in field transfer synthetic pixels faint centroid_control refit figure
do
  python -m "scripts.holistic.volume_$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_volume_field.py tests/unit/test_pose_iteration.py tests/unit/test_temporal_pixels.py tests/unit/test_reassign.py tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

The selected suite passed 94 tests. Original calibration, Zarr stores and GUI defaults remain unchanged.
