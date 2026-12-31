# Five-frame joint localization

[Prior experiments](Localization-results.md) · [CSV tables](scripts/holistic/joint_results/)

## What changed

For each linked window, solve for the three components each of position, velocity and acceleration. The 3D curve at offset t is p + vt + at²/2. Linearize the refractive projection once per observed position. Start with a least-squares quadratic through the triangulated positions. Update all nine coefficients together for five iterations using weighted reprojection residuals. No calibrated OTF, new associations or calibration changes enter the fit.

Compare three approaches on identical windows.

- **quad** fits the quadratic in 3D alone.
- **joint** downweights each camera observation by 1/(1 + squared pixel residual / scale²). The scales are 0.08 px on STB and 0.6 px on the jet.
- **relative** subtracts the componentwise five-frame median residual of each camera before calculating its weight. The fit still uses the original residual. A stable camera offset retains influence, so this does not remove calibration bias. It tests whether abrupt disagreement better identifies outliers.

The exploratory mix averages contributions of two measured center candidates per view, gradient and log for synthetic data, original and gradient for real data. It does not infer a discrete identity.

## Synthetic results

Reuse the [existing conventional links and matching protocol](Localization-results.md). Score central differences of three successive fitted centers against the same differences of manifest positions. These require seven consecutive four-view positions. Truth is used for scoring only. The two blocks come from the same synthetic movie. Log interpolation benefits from the Gaussian renderer.

| Frames | Log method | Median x / p99 | Median v / p99 | Median a / p99 | Top decile acceleration gain |
|---|---|---:|---:|---:|---:|
| 52–64, 8756 windows | quad | 0.0878 / 1.064 | 0.0630 / 0.694 | 0.1292 / 1.252 | 1.0080 |
| | joint | 0.0859 / 0.565 | 0.0612 / 0.375 | 0.1236 / 0.664 | 0.9976 |
| 78–90, 8673 windows | quad | 0.0887 / 0.981 | 0.0633 / 0.650 | 0.1299 / 1.191 | 0.9961 |
| | joint | 0.0865 / 0.550 | 0.0610 / 0.381 | 0.1243 / 0.679 | 0.9973 |

Errors are Euclidean norms in µm, µm/frame and µm/frame². Gain divides the sum of predicted and true acceleration dot products by the sum of squared true magnitudes within the highest decile of true acceleration. Near-unit gain can hide errors in individual events. Relative weighting lost some tail protection on synthetic data, especially for gradient centers. The original stored-center quad omits robust triangulation, so comparisons for that row combine two effects. Gradient and log use robust initial triangulation in both arms.

## Real jet control

Hold the original measurement fixed and rotate the omitted camera through all four views. Train a spatial quadratic residual field on frames 1–48 and use different track IDs from frames 53–100. Apply the same correction evaluated at the initial center to all three estimators for a given locator. Windows overlap. The original matching used all cameras, so this is conditional agreement. The unit of comparison below is the mean of four camera-specific quantiles, in pixels, using stored centers.

| Sequence | Windows / IDs | quad median / p90 | joint median / p90 | relative median / p90 |
|---|---:|---:|---:|---:|
| 6 | 632 / 42 | 0.2983 / 0.790 | 0.3018 / 1.296 | 0.2905 / 0.794 |
| 7 | 461 / 39 | 0.2907 / 0.770 | 0.2991 / 1.309 | 0.2894 / 0.767 |

Absolute weighting increased p90 sharply. A persistent residual may cause a useful camera to lose influence across the window. Relative weighting improved 7/8 medians but only 4/8 p90 values. The effect is too small and inconsistent to justify changing defaults. Reversing every rotated window reproduced position and acceleration and reversed velocity within 1e-9 in native units, conditional on the same inputs.

For the separately selected faint third-camera observations, use a correction fitted on the other recording. With gradient centers, quad to relative reduced median error from 0.2707 to 0.2670 px and 0.2414 to 0.2397 px. Track-level medians improved on 100/161 and 61/109 IDs. The second recording's paired bootstrap interval includes zero. The relative approach was developed after seeing these recordings. All real results are exploratory.

## Decision and next falsification

Keep the feature experimental. Test whether the failed windows have persistent per-camera biases and a poorly constrained depth direction after weighting. Compare the smallest eigenvalue of the normalized weighted information matrix and projection errors on a fresh recording. Test a fallback to the original quadratic when geometry deteriorates, with the threshold fixed on development data. Avoid tuning on the omitted measurement. No tracking recall or OpenLPT speed comparison follows from these fixed-link tests.

## Reproduction

Use the prior [localization setup](Localization-results.md) with existing jet stores, volume_trials and motion_trials/stb assignments. From the feature worktree use a fresh output directory.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../joint_repeat
for start in 52 78
do
  python -m scripts.holistic.localize_stb "$out" "$start" "$((start+12))" "test$start" || exit 1
  python -m scripts.holistic.joint_bench "$out" "$start" || exit 1
done
python -m scripts.holistic.joint_bench "$out" jet
python -m scripts.holistic.joint_rotate "$out"
python -m pytest -q tests/unit/test_joint_center.py tests/unit/test_localize.py tests/unit/test_volume_field.py tests/unit/test_pose_iteration.py tests/unit/test_temporal_pixels.py tests/unit/test_reassign.py tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```
