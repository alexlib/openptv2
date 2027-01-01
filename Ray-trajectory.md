# Stage 9 · Fit recovered trajectories to camera observations

[Aggregates](scripts/holistic/ray_results/) · [Stage 8 report](Delayed-recovery.md) · [Estimator](scripts/holistic/ray_fit.py)

**Decision.** Carry the fast camera fit into the next tracking experiment. Keep measured coordinates, fitted coordinates and uncertainty separate. Keep defaults unchanged. All comparisons use fixed Stage 8 assignments. They test localization and derivatives only.

## Program review

| Research objective | Evidence and remaining work |
|---|---|
| Recover trajectories at matched precision | Stage 8 added 16,306 correct links over four windows with two extra switches. Precision fell 0.007 percentage points. Re-score under a common error budget before claiming matched precision. |
| Use motion and geometry together | Stage 9 implements the program's local robust projection fit using target coordinates. It uses the nine frames already available around recovered gaps. Test a five-frame alternative to shorten lookahead. |
| Distinguish calibration and motion | A bounded per-camera residual correction improved jet holdouts. Persistent residuals can also come from blended detections. No calibration files changed. |
| Check scientific fidelity | Stage 9 measures acceleration error, gain and the top decile. Spectra, intermittency, velocity statistics and survival through overlap remain open. |
| Resolve competing identities | A better fit cannot change a frozen association. Next, use outside observations to predict the disputed center without fitting it first. |
| Streaming and timing | Compact targets only. No image history or optical transfer function. The underlying tracker is still batch. A bounded online tracker, GUI plugin and matched end-to-end OpenLPT timing remain outstanding. |

## Experiment

Use test_STB frames 0–12, 13–25, 26–38, 39–51, 59–71 and 78–90. Keep only gaps with both outer anchors matched to the same truth ID within 0.03 mm. This yields 4,396 paths and 13,188 intervening positions. Truth selects the evaluation cohort only. The two added windows reuse the same simulation and can share physical particles. Frames 0–12 were first scored after specifying the bounded correction. The subsequent speed variant is exploratory.

Use the existing refractive projection and a central difference of 0.001 mm for the Jacobian J at each measured point. Approximate the position covariance by inverse summed JᵀJ scaled by the larger of squared pixel floor and squared residual sum divided by 2 times camera count minus 3. The assumed floors are 0.05 px for test_STB and 0.4 px for the jet. These are model settings, not measured sensor noise. Treat the square root of the trace as a risk score. Near-singular geometries need explicit rejection before deployment. Current code uses normal equations and requires full rank.

The fast variant uses these steps.

1. Center time at the gap midpoint and scale the nine samples to [−1,1]. Linearize projections locally. Each available camera contributes its own two coordinates. Missing observations have zero weight.
2. Estimate a constant residual per camera over the window. Clip each component to ±2 pixel floors before summing and divide by the number of observations plus two. Subtract this offset locally. The extra two shrink the estimate toward zero.
3. Fit quadratic and cubic paths using per-view residual weights. Initialize from bounded-corrected measurement residuals at scale twice the floor. Perform two reweightings at 1.5 times the floor. Both use weights 1/(1 + squared scaled error).
4. Sum squared projected differences between the two paths at observed times and views to obtain P. Give the cubic path weight P/(P + 6 times the squared pixel floor). This heuristic favors constant acceleration when the extra motion is small. Differentiate the blend at each recovered time. No positions or identities in the source stores are overwritten.

## Results

Means over six windows, giving each window equal weight. Relative vector error is the norm of the difference divided by the truth norm. Truth acceleration is the second difference in mm/frame². All fits have the same nine-sample support, although their frequency responses can differ. Top decile uses true acceleration magnitude per window. Position columns average each window's quantiles.

| Method | Relative error | Top decile error | Median µm | P99 µm |
|---|---:|---:|---:|---:|
| Stage 8 robust 3D quadratic | 27.10% | 23.88% | 0.536 | 5.805 |
| Robust 3D cubic | 32.35% | 16.76% | 0.528 | 7.378 |
| Geometry weighting alone | 36.46% | 25.68% | 1.541 | 9.563 |
| Geometry and residual scale | 25.37% | 24.31% | 0.723 | 4.424 |
| Robust camera quadratic | 21.92% | 23.29% | 0.415 | 2.760 |
| Robust camera cubic | 16.92% | 12.79% | 0.390 | 2.164 |
| Bounded blend | 16.88% | 13.57% | 0.574 | 2.865 |
| Fast bounded blend | 17.17% | 13.74% | 0.580 | 3.160 |

Fast fit improved relative error in every window. Its mean acceleration gain was 0.945 and RMS ratio 0.959. High-acceleration gain was 0.931, so attenuation remains. Mean fitting times per synthetic window were 2.61 ms for Stage 8, 29.50 ms for the full blend and 14.94 ms for fast. These are single-run batch measurements including Jacobian preparation where applicable, excluding extraction, tracking, covariance diagnostics and scoring. Full and fast blends passed a simultaneous reversal of time and camera order to 1e−9 on every batch. Unit tests check each permutation separately.

### Rotated jet holdouts

Sequences 6 and 7, frames 1–45 and 53–97. Omit each camera before stereo, tracking and fitting. Reserve its detections for original points first. Count exclusive nearest hits within 1.5 px, tight hits within 0.5 px among those assignments and joins with at least two hits. Each method receives 26,286 point tests over 8,762 gap instances. Camera folds can repeat events.

| Method | Tight hits | Hits | Supported joins |
|---|---:|---:|---:|
| Measured | 9,633 | 21,122 | 7,166 |
| Stage 8 robust fit | 11,058 | 21,820 | 7,324 |
| Linear camera fit | 11,458 | 21,896 | 7,348 |
| Cubic camera fit | 10,948 | 21,714 | 7,285 |
| Fast blend | 11,358 | 21,894 | 7,352 |

The later windows alone gained 175 tight hits and 11 supported joins over Stage 8. The linear fit wins on tight hits but forces zero acceleration. Holdout proximity alone cannot select a physically faithful derivative. Jet identities and acceleration remain unknown.

### Risk and selection

The highest within-window risk quartile contained 901 of 956 measured errors above 10 µm. The lowest contained none. On the jet the corresponding tight-hit counts were 1,718 and 3,106 out of 6,578 each. These are rankings, not calibrated probabilities.

For a separate empirical calibration, divide each path's maximum fitted error over three intervening times by its maximum modeled risk at those times. The 95th percentile of this ratio on the four original blocks was 0.416 for fast. This multiplier covered 95.3% of 1,448 paths in frames 0–12 and 26–38. This describes one simulation and selected matched endpoints. It does not transfer automatically to real data. Using a training threshold on maximum nine-frame risk to fit just the riskiest quarter gave 23.60% pooled error versus 27.33% for Stage 8 and 16.82% fitting all recovered gaps. The selection table's jet columns partition whole-catalog hit differences and do not re-match a hybrid catalog.

## Reproduce

Activate the compiled environment from the feature worktree. Requires Stage 8 data, stereo46 and promotion46 blind stores. The first two calls require fresh output directories. Skip those calls if already created.

```sh
mkdir -p ../ray9
python -c 'from pathlib import Path; from scripts.holistic.stream_truth import run; run(Path("../ray9_stb"),list(range(26,39)))'
python -c 'from pathlib import Path; from scripts.holistic.stream_truth import run; run(Path("../ray9test_stb"),list(range(13)))'
python -m scripts.holistic.ray_cache ../ray9
python -m scripts.holistic.ray_trial ../ray9
python -m scripts.holistic.ray_select ../ray9
```

In results.csv the subset named fast means the highest acceleration decile. The method named fast denotes the two-reweighting blend. The raw covariance scale is computed before fitting. Per-path arrays remain local.
