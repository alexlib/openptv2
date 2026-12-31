# OpenPTV3 localization and time symmetry

[Earlier field experiment](Volume-transfer.md) · [Results in CSV](scripts/holistic/localization_results/)

## Decision

Keep the existing centers for ordinary jet detections. Test robust gradient centers selectively on faint observations. Use a symmetric quadratic trajectory as a candidate when five frames are available. Keep the raw estimate for comparison. Neither a universal localization change nor an update to the camera calibration is justified.

## Where does the difference between bright and faint spots arise?

Use camera index 2 (third camera) of the February 15 jet recordings. Reuse 5,528 unsaturated spots selected by the earlier wide peak search on five-frame windows where the camera was absent from the three-view reconstruction. Here “bright” means assigned four-view detections and “faint” means recovered observations. Selection, overlap, viewing angle and position can differ between classes. Brightness alone was never randomized.

First change only the unused camera measurement. Fit separate quadratic residual fields on early assigned detections and on recovered spots in the opposite recording. Evaluate both at the same test positions. The gap is the median norm of the difference between the two predicted correction vectors. All entries are pixels.

| Test | Locator | Uncorrected median | Assigned field | Recovered field | Field gap |
|---|---|---:|---:|---:|---:|
| 6 | Original | 0.603 | 0.852 | 0.294 | 0.837 |
| 6 | Gradient | 0.331 | 0.504 | 0.288 | 0.493 |
| 7 | Original | 0.656 | 0.994 | 0.270 | 0.912 |
| 7 | Gradient | 0.380 | 0.730 | 0.258 | 0.620 |

The gap shrank by 41% and 32%. It persisted, and the assigned field still increased median residuals. Changing the evaluated measurement can move it toward the prediction even if physical accuracy stays the same. In particular, the faint search was centered on the original prediction.

## Fixed measurement control

Freeze the original recovered camera coordinate. Recompute the predicting three cameras, fitting each method's recovered field on the other sequence. In all 2,975 and 2,553 observations the median errors using original versus gradient predictors are 0.294 versus 0.291 and 0.270 versus 0.261 px. The effect is modest.

For temporal comparison restrict every method to the same five consecutive eligible observations per track. Filter the corrected pixel predictions using symmetric weights (1,2,1)/4 or (−3,12,17,12,−3)/35. The latter reproduces a quadratic exactly. Each row reports median / 90th percentile in pixels.

| Predictors | Sequence6, 1,918 windows | Sequence7, 1,761 windows |
|---|---:|---:|
| Original | 0.285 / 0.646 | 0.256 / 0.750 |
| Original + three-frame average | 0.277 / 0.598 | 0.239 / 0.741 |
| Gradient | 0.283 / 0.632 | 0.251 / 0.739 |
| Gradient + three-frame average | 0.270 / 0.585 | 0.237 / 0.723 |
| Gradient + quadratic | 0.271 / 0.597 | 0.242 / 0.722 |

Gradient plus quadratic improves the median within 88/161 and 58/109 tracks relative to original unfiltered prediction. The median paired track changes have exploratory 95% bootstrap intervals of [−0.019, +0.006] and [−0.014, +0.009] px (2,000 resamples of track IDs, seed 11). Both include zero. Overlapping windows, fragmented tracks, common calibration and method selection limit inference. The unused camera contributes to eligibility and scoring. These are conditional prediction tests.

On ordinary four-view jet positions, rotate the omitted camera, fit on frames 1–48 and score frames 53–100 excluding training track IDs. Across 1,316 and 1,187 positions, original corrected medians are 0.337 and 0.342 px, gradient 0.372 and 0.372, log interpolation 0.445 and 0.456. The latter also increases median 3D second differences from 10.0 to 21.7 and 9.1 to 20.4 µm/frame². Real acceleration is unknown. Robust rows in jet CSVs change only the four-view 3D fit, leaving the three-view validation unchanged.

## Synthetic check with known positions

Use test_STB frames 10–17 for exploration and 52–64 for the subsequent check. The latter contains 80,815 scored four-view correspondences matched within 0.03 mm using existing labels. Keep all four-view candidates for neighbor searches. With original centers the position error median / p90 is 2.201 / 10.413 µm. Robust triangulation alone gives 2.055 / 3.724. Gradient plus robust gives 0.511 / 1.520 and log interpolation plus robust gives 0.141 / 0.887. The renderer uses a Gaussian intensity profile, favorable to log interpolation.

A separate selective test trusts at least three residuals below 0.04 px. For other observations require exactly one trusted pair in adjacent frames within 0.25 mm per endpoint and 6 µm of midpoint error. Skip more than 256 combinations. Halfway blending toward the midpoint changed only 124 scored observations, with median error on those observations falling from 2.253 to 1.168 µm. The overall median was unchanged.

For the primary temporal check, take seven consecutive four-view positions linked by the conventional run. Of 8,768 windows, 8,756 have the same matched truth identity at the central three times. Retain 27 with uncertain outer identities. Filter 3D positions before computing centered first and second differences. Compare with identical differences of manifest positions. These derivatives are discrete, with time in frames. No truth links enter the filters. The separate test_oracle.csv uses truth identities to form windows as a diagnostic.

| Method on existing links | Median position µm | Median velocity µm/frame | Median acceleration µm/frame² |
|---|---:|---:|---:|
| Stored centers | 1.834 | 1.306 | 4.388 |
| Gradient + robust | 0.301 | 0.211 | 0.635 |
| Gradient + robust + quadratic | 0.252 | 0.162 | 0.279 |
| Log + robust | 0.115 | 0.085 | 0.290 |
| Log + robust + three-frame average | 0.246 | 0.063 | 0.089 |
| Log + robust + quadratic | 0.088 | 0.063 | 0.129 |

Three-frame averaging displaces the center of a curved path by one quarter of its second difference. This explains why lower derivative errors can coexist with worse localization. The quadratic passes constant acceleration, though it can still attenuate fast motion. The next test should stratify by saturation, spot asymmetry and overlap on a fresh recording, with the unused camera coordinate frozen. Compare against temporal filtering of stored centers alone.

## Methods and reproduction

Use border median subtraction, 7×7 synthetic or 13×13 jet patches, pixel centers at i+0.5, and fall back to the original center for weak contrast or offsets of at least 0.8 or 2 px respectively. Compare first harmonic phase, robust intersections of diagonal gradients, three-sample log intensity interpolation per axis, and intensity or squared-intensity centroids. Robust triangulation uses three Cauchy-weighted updates with 0.08 px synthetic and 0.6 px jet scales. No calibrated OTF or neural model is used.

Background reading includes [radial symmetry](https://www.nature.com/articles/nmeth.2071), [local gradients](https://doi.org/10.1021/acsnano.2c09787), [phasor localization](https://pubmed.ncbi.nlm.nih.gov/29604874/) and [temporal context in microscopy](https://www.biorxiv.org/content/10.1101/2025.04.05.647262v1). These experiments use independent implementations and simple temporal controls.

Use the existing Mac test_STB and jet stores, motion_trials/stb labels and volume_trials CSVs from the prior study. Use a fresh output folder for each changed locator because extracted frames are cached.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../loc_repeat
python -m scripts.holistic.localize_stb "$out" 10 17 dev
python -m scripts.holistic.localize_stb "$out" 52 64 test
for stage in tracks jet transfer predict
do
  python -m "scripts.holistic.localize_$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_localize.py tests/unit/test_volume_field.py tests/unit/test_pose_iteration.py tests/unit/test_temporal_pixels.py tests/unit/test_reassign.py tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```
