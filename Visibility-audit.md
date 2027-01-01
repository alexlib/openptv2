# Stage 22 · Where did the fourth-camera evidence go?

[Stage 21](Anchorless-motion.md) · [Counts by window and camera](scripts/holistic/visibility_results/)

**Decision.** Keep the original detection stream for proposing tracks. Test a second, weaker set of compact targets for confirmation only. The evidence supports a substantial detection threshold effect. It does not establish a ghost rate.

## Accounting for the missing hits

Rebuilt Stage 20 and the Stage 21 search with 0.45 px screening on sequences 6 and 7, starts 1 and 53, each 45 frames long. Rotate through four camera omissions. All 16 runs reproduced the published new track, point, assigned hit, zero and three-or-more hit counts. Each omission generates its own tracks. Totals are correlated track instances.

Of 24,870 new tracks, 10,245 had no assigned peak in the omitted camera. Ignoring reservations and exclusivity leaves 10,011 without a detection within 1.5 px. Thus assignment rules explain only 234. The following partition uses the original 10,245.

| Projection over the whole track | Count |
|---|---:|
| Always outside the 2304 × 1720 sensor | 3,528 |
| Crosses an edge or enters the 11 px control margin | 242 |
| Always within the common interior | 6,475 |

Outside predictions cannot be validated by that camera. They could also arise from wrong reconstructions. The 11 px margin accommodates the 8 px translations and a 7 × 7 window.

## Two ways to read the same omitted images

First measure the mean intensity in the central 3 × 3 pixels minus the median on the outer ring of a 7 × 7 square. In the stricter cohort with no peak even within 3 px and at least five usable frames, 3,510 of 5,382 tracks exceeded three gray levels on a majority of valid frames. The four translations yielded 131–152 tracks each. These diagnostic pixels never enter the reconstruction.

Then use the existing seven-row raster detector. Change minimum intensity and local contrast from 55 and 15 to 0 and 7 on the omitted image only. Compute wide centroids for both settings. Verify that nearest distances never increase. The additional records are those failing either original cutoff. Reserve weak detections for established linked segments first, then assign the nearest available weak peak per projection within 1.5 px with one winner per peak. Test each control separately against the same free pool. Require at least three hit frames, which need not be consecutive.

| Omitted camera index | Interior zero-hit tracks | Repeated weak hits | Nine-frame shift |
|---|---:|---:|---:|
| 0 | 2,252 | 1,365 | 38 |
| 1 | 1,129 | 206 | 38 |
| 2 | 2,376 | 1,618 | 11 |
| 3 | 718 | 269 | 12 |
| Total | 6,475 | 3,458 | 99 |

Sequence 6 gave 1,785/2,963 and sequence 7 gave 1,673/3,512. Four spatial shifts of 8 px gave 7–16 repeated matches each. The time shift wraps within the 45-frame window and can preserve slow particles or static artifacts. Of the 6,475, another 510 had one or two weak hits and 2,507 had none. Even among 5,343 fully interior tracks with no original detection within 3 px, 3,161 had repeated weak hits. Both diagnostics use the same images and are correlated.

## Matched comparison

Use Stage 20 tracks covering the same times, cropped to exactly the same interval. Match with replacement within each omission and window. Find the nearest reference using scaled mean image position (200 px), mean world z (6 mm), end-to-end speed (0.08 mm/frame) and log brightness (0.7 for each of the two strongest input-camera signals, ranked per frame then median over time). Reject the match if any bound is exceeded, using Euclidean image distance. Camera brightness is not cross-calibrated. Retain only pairs entirely inside the common margin. The 14,753 pairs use 7,218 distinct reference tracks across runs. References are established trajectories, not truth.

Compare proximity without reservations for both groups. This differs from the exclusive weak-only test above.

| Detector | New tracks without a hit | Established without a hit | New with ≥3 hits | Established with ≥3 hits |
|---|---:|---:|---:|---:|
| Original | 4,054 | 1,833 | 9,289 | 12,013 |
| Relaxed | 1,172 | 163 | 12,803 | 14,253 |

The miss-rate gap falls from 15.1 to 6.8 percentage points. The residual may include ghosts, static artifacts, unequal visibility and calibration errors. The relaxed detector leaves 17.4% of all interior new tracks without a hit for camera 1 versus 10.5% for camera 2. Inspect camera 1 next. No true identities were available here.

## Cost and next experiment

Across 720 images the relaxed pass yielded 3,272,768 records, including 1,467,017 additional detections. Peak load was 5,778 per frame. Storing the extra centroids as two 32-bit coordinates would average about 16.3 kB per camera frame before indexing. This is a storage estimate. The diagnostic reruns detection offline, with no end-to-end timing claim.

Next test a single-pass split retaining original targets for proposals and weak coordinates only for checking an unused camera. Require support on separated times, compare coherent decoys and stationary backgrounds, and rotate an untouched validation camera. Never use the same camera to both score and independently validate a decision. Check synthetic losses and acceleration before changing defaults.

## Reproduction

Use the Stage 21 environment with Stage 19 flux sidecars, original jet images and loc_all/peaks.so. Run in a fresh sibling directory. Only aggregates belong in git. In weak.csv, reserved is the original no-assignment cohort, zero and wide use 1.5 and 3 px proximity, and inside=True restricts to the common margin. These cohorts overlap.

```sh
mkdir ../visibility22
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.visibility_data ../visibility22 6
python -m scripts.holistic.visibility_data ../visibility22 7
python -m scripts.holistic.faint_audit ../visibility22
python -m scripts.holistic.weak_view ../visibility22
python -m scripts.holistic.visibility ../visibility22
python -m scripts.holistic.visibility_summary ../visibility22 ../visibility22/results
python -m pytest -q tests/unit/test_visibility.py
```
