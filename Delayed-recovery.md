# Stage 8 · Two views can be enough between measured track fragments

1 January 2027 · [Measurements](scripts/holistic/delay_results/) · [Stage 7](Flank-evidence.md)

**Decision.** Keep four-interval recovery as an experimental pass after the symmetric tracker. Its gain comes from reconnecting fragments. It leaves existing switches in place. Keep derivative estimates separate from measured coordinates. No change to production or GUI defaults.

## What waiting alone can resolve

Extend each of the three original test_STB windows by six frames on both sides using the same detector and full stereo. For each of 57 switched bridges, ask whether the two true particles both have distinct one-to-one 3D matches within 0.03 mm in a single frame before the left endpoint and again in a single frame after the right endpoint. Search outward up to the stated horizon.

| Horizon, frames | Before | After | Either side | Both sides |
|---|---:|---:|---:|---:|
| 2 | 12 | 10 | 16 | 6 |
| 4 | 16 | 15 | 23 | 8 |
| 6 | 20 | 17 | 29 | 8 |

This is a retrospective reconstruction test. It does not measure optical separability. A strategy requiring two separate reconstructed particles on both sides would reach only eight cases in six frames.

## Use the delay to constrain triangulation

[Implementation](scripts/holistic/delay_bridge.py) takes Stage 6 adjacent links, measured coordinates, camera calibration, compact targets and their current owners. Require a terminal pair of intervals ending at t and another pair starting at t+4. This uses nine frames of target-derived information. Stage 6 underneath still runs in batch.

1. Compare the displacement per two intervals across the gap to each neighboring two-interval displacement. Both differences must be below 0.2R and the displacement below R. R is 0.4 mm on test_STB and 1.3 mm on the jet. Abstain when either end has competing partners.
2. Linearly predict three intermediate locations. In each camera, seek the nearest free detection within 1.5 px. Reserve all existing anchor detections and all assigned intermediate detections. Discard claims shared between proposals.
3. Require at least two views at **each** intervening time. Intersect measured rays independently. Require every fit to lie within 0.08R of its prediction. The predictions are never inserted as measurements.
4. Append all three positions and four links together or abstain. Reverse-order checks required the same endpoint and target tuples in every replay. The stored target IDs accompany each accepted gap. This research pass does not persist a modified Zarr store.

## Results on four 13-frame synthetic windows

Runtime frames 13–25, 39–51, 59–71 and 78–90. The 59–71 window was reconstructed separately after initial development. Each contributes 150,000 possible adjacent links. Count segments of at least five consecutive measured observations and assign identities per frame by one-to-one matching within 0.03 mm.

| Method | Correct links | Recall | Precision | Switches | Unmatched |
|---|---:|---:|---:|---:|---:|
| Stage 6 | 507,526 | 84.588% | 99.796% | 86 | 954 |
| Recovery requiring three views | 509,674 | 84.946% | 99.792% | 86 | 978 |
| Recovery allowing two views | 523,832 | 87.305% | 99.789% | 88 | 1,020 |

Of 3,385 unique proposals, 2,953 were accepted. The endpoints matched the same true identity in 2,948 cases, five had unknown endpoints and none had two different matched endpoint identities. The adjacent-link metric still registered two additional switches. The net gain of 16,306 correct links includes short fragments that crossed the five-observation cutoff. Only 11,812 links were directly inserted. Four passes took 0.209 s total on stored data. Timing excludes the underlying tracker, detection, stereo, output and scoring. The CSV repeats one pass time across its three scoring variants.

On frames 59–71, correct links rose from 127,489 to 131,465 with 26 switches in both. The OpenPTV2 baseline had 96,466 correct links there under its own pipeline. The paired Stage 6 comparison isolates this change. In a separate ablation, filling just one missing frame yielded 881 extra correct links across all windows and four extra switches. Do not combine these passes without resolving overlapping claims.

## Jet data

| Sequence | Frames | Stage 6 links | Recovered catalog | Joins |
|---|---|---:|---:|---:|
| 6 | 1–45 | 71,894 | 74,006 | 432 |
| 7 | 1–45 | 74,800 | 76,510 | 357 |
| 6 | 53–97 | 68,944 | 71,042 | 432 |
| 7 | 53–97 | 73,624 | 75,252 | 345 |

Segment count decreased from 11,951 to 11,027, with 7,548 additional adjacent links. Four recovery passes took 0.180 s combined in a single replay. No end-to-end OpenLPT speed comparison was made.

Separately exclude each camera before reconstruction and tracking on frames 1–45. Project recovered centers into the unused camera. First reserve peaks matched to existing points within 1.5 px. Require exclusive support in at least two of three intervening frames. There were 3,632 successes in 4,444 joins versus four after shifting the predictions horizontally by eight pixels. Without prior reservation the counts were 3,656 and ten. Folds can repeat physical events. This is supporting evidence for the method, not a truth or ghost rate for the four-camera catalog.

## Acceleration caveat

For gaps whose outer endpoints match the same identity, median inserted position errors were 0.65–0.71 µm. The 99th percentiles were 22.5–26.3 µm. Direct second differences at inserted centers gave RMS acceleration 6.06–7.49 times truth despite near-unit regression gains. A separate nine-point quadratic fit with five robust reweighting iterations reduced the RMS ratio to 0.946–0.977 and gave gains 0.908–0.942. Relative vector RMSE remained 26–28%. This estimates one average acceleration across the gap. It attenuates real variation and has not been validated for turbulence spectra. Keep the original measurements and identification of recovered points.

## Replay

From the feature worktree with the compiled environment and Stage 7 inputs. The data creation commands need fresh destinations. The separation audit uses the local per-bridge Stage 7 tables and the original test_STB dataset.

```sh
mkdir -p ../delay8
python -m scripts.holistic.delay_data ../delay8
python -m scripts.holistic.delay_oracle ../delay8
python -c 'from pathlib import Path; from scripts.holistic.stream_truth import run; run(Path("../delay8_stb"),list(range(59,72)))'
python -m scripts.holistic.delay_trial ../delay8
python -m scripts.holistic.delay_physics ../delay8
```

**Next test.** Estimate per-observation uncertainty from the camera ray geometry and reprojection residuals. Check the predicted errors against truth and held-out cameras, including points with apparently precise but biased intersections. Compare uncertainty-weighted acceleration with the nine-point result at matched temporal resolution.
