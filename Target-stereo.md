# Target-only stereo and tracking

[Program](OpenPTV3-research-plan.md) · [Detector](Streaming-results.md) · [CSV measurements](scripts/holistic/stream_results/)

## Decision

The detector and strong seeds account for most of the extra links. Keep weak observations for selective queries. Investigate promoting temporally consistent weak peaks to seeds. Do not enable every weak seed by default. The all-peak result is much larger, its extra identities are unverified and its stereo cost triples. No hardware development or GUI defaults changed.

## Real data

TAU jet recordings from 15 February 2019, four cameras, frames 53–98 inclusive. All timed runs start cold in terms of track history. Read an adjacent link only inside a segment of at least five consecutive positions. Break segments at gaps. Link counts measure yield. The IDs of real particles are unknown.

| Method | Sequence6 links | Wall s | Sequence7 links | Wall s |
|---|---:|---:|---:|---:|
| OpenPTV2 conventional | 14,761 | 4.72 | 15,766 | 4.38 |
| OpenPTV2 holistic, prior run cropped | 15,986 | — | 16,411 | — |
| Strong seeds | 21,405 | — | 22,509 | — |
| Strong seeds and weak confirmation | 21,561 | 3.96 | 22,809 | 3.89 |
| All peaks | 70,327 | 6.78 | 75,276 | 8.09 |
| OpenLPT | 8,465 | 24.23 | 9,510 | 24.69 |

The holistic run has extra temporal context from outside the evaluation interval. In the confirmation run 20,577 and 19,450 links belong to segments whose bounding box diagonal exceeds 0.5 mm, versus 13,918 and 13,314 conventionally. This excludes some stationary detections but does not verify the trajectories.

OpenPTV2 main 868114e1 supplies calibrated stereo and bidirectional two_phase tracking, 0.65 mm/frame, no holistic rounds in timed runs. Conventional detection uses the experiment YAML. OpenPTV3 uses the wide centroid, minimum peak 55, contrast 15. A 90-level peak can start stereo. Approximate area from the half-contrast count, widths from rounded square root of area, brightness from area times peak contrast. For a triple, project into its unused camera. A weak record within 1.5 px may supply the missing measurement. Resolve competition by closest distance with exclusive ownership. Retain the original three-view position and give the tracker the fourth target ID. All subsequent processing operates on records. Median stereo cost including conversion for confirmation was 21.1 and 22.5 ms per synchronized set, versus 12.2 and 13.1 ms with existing conventional targets and 67.7 and 71.1 ms for all peaks. See seq6.csv and seq7.csv for isolated stages.

The wall benchmark reruns the whole pipeline with serial camera decoding, parameter load through stored links, including Zarr writes. The separate OpenLPT executable uses threshold 130, six-thread limit, nominal 100/150 fps and a seventh-degree polynomial conversion of the same calibration, maximum sampled visible projection error 0.054 px. Wall time excludes conversion and scoring. The OpenLPT volume is [−10,95] × [−25,65] × [−60,60] mm. The OpenPTV YAML has a different depth range [−25,30] mm. Detector settings, output formats and threading differ. One run per setting with method order reversed between recordings. These timings describe the tested configurations only. Confirmation needs 85–86 ms per set including storage on average, above the 10 and 6.67 ms acquisition intervals.

## Do the extra links have independent support?

Use the strong-only run before weak confirmation. Identify links absent from conventional tracking by one-to-one 3D matching within 0.1 mm at both ends, requiring a common trajectory. Restrict to strong triples missing the same camera at both ends. Count links with exclusive weak neighbors at both predicted locations in the unused camera. Replay the deterministic detector for this audit and check the assignments against saved confirmation IDs.

| Sequence | Eligible additional links | Supported | Shift x +8 px | Shift y +8 px |
|---|---:|---:|---:|---:|
| 6 | 4,343 | 3,922 | 6 | 0 |
| 7 | 3,996 | 3,429 | 2 | 0 |

This checks two spatial detections. A nearby identity switch can also pass. The result describes the eligible subset and cannot be extrapolated to all links.

For a separate comparison use fresh OpenLPT final snapshots, all four track classes. At 0.1 mm the conventional method agrees on 6,346 and 7,392 OpenLPT links. Confirmation agrees on 6,271 and 7,389. All peaks agree on 6,260 and 7,402. Shifting positions by 1 mm in x reduced overlap to zero for confirmation. At 0.05 mm confirmation agrees on 6,123 and 7,194 versus conventional 6,111 and 7,133. There is no consistent improvement in overlap. The larger yield reaches other particles, false positives, or both.

## Synthetic identity test

On test_STB frames 78–90 use the same stereo and two_phase code with v_max 0.2. Compare stored conventional detections and all log-peak records. The synthetic renderer has almost uniform amplitude, so this tests the detector change and does not validate weak promotion. One-to-one nearest feasible matching at 0.03 mm on all reconstructed positions, followed by same truth ID at both endpoints. Denominator 150,000 consecutive identity pairs from the manifest. Only predicted segments with at least five consecutive observations qualify.

| Method | Correct / predicted links | Recall | Precision |
|---|---:|---:|---:|
| Conventional | 95,862 / 96,853 | 63.91% | 98.98% |
| Stream | 111,948 / 112,129 | 74.63% | 99.84% |

The denser synthetic reconstruction cost more. Median stereo stage rose from 856 to 937 ms per frame and mean tracking from 228 to 330 ms. Stream stage timing also includes target conversion. This short trial is distinct from earlier full-sequence holistic scores.

## Reproduce

Use the environment and inputs in Streaming-results.md. Run from the feature worktree with fresh output directories. The scripts expect the shared library at ../loc_all/peaks.so. The OpenLPT executable path below is local to this Mac.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
mkdir -p ../loc_all
clang -std=c11 -O3 -Wall -Wextra -Werror -shared -fPIC scripts/holistic/stream_peaks.c -o ../loc_all/peaks.so
out=../stereo_repeat
python -m scripts.holistic.stream_replay "$out" 98
python -m scripts.holistic.stream_lpt "$out" /tmp/openptv3-stb/build/OpenLPT
python -m scripts.holistic.stream_overlap "$out"
python -m scripts.holistic.stream_wall "$out"
python -m scripts.holistic.stream_support "$out"
python -m scripts.holistic.stream_truth ../stb_repeat
python -m pytest -q tests/unit/test_stream*.py
```
