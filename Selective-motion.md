# Stage 3 · Selective motion scoring and faint-camera verification

1 January 2027 · [Stage 2](Temporal-promotion.md) · [Measurements](scripts/holistic/band_results/) · [Scoring function](scripts/holistic/stream_motion.py)

## What unrestricted matching does

In the earlier 94.41% result the inputs were simulated target records based on every fifth test_STB identity in frames 78–90. All detections, including 1,500 random weak records per camera per frame, were eligible to initiate stereo. OpenPTV2 matched camera observations and triangulated 3D positions once per frame. Its bidirectional two_phase tracker linked the position clouds. No track-driven image reconstruction, optical transfer function, particle subtraction or residual-image iteration occurred. In this branch OpenPTV3 contributes the selection and record interface. The unrestricted mode bypasses selection.

The 28,323 correct links out of 30,000 possible gave 94.41% recall. Of 28,388 predicted links, 65 had an unmatched endpoint within the 0.03 mm scoring rule and zero switched between two matched identities. Precision was 99.77%. The controlled experiment uses independently scattered clutter, synthetic intensities and coordinate noise and no image segmentation. The Stage 1 image-based trial on the same time interval used the full particle population and obtained 74.63% recall. The numbers answer different questions.

## Revisiting the 49,047 unresolved links

For frames 53–98 the original 102,289 additional links were counted relative to strong seeding with weak confirmation. Of the 49,047 without original held-camera support, 25,075 occurred in 2,408 consecutive track segments in Sequence6 and 23,972 in 2,146 segments in Sequence7. At least one other link on 2,401 of those segments had standard support. A segment is not a unique physical tracer.

Keep all three-camera tracks fixed. In the omitted view alone lower the minimum peak from 55 to 49 and local contrast from 15 to 10 grayscale counts. Preserve the 1.5 px exclusive radius and require support at both endpoints in one rotation. Each link counts once. This is a diagnostic replay using the original images to generate a second record stream. Production could emit these records during detection, with their own eligibility flag.

| Outcome | Earlier frames 53–98 | Separate frames 1–46 |
|---|---:|---:|
| Extra links without standard support | 49,047 | 51,420 |
| Newly supported at lower threshold | 17,523 | 18,172 |
| Horizontal / vertical shifts of 8 px | 92 / 61 | 128 / 87 |
| Remaining unresolved | 31,524 | 33,248 |

On the earlier interval, 23,306 remaining links were reproduced by a three-camera reconstruction without finding a confirming fourth view. Another 8,218 could not be reproduced by any qualifying three-camera track. None of the newly supported links passed in two rotations at the lower threshold. The controls support a spatial association. They do not prove identity. The all-peak catalog being audited used all cameras, so neither interval measures an unbiased ghost rate.

## New selection rule

Keep strong seeds. Rank the weak records by peak intensity. Accept the first 450 directly, evaluate the next 300 by the symmetric three-frame rule from Stage 2, take up to 150 coherent candidates and fill remaining slots by brightness. Never exceed 600 weak seeds per camera per interior frame. Both end frames use strong seeds only. No additional image history is needed.

On the separate jet interval, the full and selective motion rules used equal candidate counts. The support measure is the intersection with a common all-peak catalog independently rebuilt from triples and confirmed in the omitted camera at standard thresholds. Count the same link only once across rotations. It excludes any links absent from the all-peak catalog. This comparison favors the unrestricted reference.

| Rule | Total qualifying links | Supported reference links |
|---|---:|---:|
| Strong plus confirmation | 45,348 | 39,808 |
| Brightest 600 | 85,799 | 70,338 |
| Full motion scoring | 88,506 | 72,072 |
| Selective motion scoring | 88,676 | 72,080 |
| Unrestricted | 149,656 | 94,180 |

Selective scoring changed supported counts by +85 and −77 relative to full scoring. Treat these as essentially tied. With 1,500 random distractors in the controlled stress test the 600-seed selective recall was 54.43% versus 63.53% for full scoring and 51.92% for brightness. Without injected clutter the first two achieved 63.76% and 63.82%. Bright distractors can pass without any temporal check.

## Timing

Sum wall seconds for the two 46-frame sequences, including decoding through Zarr linkage. Repeat with reversed order. All ten repeated link counts were identical. The first pass partially overlapped separate audit work. The repeat ran separately. Two passes are insufficient to resolve small timing differences. Selection time is averaged per synchronized four-camera set.

| CSV mode | First s | Repeat s | Mean s | Selection ms | Supported links/s |
|---|---:|---:|---:|---:|---:|
| strong | 6.99 | 7.20 | 7.09 | 0.01 | 5,615 |
| top | 9.47 | 8.94 | 9.21 | 0.24 | 7,638 |
| stable | 9.62 | 9.71 | 9.66 | 7.04 | 7,457 |
| band | 9.49 | 9.27 | 9.38 | 3.42 | 7,684 |
| all | 12.83 | 13.72 | 13.27 | 0.02 | 7,095 |

The next test should measure temporal consistency on a sparse sample of the automatically accepted peaks. Expand the motion check when that sample signals clutter. Separately, use the lower detection threshold only for predicted locations. For the links with no fourth-view evidence, test prediction through skipped times rather than making a fourth detection mandatory.

## Reproduction

Use the compiled detector and prior stores in the [Stage 2 setup](Temporal-promotion.md), with the original directories stereo46 and promotion46. In the feature worktree use a fresh output directory. The earlier interval audit writes a new aggregate CSV in promotion46.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../band_replay
python -m scripts.holistic.band_run "$out"
python -m scripts.holistic.band_repeat "$out"
python -m scripts.holistic.band_audit ../promotion46 old
python -m scripts.holistic.band_audit "$out" new
python -m scripts.holistic.promotion_truth "$out"
python -m pytest -q tests/unit/test_stream*.py
```
