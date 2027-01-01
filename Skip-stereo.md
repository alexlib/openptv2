# Stage 4 · Can alternate frames verify a link and reduce stereo work?

1 January 2027 · [Measured tables](scripts/holistic/skip_results/) · [Prior selective experiment](Selective-motion.md)

## Audit of the 149,656 links

The two recordings contain 6,041 segments with at least five consecutive observations. Every adjacent pair in these segments contributes one link. The count alone says nothing about identity. The unrestricted run triangulated all peaks separately at each frame before tracking, so its raw 3D clouds can be split into odd and even sets without using neighboring frames.

Run a bidirectional 3D tracker separately on odd and even frames, with a 1.3 mm step bound and no gaps. For each link spanning two original frame intervals, project the 3D midpoint into the excluded time. Require exclusive targets within 1.5 px in at least three cameras. Across both recordings 149,453 of 161,005 predictions passed. An 8 px horizontal shift passed six times. These counts precede comparison with the original segments.

For each original link, test each endpoint with neighbors on both sides when available. Require the same bounding 3D points to be linked by the half-rate tracker and the predicted targets to be the same original target IDs in at least three cameras. Count a link once if either endpoint passes. A stricter check at both endpoints passed for 133,243 of 137,574 eligible interior links.

| Subset | Links | At least one endpoint passes | Step change above 0.12 mm/frame |
|---|---:|---:|---:|
| All | 149,656 | 146,973 | 1,716 |
| Also matched to selective tracks | 86,648 | 86,134 | 620 |
| Outside selective matches | 63,008 | 60,839 | 1,096 |
| No prior camera support even at low threshold | 37,048 | 34,439 | 1,303 |

The original full-rate links selected the tested population. A time-consistent reflection, coherent false intersection or smooth identity exchange may pass. The 2,609 links on 521 segments lacking both camera and time support merit review. They include 74 of the 162 links whose adjacent velocity increments exceed 0.25 mm/frame. Neither threshold is a physical limit. A sharp fluid acceleration or noisy coordinate can trigger the same flag. The 2,609 count is neither a lower nor an upper bound on ghosts.

## Identity stress test

On links with two observations on each side, compare the step across the boundary with both adjacent steps. Use the larger vector discrepancy. For tracks within 1.3 mm at the left boundary, flag an exchange only if both current discrepancies exceed 0.12 mm/frame and both exchanged discrepancies fall below 0.06. There was one such pair in the unrestricted tracks and the same count in the selective run. In a counterfactual control, exchange each eligible pair separately where both altered steps are at most 0.65 mm. The rule would catch 954 of 1,172 such exchanges. It misses subtle swaps, cannot detect all single-track jumps, and does not estimate the actual switch rate.

## Alternating stereo

Retain every frame's compact target records. Reconstruct unrestricted stereo on 23 of 45 frames, track those anchors bidirectionally and locally triangulate the intervening points from three or four exclusive detections. The midpoint is a search prediction only. Intersect measured rays by least squares. Missing support drops the proposed bridge. A successful bridge contributes two links. Current implementation uses batch tracking with no raw image history. It cannot discover tracks confined to the intervening frames. It has no production latency guarantee.

| Jet frames 1–45 | Full stereo, s | Alternating, s | Full links | Alternating links |
|---|---:|---:|---:|---:|
| Sequence6 | 5.29 | 3.62 | 76,001 | 71,732 |
| Sequence7 | 5.05 | 3.97 | 78,454 | 74,678 |

Both use the same 3D-only two-phase tracker with a 0.65 mm per original interval search bound. Includes TIFF reads and Zarr outputs. Combined time fell 26.6% with 94.8% of the link count, one timed run per case. These counts differ from the earlier 46-frame runs with projected tracking and quality gates. Compared separately to that earlier catalog, 91,722 of 92,150 standard camera-supported links in frames 1–45 were matched at 0.1 mm at both ends. Starting instead at frame 2 recovered 91,755 of 92,203 in frames 2–46. This measures agreement under the chosen tolerance.

## Synthetic verification

Original test_STB TIFFs, 150,000 possible adjacent links per 13-frame interval. One-to-one match within 0.03 mm, same truth identity at both ends, predicted segments of at least five consecutive positions. TIFF read through linking, excluding output persistence and scoring. Use 0.2 mm per original interval. Wall time results are exploratory single runs in reversed order.

| Frames | Stereo | Recall | Precision | Different matched IDs | Unmatched endpoint | Seconds |
|---|---|---:|---:|---:|---:|---:|
| 52–64 | Full | 84.00% | 99.80% | 34 | 220 | 10.53 |
| 52–64 | Alternating | 83.93% | 99.83% | 13 | 198 | 5.84 |
| 78–90 | Full | 84.25% | 99.77% | 32 | 254 | 10.85 |
| 78–90 | Alternating | 84.03% | 99.80% | 26 | 229 | 5.98 |

The matched controls isolate a speed improvement, with a small recall cost. The gain over the earlier 74.63% unrestricted image trial came mainly from tracker settings. On identical stored positions for frames 78–90, changing only the distance cost left recall unchanged. Changing only the gap limit gave 76.20%. Removing confirmation gave 75.95%. Disabling seed and young-track quality gates gave 84.24%, with 25 identity switches and 223 unmatched links versus 16 and 165 initially. Do not remove the gates globally based on this synthetic test. A better test would allow provisional seeds until the intervening frame can validate them, then use full stereo locally for rejected bridges.

## Repeat

Use the [Stage 3 setup](Selective-motion.md) with band46 and stereo_stb stores present. The skip audit writes derived CSVs in band46. Use a new output folder for the tracking runs.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../skip_repeat
python -m scripts.holistic.skip_audit ../band46
python -m scripts.holistic.skip_swap ../band46
python -m scripts.holistic.skip_track "$out"
for test in summary truth control ablate pair
do
  python -m "scripts.holistic.skip_$test" "$out" || exit 1
done
python -m pytest -q tests/unit/test_skip.py
```
