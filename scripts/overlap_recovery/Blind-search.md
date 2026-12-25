# Blind continuation search on Synthetic-CompleteTest, WP1 and WP2

The strongest finding is a dependence on gap length and image displacement. Start by checking the endpoint velocities. Use the intermediate images to resolve longer, ambiguous connections. The default OpenPTV2 tracker and its stored trajectories remain unchanged.

## What the search sees

For each endpoint, compute forward-oriented velocities from the component-wise median of up to five secants outside the gap. The candidate set is the union of the six nearest starts to each forward prediction and the six nearest ends to each backward prediction. The correct partner may be missing. No identity labels enter the ranking. Match greedily in order of increasing cost, with unique starts and ends.

- Motion scores the RMS of the forward and backward 3D position errors scaled by 10% of median displacement times the interval.
- Smooth ranks the mean over usable views of the square root of the integrated squared acceleration of a cubic path, multiplied inside the square root by the interval cubed divided by 12. It penalizes disagreement between the endpoint displacement and average velocity, plus disagreement between velocities. When no view has both slopes, fall back to 1 + motion.
- Combined adds five times the mean image penalty to smooth. Each sample uses the predicted pixel minus its 7 × 7 median, divided by 100 and clipped to [0,1]. The penalty is one minus this support. Saturation limits discrimination. Missing views are skipped, with zero support if all are missing. Curved paths use cubic Hermite interpolation in each camera with a straight fallback.
- Adaptive multiplies the correction to a straight path by D² / (D² + 36) where D is that view's endpoint displacement in pixels. Six pixels is an exploratory scale, not an optical constant. The separate margin experiment penalizes ambiguous choices. These rankings are heuristic.

WP1 and WP2 provide real 5,000 fps images. The CompleteTest stores retain processed trajectories only. The reader checks that the corresponding sealed CompleteTest-lesson-full stores reference the same image directory and layout, and verifies reciprocal links and raw positions in mm against every correspondence row. All tests start from previously reconstructed fragments, which may reflect tracking lookahead. Holding pixels out of a new score cannot remove that upstream dependence.

## 1. Natural breaks at equal length

OpenPTV2 relink_trajectory_gaps runs on copies of the actual links with acceleration tolerance 0.4, bidirectional checking and uniqueness ratio 1.5. Retain all corrections across one or two missing frames. Allow a third missing frame and record its reciprocal writes directly in memory because step four exceeds the normal link-step reader. Each competing method selects as many additional links as OpenPTV2 in the same block at exactly this length. The search radius is 4.4 mm here. The initial 1.4 mm gate yielded only 308 candidates for 309 reference joins in the first block. We widened it explicitly to enable matched counts. This comparison is exploratory.

| Method | Synthetic same ID / switch / unknown | WP1 support | WP2 support |
|---|---:|---:|---:|
| OpenPTV2 | 678 / 40 / 160 | 0.8771 | 0.8749 |
| 3D motion | 686 / 31 / 161 | 0.8867 | 0.8830 |
| Smooth | 687 / 26 / 165 | 0.9021 | 0.8993 |
| Combined | 687 / 25 / 166 | 0.9004 | 0.8960 |
| Adaptive | 687 / 26 / 165 | 0.9018 | 0.8964 |

All 878 synthetic, 993 WP1 and 1,014 WP2 proposals per method had usable samples. Synthetic labels use mutual nearest 3D truth within 0.50 mm. At 0.35 mm OpenPTV2 had 552 / 32 / 294 and smooth had 559 / 18 / 301. Real support averages per-join clipped contrast from even-numbered intermediate images along the same linear interpolation for every method. Only odd images enter the image ranking. Support measures association with light, not the probability of a correct identity. The possible field in equal-span.jsonl counts all potential camera-times before withholding.

## 2. Blind search across gap lengths

Keep the same strict short repairs. Search 4–18 frame intervals (3–17 missing frames) with a bidirectional gate of 1 + 0.1 times span in mm. Add a cost of 0.12 per missing frame. Rank across lengths. Use up to four odd images to score, then check a separate even image near the centre with a common cubic path. At 300 extra proposals per block, across all three synthetic blocks:

| Method | Same / switch / unknown at 0.50 mm | Extra connected events | Extra affected particle-frames |
|---|---:|---:|---:|
| Motion | 666 / 1 / 233 | 215 | 3,137 |
| Smooth | 723 / 1 / 176 | 238 | 2,680 |
| Combined | 831 / 2 / 67 | 275 | 4,205 |
| Adaptive | 831 / 2 / 67 | 275 | 4,172 |

These gains are relative to a frozen strict repair that stops at two missing frames. For combined, 6,571 events became 6,846 out of 10,983. At 0.35 mm the same joins gave 699 / 0 / 201 and 202 additional events. Unknowns can include errors. The highest budget (600 per block) reverses some comparisons at 0.35 mm, where motion gains 440 events versus 398 for combined. There is no universal acceptance budget.

The combined model selected shorter gaps than motion alone (4.9 vs 8.0 intervals on synthetic data). Real support was 0.9932 vs 0.9386 for WP1 and 0.9928 vs 0.9380 for WP2, also at shorter spans. Bright stable tracers and shorter gaps can both inflate this comparison. Use section 1 for a fixed-length control.

## 3. Masked intervals with independently scored midpoints

Delete interior observations, links and true partner information from the candidate generator. Give it all eligible starts and ends at specified boundaries. Use four intermediate images, reserving the exact midpoint for scoring. Take 80% of the smaller endpoint population. Synthetic labels use 0.35 mm. Real agreement means rejoining a continuous stored trajectory to its original endpoint. A different endpoint is a disagreement, not a verified switch. Many observed fragments lack a continuous reference.

At 36 intervals (7.2 ms), among 4,893 synthetic proposals, motion produced 4,189 / 165 / 539, smooth 4,269 / 48 / 576 and combined 4,298 / 28 / 567. On shifted starts in the same synthetic sequence the counts were 2,074 / 85 / 282, 2,121 / 22 / 298 and 2,132 / 12 / 297 respectively. Repeated observations prevent claims of independent replication. At 6 intervals motion already had zero assigned switches and 4,492 same-ID joins versus 4,434 with combined. Do not apply the long-span setting indiscriminately.

At 36 intervals on additional experimental windows, motion vs combined yielded 3,182 vs 3,206 agreements and 15 vs 0 disagreements on WP1 (4,917 proposals per method), and 3,061 vs 3,107 agreements and 7 vs 1 disagreements on WP2 (4,769 proposals). The remaining proposals cannot be verified by that comparison. Midpoint contrast on the same cubic scoring rule increased from 0.932 to 0.953 and 0.930 to 0.951.

## 4. Experimental image check

![Midpoint prediction by displacement](Midpoint-validation.png)

Use reciprocal 2D centroid chains as reference positions. Score only continuous chains and use outer observations for the slopes. The reference pairing uses inside-gap data, so this tests interpolation conditional on visibility. In ten fresh windows per recording, at 36 intervals the adaptive median error for fast tracks fell from 0.758 to 0.424 px in WP1 and from 0.886 to 0.478 px in WP2 compared with straight paths. Over 82% of the 454 and 474 fast observations came from two windows. For slow tracks straight paths retained the lowest median error in both recordings. A neighbouring-flow estimate slightly improved short forecasts but changed few accepted identities. See natural.json and the independent controls.

## Reproduce

From the worktree root use the activated OpenPTV2 environment and set PYTHONPATH to src and the worktree. Commands print records to stdout unless an export path is supplied. Exports contain alternative rankings as [cost, frame, row, later frame, later row]. Each ranking is separate. Rows are zero-based and frames are one-based. Do not apply the entire ranked pool as trusted links.

```sh
export PYTHONPATH="$PWD/src:$PWD"
root="$HOME/Downloads/HiDImaging"
python -m pytest -q tests/unit/test_overlap_*.py
python -m scripts.overlap_recovery.natural "$root"
python -m scripts.overlap_recovery.equal_span "$root"
for data in syn wp1 wp2; do
    python -m scripts.overlap_recovery.masked "$root" "$data"
    python -m scripts.overlap_recovery.masked "$root" "$data" --extra
    python -m scripts.overlap_recovery.residual "$root" "$data"
done
python -m scripts.overlap_recovery.real_control "$root/CompleteTest"
python -m scripts.overlap_recovery.adaptive_control "$root/CompleteTest"
out=$(mktemp -d)
for start in 101 201 301; do
    python -m scripts.overlap_recovery.residual "$root" syn --first "$start" --export "$out/joins-$start.json"
done
python -m scripts.overlap_recovery.verify_export "$root" "$out"
```

Synthetic blocks begin at 101, 201 and 301. Experimental blocks begin at 101, 2101 and 4101, additional blocks at 601, 1601 and 3601. Each block spans 100 frames. The 2D controls use separate sampling schedules recorded in the scripts. All tests leave the source stores untouched.
