# OpenPTV3 | Recovery of previously missing positions

[Research plan](OpenPTV3-research-plan.md) · [Previous multiview tests](Multiview-results.md)

## Decision

Use a symmetric midpoint test first. Use competing image paths on remaining detections. Keep the outputs separate because the second group still needs identity links. The results justify a tracking experiment on a new realization. They do not establish an advantage over OpenLPT.

## How many positions are new?

We froze the OpenPTV2 test_STB run_band point cloud. Each added point uses three unclaimed center detections. Greedy selection in ascending cost prevents reuse across additions. Reject candidates within 0.03 mm of the original reconstruction. During evaluation, first match the original points one-to-one to the manifest within 0.03 mm. Remove their truth assignments. Match additions jointly to the remaining truth using maximum cardinality followed by minimum distance. A missed tolerance can mean localization error as well as a ghost.

Results for 46 center frames 52–97, including all 575,000 manifest positions regardless of visibility. Each position is counted per frame. All rows below the baseline refer to additions alone.

| Method | Accepted | Correct | Unmatched | Precision |
|---|---:|---:|---:|---:|
| Original reconstruction | 479,371 | 465,348 | 14,023 | 97.07% |
| Midpoint check alone | 9,017 | 8,944 | 73 | 99.19% |
| Midpoint followed by one path per camera | 13,335 | 13,201 | 134 | 99.00% |
| Midpoint followed by up to three paths per camera | 13,735 | 13,592 | 143 | 98.96% |

The last method raises recall from 80.93% to 83.29% and combined precision from 97.07% to 97.13%. It recovers 12.40% of the 109,652 missing manifest positions. The additional 391 correct positions relative to the single-path hybrid cost nine additional unmatched points. These are net differences between sets.

## Experimental design

1. Enumerate the four three-camera subsets. Use the two lower-index cameras to triangulate a ray midpoint and take the nearest unused third detection within 3 pixels. Refine by one linearized least-squares step. The synthetic proposal spans ±24.61 mm in depth with epipolar distance below 2 pixels. The jet uses refracted rays within 0.12 mm. This restricted proposal set can miss other valid triples.
2. Score by squared RMS reprojection error plus a time term. For the midpoint method, enumerate all pairs of original 3D neighbors within 0.25 mm of the candidate on either side. Add half the squared distance to their best midpoint normalized by 0.04 mm. Tracking identities play no part in selection.
3. For the motion method, retain up to three local paths per camera across five frames, as in [the initial study](Motion-stereo-results.md). For each of up to 27 combinations, fit one 3D velocity to six projected components. Add the mean squared 2D velocity residual plus one quarter of mean squared local path score. Use the cheapest combination. Missing paths are unavailable. The one-path control uses only the first combination.
4. Development centers 2, 7, …, 47 set each cutoff by the largest prefix of at least 100 additions with 99% precision at 0.03 mm. The thresholds were 0.290077 for the midpoint, 0.152905 for one path and 0.153715 for multiple paths. For threshold selection each method uses score-ordered nearest truth with no duplicate claims. The final joint audit uses the one-to-one matcher above.
5. Apply the frozen cutoffs to centers 52, 57, …, 97 and then the remaining 36 centers. Preserve the midpoint selections. Filter separately preselected motion additions for shared detections and proximity within 0.03 mm of a midpoint selection. The first ten centers yielded 2,905 correct of 2,935 additions. The other 36 yielded 10,687 of 10,800. The latter share neighboring images with the first set. The hybrid was devised after reviewing individual methods, so these are exploratory results on one sequence.

## Where the hypothesis failed

Using three paths and requiring support from neighboring 3D positions recovered 8,774 correct points. A direct midpoint check recovered 8,944. The hybrid succeeds by admitting candidates for which reliable neighboring points are missing. For the midpoint group, both selected neighbors and the new point matched the same manifest identity at 8,567 of 9,017 positions (95.01%). This is lower than position precision. Across consecutive windows, global trajectory conflicts remain unresolved.

A separate post hoc test averaged midpoint and triangulated coordinates for the first group. The joint count rose to 13,647 of 13,735. Smoothing risks suppressing real acceleration. Keep the raw coordinates for the primary comparison.

## Real jet evidence

On each of Sequence6 and Sequence7 we searched 20 five-frame windows centered at 3, 8, …, 98. Only nine unused triples per sequence passed proposal generation. Four of nine on Sequence6 and zero on Sequence7 projected within one pixel of a detection in the omitted camera. A horizontal eight-pixel displacement gave one and zero hits. This sample is too small to show real recovery. Existing two-view assignments also consume detections. Selection of unused detections depends on the original all-camera reconstruction.

As a diagnostic, remove all four-camera references from the center reconstruction while keeping their image detections. Reconstruct from three views, rotating the omitted camera. Score exact recovery of the three reference detection indices. The ten later windows provide 14,288 reference tests, including four exclusions per reference. At a budget of half the references per frame and exclusion, geometry recovered 7,116 of 7,124 choices. Both motion methods recovered 7,123. At the full budget, geometry recovered 13,991 of 14,028 choices, single motion 12,558 of 12,582, multiple motion 12,557 of 12,582. Requiring usable motion reduces coverage. These are selected, known four-view matches, with no experimental ground truth.

## Next decisive experiment

Reopen weak two-view assignments in a copy of the jet reconstruction. Compare keeping each assignment against a competing triple and an unmatched option. Measure both lost and gained independent support, prohibit double claims and test in reverse time. On fresh synthetic data require unchanged or better identity precision, quantify switches and acceleration bias, and compare elapsed time.

## Reproduction

Use the original compiled environment and stores described in [Motion-stereo-results.md](Motion-stereo-results.md). From the feature worktree use a fresh subdirectory of the sibling motion_trials directory so the relative jet paths resolve.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
out=../motion_trials/recover_repeat
python -m scripts.holistic.motion_recovery "$out" stb jet6 jet7 hide6 hide7 extra
python -m scripts.holistic.recovery_score "$out"
python -m scripts.holistic.recovery_score "$out" extra
python -m scripts.holistic.recovery_audit "$out"
python -m scripts.holistic.recovery_union "$out"
python -m pytest -q tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

[Summary tables](scripts/holistic/recovery_results/) include thresholds, frame counts, masked reference results and the joint audit. In union.csv filter frame ≥ 52 and method multi. The full column is the primary added correct count. Local outputs in ../motion_trials/recover/points contain raw and blended additions, zero-based center detection IDs with −1 for absent views, the size of the leading midpoint group and endpoint indices for that group. The original stores remain unchanged.

Follow-up experiments are in [Reassignment-results.md](Reassignment-results.md).
