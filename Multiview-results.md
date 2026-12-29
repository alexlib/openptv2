# OpenPTV3 | When the extra camera misses the particle

[Research plan](OpenPTV3-research-plan.md) · [Preceding experiment](Motion-stereo-results.md)

## Question

Does the large two-camera ranking gain survive verification in the other views? Can we identify which particles benefit? This is an exploratory follow-up on the same ten test windows. No fresh sequence was used for tuning or confirmation.

## Verification with additional cameras

Use the same source detections and candidate pairs. Triangulate the midpoint of the two closest ray points. Project it into each additional camera and add the squared distance to the nearest detection capped at 2 pixels before squaring. For the jet, scale ray miss by 25 pixels/mm as a scoring convention. Both methods see the same candidate pool. Their ranking determines which candidates fit a limited budget.

| Candidates verified per anchor | Geometry | Pair motion | Pair motion plus projected velocity |
|---|---:|---:|---:|
| 3 | 19,020 | 21,976 | 21,979 |
| 5 | 21,718 | 22,860 | 22,862 |
| 10 | 23,127 | 23,596 | 23,609 |
| 20 | 23,971 | 24,064 | 24,096 |
| All | 24,079 | 24,116 | 24,173 |

Counts are correct synthetic partner choices among 25,197 labelled anchors. The original 30,000 draws include 24 with no proposals, which are absent from the replay. The other 4,779 lack a labelled partner in the candidate set. Pair identities and epipolar distances were checked against the original cache. The last column differentiates the triangulated midpoint along measured image velocities and compares projected velocity to the nearest additional detection's path, with weight 0.25 and cap 1.25 pixels/frame when usable.

At five proposals motion improved every test frame. With unrestricted search the pair-motion advantage was 95 corrections and 58 losses, including two frames with net losses. Additional velocity checks raised the net gain to 94 but also changed 152 correct geometry decisions into errors. These are independent choices per anchor. Several anchors may select the same detection.

## What happened to the 819 regressions?

Geometry alone initially ranked the labelled partner first in these cases and pair motion displaced it. The true partner moved to second in 488 cases, third in 163 and fourth or fifth in 116. Both remaining cameras together restored 748 at budget five and 785 with full search. Geometry with the same full verification restored 783 of these selected cases.

For each true pair, compare both estimated image velocities with the centered difference of the same rendered ID's projections, retaining the larger vector error. The median was 0.527 pixels/frame on regressions versus 0.068 across usable pairs. Of 34 unresolved regressions, 24 exceeded 0.5 pixels/frame. This implicates local path errors without proving an identity swap. Truth enters diagnosis only.

## Jet camera exclusions

Rebuild proposals from raw detections on Sequence6 and Sequence7, all six unordered pairs with lower-index source and both choices of supporting camera. Choose the lowest-cost pair using three cameras. Test whether the unused camera contains a detection within one pixel of the predicted point. Repeat with the prediction shifted eight pixels horizontally. Each camera is withheld in turn. Existing OpenPTV2 correspondences classify results afterwards. Calibration is shared. Repeated tests can involve the same particle.

Across all anchors, geometry and pair motion produced 18,953 and 19,427 hits in Sequence6, then 19,627 and 20,044 in Sequence7. The shifted control stayed at 89 and 45 hits respectively. All four exclusions gained in both sequences.

For source detections belonging to an existing three-view reconstruction, classify the missing camera by its role.

| Missing role | Tests across sequences | Geometry hits | Pair motion hits |
|---|---:|---:|---:|
| Additional camera used for scoring | 10,782 | 6,737 | 7,591 |
| Target camera in source pair | 12,530 | 82 | 82 |
| Withheld validation camera | 10,782 | 46 | 46 |

The first row explains 854 of 891 extra hits overall. For previously unused source detections, only 157 hits became 166. The main result is robustness when a supporting view is unreliable. It provides little evidence for additional particles. The extra projected velocity calculation added just two hits in the first row.

## Rejected shortcut and next design

Reducing the support penalty cap globally from 2 to 0.5 pixels gained only 15 hits on the missing-support subset (7,591 to 7,606). It reduced full-search synthetic pair-motion successes from 24,116 to 22,675. Reject this change. Test a second plausible local image path when the first conflicts with the other views. Keep the original cost as a baseline and charge a penalty for using an alternative. Check false matches and conflicts before accepting additional links.

## Exact stopping test

Sort proposals by their two-camera cost. Stop when the next base cost equals or exceeds the best complete score, since every added penalty is nonnegative and ties favor the earlier candidate. Tested against exhaustive decisions on every row for five scoring variants. Of 1,836,244 synthetic proposals, geometry required 453,044 additional-view evaluations and pair motion 394,768. The audit precomputes costs to verify exact agreement. These are counts of required evaluations, not runtime measurements. The bound applies to independent choices and would require revision for joint assignments.

## Reproduction

Use the environment, run stores and original pair cache in [Motion-stereo-results.md](Motion-stereo-results.md). From the worktree root with the compiled environment active, run

```bash
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
for stage in multiview multiview_summary anchor_audit velocity_audit
do
  python -m "scripts.holistic.motion_$stage" ../motion_trials stb jet6 jet7 || exit 1
done
python -m pytest -q tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

[Summary files](scripts/holistic/motion_results/) use g for geometry, m for pair motion, f for additional velocity projection, r and s for the reduced cap with geometry and pair motion respectively. The four-camera jet reference is a proxy. The withheld-view analysis includes all source anchors, including those with no pair candidates. These experiments do not measure end-to-end identity accuracy or timing.

The follow-up recovery experiment is in [Recovery-results.md](Recovery-results.md).
