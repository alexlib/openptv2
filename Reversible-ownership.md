# Stage 17 · Reassigning detections from isolated 3D points

[Aggregate tables](scripts/holistic/release_results/) · [Stage 16 audit](Sparse-identity.md) · [Stage 15 baseline](Identity-gaps.md)

**Decision.** Keep replacement as an experimental option. It recovered correct links without sacrificing matched points on these synthetic windows. The real-data evidence supports the new configuration in aggregate but cannot validate each displaced point.

## Design

Begin with the tight Stage 15 reconstruction. Carry the actual target indices for newly triangulated positions. Retry gaps whose only unresolved cause is ownership, allowing already feasible intermediate times. Stage 16 estimated optimistic coverage for 176 of 752 such gaps in development and 394 of 431 in the full jet windows. These were upper bounds, not lists of accepted candidates.

Work on copies. Protect every point incident on an existing link, including short chains. Reserve isolated points within 0.05 R of a predicted gap sample. Search unused or provisionally released targets within 1 px. Require a complete measured gap, exclusive claims and the Stage 15 fit tolerance of 0.025 R (10 µm synthetic, 32.5 µm jet). Reject proposals dividing one original point across multiple chains.

1. **Free** retries with the same ownership.
2. **Retain** permits release from isolated points with at least three views only if every affected point can be refit from at least two remaining rays. Require a displacement below 0.025 R and reprojection residuals below 1 px per remaining view.
3. **Replace** also considers two-view isolated points. Refit where possible and remove affected isolated points that cannot pass the refit rule. Remap existing graph indices. Preserve the input so the caller can discard the entire result.

No image access, ground truth, or omitted camera enters these decisions.

## Synthetic tests

| Six development windows | Completed gaps | Correct links | Switches | Unmatched links |
|---|---:|---:|---:|---:|
| Free | 0 | 820,204 | 111 | 1,524 |
| Retain | 6 | 820,228 | 111 | 1,524 |
| Replace | 108 | 820,647 | 111 | 1,524 |

The replacement result is 91.183% recall over 900,000 eligible links and 99.801% precision. It created 111 positions, refit six and removed 105. The three shorter blocks from the same sequence added five bridges, taking correct links from 203,171 to 203,211 with 38 switches and 360 unmatched links unchanged. Newly qualifying short chains contribute to scored link gains.

Across all nine blocks the 110 removed isolated points had no one-to-one truth match within 30 µm. There were 116 newly matched point instances, zero lost matches and zero lost correct links. An unmatched point can be a duplicate or poorly localized. This result alone cannot establish a ghost rate.

On 329 correctly identified development triples touching a new edge, second-difference gain was 1.017. On just 15 shorter-block triples it was 1.252. No error exceeded 30 µm in either group. Acceleration fidelity needs a larger independent sample.

## Jet sequences 6 and 7

| Four full-camera windows | Completed gaps | Positions added | Refit | Removed | Scored links |
|---|---:|---:|---:|---:|---:|
| Free | 0 | 0 | 0 | 0 | 320,540 |
| Retain | 30 | 38 | 30 | 0 | 320,617 |
| Replace | 313 | 433 | 41 | 324 | 321,454 |

For each of 16 rotating camera omissions, reserve held-out peaks near unchanged points. Match old affected points and new affected points separately against the same remaining peaks within 1.5 px. Old includes removed and pre-refit points. New includes additions and refits. The shifted control moves the new projections by 8 px horizontally.

| Omitted camera | Old hits | New hits | Shifted hits |
|---|---:|---:|---:|
| 1 | 44 | 305 | 0 |
| 2 | 35 | 217 | 4 |
| 3 | 30 | 268 | 0 |
| 4 | 54 | 317 | 3 |
| Total | 163 / 1,227 | 1,107 / 1,609 | 7 / 1,609 |

All 16 comparisons improved by at least 38 hits. These instances are correlated and counts differ between configurations. This is an independent location check, not a direct identity or false-positive measurement. Some old positions have support. Next, examine which old hits disappear entirely and test a veto using only available camera evidence. Keep the omitted camera for evaluation.

## Verification and cost

The second replay reproduced all replacement metrics across 29 cases. Reversing the reassignment pass preserved accepted gap pairs, removed and refit index sets, and new edges by position and target tuple. Mean reassignment time was 217 ms per 13-frame synthetic window and 135 ms per 45-frame full jet window. Timing includes copying and remapping, excludes upstream tracking and scoring, and comes from single runs. End-to-end speed remains unverified.

Use the Stage 16 environment and data. From the feature worktree run

```sh
mkdir -p ../release17
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.release_trial ../release17
python -m scripts.holistic.release_trial ../release17 verify
python -m pytest -q tests/unit/test_release.py
```
