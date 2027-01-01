# Stage 16 · Identity through missing observations

[Aggregate tables](scripts/holistic/sparse_results/) · [Stage 15 protocol](Identity-gaps.md)

Keep identity jumps separate from consecutive measurement edges. The experimental histories iterator groups measured runs under a shared hypothesis without inserting positions. Compute derivatives within each run. No GUI or storage defaults changed.

## Continuity and identity

Using the Stage 15 tight bridges, count every connected chain with at least one edge, including short fragments. Counts are summed over windows. Each accepted gap reduces the count by exactly one. This is a structural change and requires separate validation.

| Cases | Runs before | Histories after | Gaps | Joined histories |
|---|---:|---:|---:|---:|
| Six synthetic windows | 72,446 | 71,495 | 951 | 950 |
| Three shorter synthetic windows | 34,837 | 34,781 | 56 | 56 |
| Four jet windows | 11,875 | 10,212 | 1,663 | 1,407 |

All 1,007 synthetic gap endpoints matched the same truth identity using one-to-one 30 µm scoring. Of 950 joined development histories, 936 matched one identity throughout, 12 contained unmatched measurements without a known conflict, and two contained multiple identities. All 56 shorter-window histories matched throughout. The endpoint test cannot certify an entire chain.

Across 16 rotated jet omissions, linear projections at 12,482 missing times matched 8,202 held-out peaks versus 40 displaced controls after reserving existing positions. These are correlated point instances. Projection support cannot verify identity or supply a 3D measurement.

## Why Stage 15 stopped

Classify each gap by the cause common to its failed times, or mixed when causes differ. Search within 1 px of the interpolated projection. The classifications depend on that prediction.

| Cause | Synthetic development | Jet |
|---|---:|---:|
| At least two nearby views but fewer than two free | 752 | 431 |
| Fit or separation check failed | 78 | 485 |
| Fewer than two nearby views | 41 | 325 |
| Existing nearby 3D point blocked reuse | 3 | 84 |
| Conflicting proposals | 8 | 0 |
| Mixed | 69 | 338 |

For 903 blocked synthetic time instances, removing only isolated-point reservations would leave at least two candidate views in 198. The remaining 705 would require touching active claims under this search rule. For jets the corresponding counts are 571 and 140 of 711. At most 176 synthetic and 394 jet gaps pass the resulting coverage test throughout. This optimistic calculation ignores competition between new proposals, newly triangulated reservations and fit quality. No targets were released.

## Controlled crossings

Generate 500 isolated pairs per setting, two three-position flanks, gaps of 1, 2 and 4 missing times, Gaussian coordinate noise of 1 or 5 µm per axis, and acceleration scales of 0 or 0.002 mm/frame². The same random draws recur across conditions. These are algorithm stress cases with known fragment boundaries.

The Stage 15 curved assignment at margin 0.15 and seed 31415 made 162 wrong endpoint links among 4,301 accepted at 5 µm noise. Margin 0.35 reduced this to 28 among 2,171. At 1 µm the original margin made zero errors among 5,546 accepted.

A second experiment assumes known competing pairs and compares both permutations. Fit the six observations by least squares with penalties on acceleration and optionally jerk. Weights 2.5 and 6.25 use the high-noise simulation scales. The cubic stress condition adds Gaussian jerk of 0.0008 mm/frame³ per axis. Rank by absolute cost difference and retain the top 350 of 500 per setting. Each cell counts wrong pair permutations among 4,200 retained instances pooled across two seeds and six gap/acceleration settings.

| Motion and noise | Midpoint cost | Quadratic fit | Cubic fit |
|---|---:|---:|---:|
| Constant acceleration, 1 µm | 0 | 0 | 5 |
| Constant acceleration, 5 µm | 125 | 34 | 38 |
| With jerk, 1 µm | 150 | 211 | 60 |
| With jerk, 5 µm | 402 | 322 | 140 |

This is a matched coverage diagnostic with simulation-informed penalties and oracle grouping. No universal fit wins. Test independent motion distributions and camera-derived uncertainty before using it on real tracks.

## Next experiment

Temporarily release only isolated-point claims near a failed bridge. Preserve all active targets and the original solution as alternatives. Require exclusive reassignment and improvement in omitted-camera support, then check synthetic switches and physical errors before adoption.

Use the Stage 15 environment and data. From the feature worktree run

```sh
mkdir -p ../sparse16
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.sparse_trial ../sparse16
python -m scripts.holistic.claim_trial ../sparse16
python -m scripts.holistic.crossing_trial ../sparse16
python -m scripts.holistic.crossing_fit ../sparse16
```

Zero-filled fields in sparse.csv apply only to their respective evaluation types. Identity labels are synthetic only and held-out counts apply only to rotated jet runs.
