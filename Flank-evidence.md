# Stage 7 · Why symmetric tracking still switches identities

1 January 2027 · [Aggregate measurements](scripts/holistic/flank_results/) · [Stage 6](Time-symmetry.md)

**Decision.** Use flanking motion for diagnostics only. Rejecting bridges on this evidence would sacrifice correct trajectories. The priority is to represent temporary loss of separate camera detections while preserving multiple identity hypotheses.

## Test a smooth acceleration explanation

Each bridge joins anchors two frames apart. Compare its displacement with the preceding and following anchor displacements when available. Exactly 21 of the 42 shared switches in Stage 6 had only one flank. Use the smaller discrepancy if both exist. Flag above 10% of the anchor search radius (0.4 mm synthetic, 1.3 mm jet). For constant acceleration, the midpoint predicted from three equally spaced anchors equals the bounding midpoint minus one eighth of the anchor second difference. Require the Stage 6 center to differ from each available prediction by more than 2.5% of the radius for the center flag. The center includes selective refinement. The accepted track determines the flanks, so this is a conditional audit.

| Windows and rule | Flagged switches | Correct pairs flagged | Of those, top acceleration decile | Unknown |
|---|---:|---:|---:|---:|
| 13–25 and 78–90, flank | 30/44 | 556 | 366 | 180 |
| Same, plus center | 22/44 | 158 | 39 | 157 |
| 39–51, flank | 7/13 | 317 | 239 | 84 |
| 39–51, plus center | 5/13 | 70 | 20 | 78 |

The separate 39–51 window used the same thresholds. Among its 13 switches, 12 also occurred in both original directions. The center rule caught four of those 12. Median displacement of eight neighboring bridges at each end added little discrimination. No flagged flank extrapolation had an alternative anchor within 5% of the radius. The jet center rule flagged 51 of 35,947 and 45 of 37,400 bridges in Sequences 6 and 7, frames 1–45. Those flags have no truth labels.

## Where is the correct continuation?

For each switch A → B, look for A at the later time and B at the earlier time using one-to-one truth matching within 0.03 mm. Both counterpart anchors were absent for 53 switches, one was absent for four. These are 110 missing endpoint instances across 57 switches. Absence includes localization error outside the matching tolerance.

Project the two true positions into each camera. For each missing endpoint, at least three cameras have a peak within 1.5 px. Only nine have three free peaks. In 104 cases the selected partner already owns at least one nearest peak. Test all feasible allocations of nearby targets to the two particles, requiring three different cameras per particle with exclusive use of each peak.

| Capacity at known positions | Endpoint instances |
|---|---:|
| Insufficient even if all targets are released | 74 |
| Feasible only if outside claims can be released | 9 |
| Feasible by releasing the partner's claims alone plus free peaks | 27 |

These are optimistic capacity bounds for the stored detections and chosen radius. Feasibility does not establish a correct fit. The evidence cannot distinguish optical overlap, missed localization, noise or clipping. It describes selected switches, not a population ghost rate.

## Next experiment

For temporarily unresolved pairs, preserve both possible identities across a gap. Use separated observations on either side to score both permutations, allowing abstention. Keep ambiguous observations unassigned and exclude interpolated centers from acceleration estimates. First measure how many affected pairs actually separate again within the available window. Compare with a local reassignment on the 27 potentially feasible instances. Use only compact target records during tracking and reserve truth for evaluation.

## Replay

Use the Stage 6 stores and compiled environment. Skip the first command if the 39–51 store already exists. Per-bridge diagnostics remain local.

```sh
python -c 'from pathlib import Path; from scripts.holistic.stream_truth import run; run(Path("../flank7_stb"),list(range(39,52)))'
mkdir -p ../flank7b
python -m scripts.holistic.flank_trial ../flank7b
python -m scripts.holistic.flank_score ../flank7b
python -m scripts.holistic.flank_oracle ../flank7b
```
