# Stage 15 · Identity across missing observations

**Research decision.** Keep the two-ended gap search and tight measured bridges for further testing. Leave production defaults unchanged. The strongest result concerns disconnected fragments. This test found little opportunity to correct existing switches by exchanging adjacent continuations.

[Aggregate tables](scripts/holistic/identity_results/) · [Baseline](Link-recovery.md) · [Additional blocks](Directional-motion.md)

## Where identity can be inferred

Start from four Stage 12 rounds. Compare adjacent continuations with the preceding and following displacements. Exchange two links only if both alternatives together reduce the worst mismatch below half the smaller original mismatch. Abstain on overlapping proposals. The implementation corrected a planted exchange but accepted no natural exchanges. At a maximum mismatch of 10% of the anchor radius, simple adjacent joins added just four correct development links and eight scored jet links.

Next, allow one to four missing frames between fragments of at least three positions. Estimate velocity over two steps at each end. For separation d frames and anchor radius R, normalize costs by 0.06 R d. Compare the larger forward/backward extrapolation error with a second cost combining midpoint disagreement and velocity change in quadrature. The second cost is

$$
\sqrt{\|q-p-d(v+w)/2\|^2 + (d\|v-w\|/4)^2}.
$$

Require average speed below R/2 per frame. Solve a one-to-one assignment per connected component with rejection cost one. Keep an edge only if forbidding it increases minimum cost by more than 0.15. Skip components over 24 nodes.

The second cost found 1,702 joins versus 1,668 for linear extrapolation in the development windows. Another 94 versus 92 occurred in the shorter blocks. All accepted endpoint pairs matched the same ground-truth identity under the Stage 12 one-to-one 30 µm evaluation. These are conditional endpoint checks. Neither algorithm had competing feasible edges in the synthetic blocks. Only six components competed for the second cost in the four full-camera jet windows. The contribution of global assignment remains unproven.

## Recovering measured positions

Use interpolation only to locate evidence. Reuse an isolated 3D point or intersect at least two unclaimed rays within a 1 px search. Reject duplicate target claims, close competing points and incomplete gaps. The original tolerance was 0.05 R. After observing extra switches, test 0.025 R, or 10 µm synthetic and 32.5 µm jet. R is 0.4 mm and 1.3 mm respectively.

| Synthetic evaluation | Correct adjacent links | Switches | Unmatched links |
|---|---:|---:|---:|
| Six development blocks, baseline | 818,205 | 111 | 1,523 |
| Original tolerance | 820,317 | 115 | 1,524 |
| Tight tolerance | 820,204 | 111 | 1,524 |
| Three additional blocks, baseline | 202,993 | 38 | 360 |
| Original tolerance | 203,177 | 38 | 360 |
| Tight tolerance | 203,171 | 38 | 360 |

With tight tolerance no previously correct links were lost. Of 1,702 development joins, 751 had measurements throughout, including 678 newly triangulated positions. The 1,507 new edges also promoted short fragments above the five-position threshold. Two of the four extra switches at original tolerance were on new edges. The other two were on pre-existing edges in the scored output. The short blocks come from the same sequence and the five-frame block cannot contain a qualifying gap.

## Acceleration and real sequences

For correctly identified triples touching new edges, the tight rule gave second-difference gain 0.988 over 2,255 development triples, with 11 errors above 30 µm. The wider rule gave 0.992 with 36 such errors over 2,369 triples. The tight result on the smaller blocks was 1.195 over 114 triples, with one error above 30 µm. These populations differ. Acceleration fidelity remains open.

Jet sequences 6 and 7 at starts 1 and 53 yielded 3,220 candidate joins, 1,557 complete tight bridges, and 320,540 scored links versus 316,450 before. Rotated omissions supported 4,819 of 6,223 newly triangulated positions versus 12 shifted controls, reserving peaks for all prior points first. The wider rule yielded 6,703 of 8,783 versus 19. These are correlated point instances with no identity truth. The gap table reports separate interpolation checks. Use the audit table for measured positions.

The tight replay checked reversal of physical added edges in all nine synthetic and four full-camera jet windows. The search and measurement pass, including both endpoint scores, averaged 146 ms per 13-frame development window and 113 ms per 45-frame jet window in single exploratory runs. These exclude upstream processing and validation.

**Next question.** For the remaining 951 development gaps, separate absent peaks, claimed peaks and poor geometry. Test retaining a gap identity with explicit missing observations and compare against complete-only output for fragmentation and acceleration selection. Stress competing identities with dense controlled crossings.

## Replay

Use the Stage 14 worktree environment and sibling data including geo14/stream.zarr. Run from the feature worktree.

```sh
mkdir -p ../identity15
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.identity_trial ../identity15
python -m scripts.holistic.gap_trial ../identity15
python -m scripts.holistic.measure_trial ../identity15
python -m scripts.holistic.measure_trial ../identity15 tight
python -m scripts.holistic.gap_audit ../identity15
```

The earlier measured.csv predates timing instrumentation. The tight replay includes timing. Counts of isolated points and free-ray fits before the complete-gap filter can exceed the accepted totals.
