# Stage 5 · What happens to detections claimed by ghosts?

1 January 2027 · [Aggregate measurements](scripts/holistic/ghost_results/) · [Stage 4](Skip-stereo.md)

**Decision.** Retain local joint assignment and selective refinement as experimental options. The synthetic gain is real on this window. The jet gain is small and the time reversal test still fails. Keep the existing defaults.

## Trace the observations

Use test_STB runtime frames 78–90. Match each 2D detection to the nearest rendered particle within 0.5 px only when the second nearest is over 1 px away. Add half a pixel to manifest coordinates for the target convention. Flag a 3D ghost when at least three detections have identifiable sources, those sources include different particles and the reconstruction lies over 0.1 mm from every true position. Ambiguous peaks can escape this test.

| Stored full stereo run | Raw points | Flagged | Points in tracks ≥5 frames | Flagged in those tracks | Longest consecutive flagged run |
|---|---:|---:|---:|---:|---:|
| Baseline | 135,488 | 1,208 | 108,079 | 22 | 2 |
| Streaming | 147,570 | 171 | 123,676 | 2 | 1 |

Of 171 streaming ghosts, 169 used three cameras. Every flagged ghost had at least one source particle missing from the frame's one-to-one 0.03 mm matches. This association cannot establish causality. Of 72 ghosts at intervening times, 37 contributed a detection to a correct link under greedy alternating stereo and 46 under joint assignment with selective refinement. These counts refer to unique original ghost points. A shared detection does not establish which source was recovered.

## Let competing trajectories share the available views

Given fixed two-frame anchor pairs, project each midpoint and take the nearest target within 1.5 px per camera. The reserve variant removes candidates with fewer than three possible views before allocating targets. Joint assignment groups remaining candidates sharing a target. Within groups of at most five, enumerate rejection and all three- or four-camera subsets. Each detection can be used once. Maximize the sum of 1 − 0.5(d/1.5)² per selected detection less 1.5 per accepted bridge, with d in pixels. Larger groups retain reserve allocation. This lets one candidate give up a redundant fourth view to complete a neighbor. The checked variant rolls a group back to reserve if a changed fit misses any assigned peak by over 0.5 px. No images or OTF enter this calculation.

| Alternating stereo | Correct links | Switches | Unmatched endpoint | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Stage 4 greedy | 126,049 | 26 | 229 | 84.033% | 99.798% |
| Joint | 127,362 | 26 | 324 | 84.908% | 99.726% |
| Joint + uniform blend | 127,528 | 23 | 161 | 85.019% | 99.856% |
| Joint + selective blend | 127,441 | 26 | 245 | 84.961% | 99.788% |

Match every frame one-to-one within 0.03 mm. Score adjacent links on segments of at least five frames against 150,000 possible links. The selective joint result gained 1,443 correct frame/particle pairs and lost 51. Blending changes coordinates and hence truth labels while leaving the selected links fixed. The smaller switch count under uniform blending cannot be interpreted as repaired identities. Single replay times for greedy and selective joint were 0.74 and 0.98 s, excluding detection, anchor stereo, storage and evaluation.

## Check the physics before accepting the score

The uniform blend moves each ray intersection halfway toward its bounding midpoint. It halves the second difference at that center by construction. The selective version only moves points with a maximum reprojection residual over 0.5 px.

Use 64,762 joint bridges whose two anchors independently match the same true ID. Include bad centers. Define gain as the sum of measured second differences dotted with true second differences divided by the sum of squared true magnitudes, evaluated at intervening frames. This tests one component of acceleration fidelity. It excludes incorrect anchors and does not establish a correct spectrum.

| Fit | Median error, µm | 99th percentile, µm | Over 30 µm | Gain | Gain on highest 10% true accelerations |
|---|---:|---:|---:|---:|---:|
| Ray intersection | 0.584 | 19.97 | 90 | 0.989 | 0.981 |
| Uniform | 0.734 | 11.05 | 1 | 0.494 | 0.490 |
| Selective | 0.584 | 14.52 | 50 | 0.980 | 0.970 |

## Jet recordings

Sequences 6 and 7, frames 1–46. Rotate the omitted camera through all four, using stored anchor reconstructions that excluded it before stereo. Fit intermediate points from the remaining three views only. Score exclusive held-camera matches within 1.5 px. Counts across folds can repeat a physical observation. Greedy had 351,200 confirmations from 405,839 accepted predictions. Selective greedy gave 351,491. Selective joint gave 351,503 from 405,860, including 63 hits among 82 newly accepted predictions and zero among those 82 after an 8 px horizontal shift. The incremental contribution of competition is small. This test cannot exercise donation of a fourth view.

With all four cameras on frames 1–45, count bridges in segments of five or more frames by both anchor indices and the exact intervening target tuple. Joint produced 73,278 versus 73,205 greedy, with 142 new and 69 lost. Reversing time changed 140 joint tuples versus 142 greedy. Both use selective coordinates. Combined forward tracking and filling times were 1.076 and 1.070 s respectively, single runs from memory. No speed advantage established. Neither camera agreement nor reversal measures a true jet ghost fraction.

**Next experiment.** Freeze the union of forward and reverse anchor proposals. Resolve only conflicting neighborhoods with the same objective in either direction, including a rejection option. Test exact reversal with tied scores, identity switches, fragmentation and acceleration gain on fresh frames before promotion. Retain raw ray fits for physical analysis.

## Replay

From the feature worktree with the compiled OpenPTV2 environment active and the existing stereo_stb, band46 and jet_cal directories alongside it, run the following. The local genealogy table stays outside Git. The committed jet table sums per-frame counts by sequence, camera and variant.

```sh
mkdir -p ../ghost5
python -m scripts.holistic.ghost_sources ../ghost5
python -m scripts.holistic.ghost_trial ../ghost5
python -m scripts.holistic.ghost_motion ../ghost5
python -m scripts.holistic.ghost_four ../ghost5
```
