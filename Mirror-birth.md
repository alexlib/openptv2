# Stage 20 · Starting tracks around isolated points

[Aggregate results](scripts/holistic/birth_results/) · [Stage 19](Appearance-history.md) · [Stage 17 baseline](Reversible-ownership.md)

**Decision.** Keep the five-frame search as a research option. It recovers some missing links without any new measured identity switches in these windows. The development recall gain is only 0.078 percentage points. The new tracks require a pre-existing isolated 3D position. Investigate whether paired 2D displacements can seed tracks when even that position is missing.

## Why we changed direction

Start from Stage 10 chains spanning five consecutive frames. Pair chains whose original and exchanged endpoints at times −1 and +1 all pass the two-frame speed bound R. Each of the four projected 3D midpoints must have a detection within 1.5 pixels in at least two cameras. Compare mean clipped distance divided by 1.5, then add mean disagreement with the two flanking velocity predictions divided by R. Add 0.25 times the appearance cost in separate trials. Use cameras with two observations per flank and valid center evidence across both assignments. Compare independent absolute log errors with the Stage 19 sum rule for a shared target, using the mean of flank signals. Also test the absolute log change across flanks alone and alongside the sum rule. Positive cost differences favor exchange. Abstain on ties.

Of 1,749 synthetic contests, 1,428 had common brightness evidence and 696 had a usable shared target. All 1,739 with both endpoint pairs labeled favored the original assignment by identity. Every score kept every original pairing. The matched switch budget realized was zero. Only seven jet contests qualified. The omitted view favored the original in five and the exchange in two by counting predictions within 1.5 pixels, allowing repeated support. These tests condition on already successful tracks and reuse particles. They cannot establish whether brightness helps before selection. We did not run illumination stress tests on this uninformative comparison.

## The new search

Start from Stage 17 Replace. Protect all existing claims and every linked point. For each isolated anchor at time t project into each camera.

1. In each adjacent frame take up to four free peaks within 7 pixels of the projected anchor. Find the unique pair minimizing the norm of the sum of their offsets. Require that norm below 1.2 pixels.
2. Require at least two agreeing cameras. Intersect their measured rays independently at each adjacent time. Bound speed by R/2 per frame and the central second difference by 0.08 R. R is 0.4 mm on test_STB and 1.3 mm on the jet.
3. Extrapolate each side one more step. Require two or more free views within 1 pixel of each prediction. Intersect again and require error below 0.05 R and the same speed limit.
4. Exclude new points within 0.05 R of existing positions. Reject all complete proposals competing for any detection. The optional stricter variant also requires each new ray to reproject within 0.5 pixel before conflict resolution.

Each accepted proposal adds four measured points and four links. No velocity field, brightness, image patches or OTF enters this search. The output is for evaluation only. A production version needs persistent ownership and a check for spatial duplicates among new tracks using disjoint detections.

## Synthetic identity check

Match positions one-to-one within 30 µm and score chains of five or more positions. All deltas use the same Stage 17 input.

| Windows | Extra reprojection gate | New tracks | Correct gained | Correct lost | Switch delta | Unmatched delta |
|---|---|---:|---:|---:|---:|---:|
| Six × 13 frames | None | 178 | 706 | 0 | 0 | 6 |
| Six × 13 frames | 0.5 px | 173 | 688 | 0 | 0 | 4 |
| Three shorter blocks | None | 108 | 432 | 0 | 0 | 0 |
| Three shorter blocks | 0.5 px | 103 | 412 | 0 | 0 | 0 |

Development correct links rose from 820,647 to 821,353 of 900,000. Added links have 99.48% precision across all nine blocks, below the earlier aggregate precision. Short blocks come from the same sequence and have more boundary opportunities. No acceleration fidelity claim follows from the identity test. The gate trades 38 correct links for two fewer unmatched links.

## Jet sequences 6 and 7

On four 45-frame windows starting at 1 and 53, all four cameras produced 931 new five-point tracks, increasing scored links from 321,454 to 325,178. The stricter variant produced 821 tracks. In separate three-camera runs reserve omitted peaks for existing reconstructions first. Match new positions exclusively within 1.5 pixels. The horizontal control translates predictions by 8 pixels.

| Omitted camera index | Supported new positions | Shifted hits |
|---|---:|---:|
| 0 | 2,541 / 4,144 | 5 |
| 1 | 2,408 / 2,960 | 6 |
| 2 | 1,147 / 2,960 | 11 |
| 3 | 2,398 / 2,808 | 15 |

Pooled support was 8,494/12,872 (66.0%) versus 37 shifted. The stricter variant gave 7,893/11,824 (66.8%) versus 36 shifted. These correlated checks cannot certify four-camera identities or estimate a ghost fraction. Camera 2 deserves a matched comparison with established tracks by location, depth and visibility before attributing the deficit to calibration.

Both settings reproduced anchor IDs, new coordinates and target IDs exactly under time reversal for all 29 input cases. Single-pass proposal generation without the extra gate averaged 55 ms per 13-frame synthetic window and 94 ms per full jet window. This excludes upstream work, graph insertion and evaluation. No end-to-end OpenLPT comparison was made.

## Reproduction

Use the Stage 19 environment and sibling datasets including its jet flux sidecars. Run from the feature worktree in a fresh output directory.

```sh
mkdir ../natural20
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.natural_flux ../natural20
python -m scripts.holistic.natural ../natural20 >../natural20/run.log 2>&1
python -m scripts.holistic.natural_summary ../natural20 >../natural20/contests.csv
python -m scripts.holistic.birth_trial ../natural20
python -m pytest -q tests/unit/test_mirror_birth.py
```
