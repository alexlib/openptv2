# Stage 23 · Two cameras propose, one confirms, one validates

[Aggregate measurements](scripts/holistic/role_results/) · [Stage 22 visibility audit](Visibility-audit.md) · [Stage 21 baseline](Anchorless-motion.md)

**Decision.** Use weak observations as evidence for ranking. Keep automatic rejection experimental. A missing vote in one camera is insufficient grounds to delete a trajectory.

## Real jet experiment

Use sequences 6 and 7, two 45-frame windows starting at 1 and 53. Build from scratch using only one pair of cameras with original detections. Apply the Stage 21 five-frame motion search with 0.45 px screening. For each of six pairs, swap the roles of the remaining cameras. This gives 48 rotations. Neither extra camera affects reconstruction. Each track appears twice with confirmation and validation interchanged. Different pairs may reconstruct the same particle.

Run the seven-row detector once per image at contrast 7. Separate original detections (peak at least 55 and contrast at least 15) from extra peaks. Use wide centroids. Each check assigns the original peaks first and then assigns weak peaks to unmatched predictions. Each peak can support at most one prediction per pair and frame within 1.5 px. A vote requires three hit frames spanning at least four frame intervals. Retain for comparison tracks projected at least 11 px inside both checking cameras throughout. There were 119,780 such instances among 129,996. This selection uses projection geometry only.

| Third-camera result | Instances | Fourth-camera votes | Fourth camera with +8 px horizontal shift |
|---|---:|---:|---:|
| Original peaks sufficient | 92,868 | 88,220 (95.0%) | 411 |
| Needed extra peaks | 10,962 | 9,644 (88.0%) | 31 |
| No vote | 15,950 | 5,966 (37.4%) | 42 |

Of the 10,962 extra confirmations, 6,884 passed in the fourth camera even with only original peaks. The relaxed fourth-camera rate was 88.7% for sequence 6 and 87.1% for sequence 7. All original vote columns reproduced on rerun. These rates measure consistency across sensors. Shared backgrounds and coherent ghosts can pass. The translated control does not mimic all such errors.

## A separate rejection test

After the independent comparison, examine both checking cameras jointly. A vote failure can include isolated hits. The more conservative rule flags a fixed-pair trajectory only when both projections stay inside the margin and neither camera assigns even one peak. This decision consumes both remaining cameras. It has no further blind camera. On the jet it flags 2,857 of 59,890 interior pair tracks, counting each pair once. Their true identities are unknown.

For synthetic trials, build all pairs directly on five-frame test_STB blocks. Use 0.20 px screening, original peak and contrast cutoffs 50 and 20, and the same weak contrast floor 7. Freeze one-to-one identity labels within 30 µm before scoring. Count each pair once by keeping rows with confirm less than validate. Correct links have the same known identity at both ends. Unmatched links may be spurious, duplicate or poorly localized. These correlated pair counts are not full-sequence recall.

| Blocks by first frame | Rejection rule | Correct links lost | Unmatched links removed |
|---|---|---:|---:|
| 13, 39, 78 | Neither camera voted | 589 | 6,763 |
| 13, 39, 78 | Neither had any hit | 0 | 4,460 |
| 0, 26, 59 | Neither camera voted | 629 | 6,291 |
| 0, 26, 59 | Neither had any hit | 0 | 4,152 |

The second group was run after choosing the conservative rule. It comes from the same synthetic sequence and has been used in earlier four-camera work. All 27 identity switches in the two groups survived both rules. They require a separate identity test.

## Does the Stage 21 result survive?

Rebuild the actual Stage 21 four-camera output. Check original detection coordinates against the stored arrays and verify baseline correct, switched and unmatched counts per block. Evaluate only new chains using one fixed pair throughout. Keep every other chain unchanged. The earlier reconstruction used all four cameras to allocate targets, so this comparison tests the incremental effect on the existing graph. It cannot independently validate a camera. Recompute the full truth matching after removing flagged chains.

| Six development blocks | Correct of 900,000 | Switches | Unmatched |
|---|---:|---:|---:|
| Stage 21 | 846,191 | 111 | 1,589 |
| No hit in either interior camera | 846,191 | 111 | 1,566 |

The three shorter blocks kept all 208,963 correct links and all 38 switches. Unmatched links fell from 376 to 372. Across all nine blocks this removes 27 of the 75 unmatched links added in Stage 21. The larger two-camera result cannot be added to this gain. Most of the surviving additions lack two fully interior checking views. Only 35 extra weak detections appeared over 396 synthetic images, so the synthetic test primarily evaluates visibility and rejection. The evidence for weak peaks comes from the jet.

## Cost and next step

Pair generation averaged 4.95 seconds per 45-frame jet window per pair during overlapping runs, excluding detection and camera scoring. Rotating all pairs is an audit, not the intended production path. No OpenLPT speed comparison was made. Next, measure confirmation overhead on the existing four-camera output, and test moving ghosts and genuine particles with correlated dropouts before enabling rejection.

## Reproduce

Use the Stage 22 worktree environment, sibling data and compiled loc_all/peaks.so. Run in a fresh directory. In recheck.csv the safe columns report the conservative rule. The other post-filter columns report rejection when neither camera votes. In synthetic.csv and jet.csv empty means zero assigned hits in both checking cameras.

```sh
mkdir ../roles23
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.role_test ../roles23 6
python -m scripts.holistic.role_test ../roles23 7
python -m scripts.holistic.role_truth ../roles23 strict
python -m scripts.holistic.role_truth ../roles23 paired
python -m scripts.holistic.role_summary ../roles23 ../roles23/results
python -m pytest -q tests/unit/test_role_test.py
```
