# Stage 24 · Recovering tracks blocked by competing proposals

[Measurements](scripts/holistic/rank_results/) · [Stage 23](Camera-roles.md)

**Decision.** Keep a protected second pass as the experimental candidate. It preserves the Stage 21 graph and adds correct synthetic links. The jet evidence favors including weak detections. No production defaults changed.

## What the algorithm does

Freeze every screened five-frame proposal from Stage 21. First assemble the original chains and mark their nodes, identified by time and the complete camera target tuple. Consider only proposals using one fixed camera pair across all five frames. Remove a proposal before the second assembly only if all three conditions hold.

1. It touches no previously accepted node.
2. In every unused camera its projections remain at least 11 pixels inside the image throughout.
3. None of those projections has a peak within 1.5 pixels in any frame, including weak peaks.

Assemble again with the original conflict and branch rejection. The absence test uses nearest detections, even if already claimed. A nearby peak prevents removal but never becomes an additional ray. Overlapping proposals may query the same peak. This differs from the exclusive confirmation metric in Stage 23. The camera reserved for evaluation is excluded from these decisions.

## Synthetic identity results

| Six 13-frame blocks | Correct links | Recall | Switches | Unmatched |
|---|---:|---:|---:|---:|
| Stage 21 | 846,191 | 94.021% | 111 | 1,589 |
| Protected pass | 847,642 | 94.182% | 111 | 1,589 |

Precision remains approximately 99.80%. Three shorter blocks added another 212 correct links. Across all nine, 547 of 21,735 windows were removed, 1,663 correct links were gained and none were lost after rematching at 30 µm. Omitting weak peaks gave identical counts here. This gain comes from resolving conflicts. The synthetic images have very little weak evidence. All comparisons use Stage 21 directly, without first applying the Stage 23 post-filter.

## Jet sequences 6 and 7

The four full-camera windows gained 3,396 positions and 3,052 links. The Stage 21 recovery portion rose from 33,797 to 36,849 links, bringing the pipeline total from 358,975 to 362,027. These are counts without identity labels.

In separate runs omit each camera in turn. After reserving held-out original peaks near the Stage 20 graph, exclusively match new projections within 1.5 px. The shifted control moves predictions 8 px horizontally. The added-only column assigns the remaining pool to additions in isolation. The net column measures the change when all Stage 21 and additional positions compete together.

| Method | Added points | Removed points | Added-only hits | Shifted hits | Net hits |
|---|---:|---:|---:|---:|---:|
| Original peaks favor a rival | 417 | 0 | 255 | 0 | 255 |
| Include weak peaks to favor a rival | 33,550 | 4 | 19,222 | 79 | 19,188 |
| Require an empty losing proposal too | 28,816 | 2 | 16,429 | 65 | 16,401 |
| Drop every empty proposal | 36,612 | 25,472 | 19,689 | 73 | 11,820 |
| Protect accepted nodes, original peaks only | 19,370 | 0 | 8,851 | 41 | 8,823 |
| Protect accepted nodes, include weak peaks | 36,974 | 0 | 19,730 | 77 | 19,688 |

Rival variants favor proposals with support in an unused view at both ends and at least one interior time. A rival must claim a common target with a different target tuple. Direct removal without protection displaced 7,846 individually supported positions. The protected rule was chosen after observing this failure. These windows are exploratory and reuse particles. Independent support is evidence of position, not a measurement of identity or ghost rate.

## Cost and next question

In the full-camera jet runs, mean extra time per 45 frames was 160 ms for evidence, 2 ms for filtering and 115 ms for reassembly, about 6.1 ms/frame. Single runs overlapped on the same host. This excludes detection, initial assembly, baseline node indexing, validation and I/O. The baseline does not need the evidence pass. These timings cannot establish end-to-end speed versus OpenLPT.

All 29 cached cases reproduced Stage 21 point and link totals and preserved baseline edges in the protected pass. The reversal test reverses the frozen proposals, not detection or calibration. Next, limit the extra projection work to ambiguous windows and test the frozen rule on new sequences with independent calibration.

## Reproduction

Use the Stage 23 environment and sibling data. Only aggregate tables are committed. The trial writes one CSV per case. The synthetic table covers the whole pipeline for identity counts, while points and links describe the recovery portion. The jet table contains the rotated omissions and the full table the four-camera runs.

```sh
mkdir ../rank24
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
for s in 0 6 7; do python -m scripts.holistic.rank_data ../rank24 "$s"; done
python -m scripts.holistic.rank_trial ../rank24
python -m scripts.holistic.rank_verify ../rank24
python -m pytest -q tests/unit/test_rank_trial.py
```
