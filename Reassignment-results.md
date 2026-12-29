# Reversible correspondence changes in OpenPTV3

[Previous recovery experiment](Recovery-results.md) · [Research plan](OpenPTV3-research-plan.md) · [Measurements](scripts/holistic/reassignment_results/)

## Decision

Keep local reassignment experimental. It increases correct synthetic link counts at a small cost in link precision. The jet results motivate testing raw image support for a changed partner. They give no basis for automatically promoting every two-camera match to a triple.

## Synthetic experiment

Freeze the earlier hybrid recovery output (493,106 points including 13,735 additions). Test center frames 52–97 of test_STB. A candidate uses a pair of original neighboring-frame points at most 0.5 mm apart whose midpoint is farther than 0.04 mm from any current point. Project that midpoint into each camera, take the nearest detection within 1.5 pixels and require at least three views. Allow conflicts with exactly one original three-camera point. Protect existing four-camera points and earlier additions. Fit a linearized correction. Require at least 0.03 mm separation from the cloud and more than 0.06 mm displacement from the prior owner.

Rank by mean squared reprojection error plus half the squared displacement from the midpoint normalized by 0.04 mm. Use the previous cutoff of 0.290077. Greedy choices cannot share a detection, a displaced point or an endpoint within the center batch. Each accepted change replaces one point. No new point count is claimed.

| Protection rule | Swaps | Truth identities gained | Lost | Net at 0.03 mm | Net at 0.10 mm |
|---|---:|---:|---:|---:|---:|
| No additional protection | 1,348 | 1,324 | 292 | 1,032 | 945 |
| Require old midpoint score above 0.5 | 1,269 | 1,245 | 215 | 1,030 | 945 |
| Require no eligible old midpoint | 1,080 | 1,059 | 208 | 851 | 832 |
| No old neighbor within 0.25 mm on either side | 862 | 851 | 79 | 772 | 775 |
| Weak old midpoint and weak old image motion | 880 | 869 | 63 | 806 | 747 |
| No nearby neighbor and weak image motion | 668 | 660 | 26 | 634 | 636 |

The last rule prioritizes low displacement of correct points. Protect an old point when the best of up to 27 three-view velocity combinations has projected mean squared residual plus one quarter mean squared local path score at most 0.153715. This reuses the previous recovery threshold on the motion term alone. These variants were explored on the same sequence. They require independent replication.

Truth assignment uses one-to-one maximum cardinality then minimum distance, before and after each variant. Gains and losses count frame-specific changes in matched identity sets. Under the last rule, all 46 frames gained more than they lost. Position matches rose from 478,940 to 479,574, giving 83.40% recall and 97.26% precision. Unmatched positions dropped from 14,166 to 13,532. Localization errors and duplicates can also be unmatched, so this is not a count of ghosts.

## Actual links and time reversal

Apply all saved changes simultaneously. Verify exact rollback of coordinates and detection indices, then match identities again. Of 668 proposed bridges, 641 have the same matched identity at both endpoints and the center. This check alone does not establish tracking performance.

Use the same experimental linker on both clouds. At each center take the pair of neighbors within 0.25 mm minimizing distance of their midpoint to the center. Require a midpoint error at most 0.03 mm. Keep a temporal edge only when consecutive centers select it from both sides. Frames 51 and 98 are original context. Compare 45 transitions between 52 and 97. Reversing the full input returned identical edge sets for both clouds.

| Link measure | Frozen hybrid | Protected changes |
|---|---:|---:|
| Accepted links | 383,706 | 385,735 |
| Correct same-ID links | 382,192 | 384,192 |
| Precision | 99.6054% | 99.6000% |
| Endpoints matched to different IDs | 76 | 77 |
| At least one unmatched endpoint | 1,438 | 1,466 |

There were 2,006 newly correct links and six previously correct links lost. Precision declined by 0.0054 percentage points. The link gain includes overlapping time windows and is not a count of distinct trajectories. No comparison with production tracking or OpenLPT was performed.

## Real jet audit

Sequence6 and Sequence7 have existing two-view points, unlike the synthetic store. Across centers 3–98, release pair detections while preserving triples and quadruples. Propose triples with the previous refracted-ray procedure. Require one conflicting original pair, with neither old nor proposed assignment using the omitted camera. Rank independently per omitted camera. The original assignment inventory depends on the full run, so exclusion is conditional. The jet audit tests a different type of replacement from the synthetic one.

The geometry arm produced 63 and 81 proposals. With a one-pixel radius the omitted camera's detection list supported 13 and zero respectively. The old pairs had zero hits. The motion arm gave 9/37 and 0/45. Horizontal displacements of +8 pixels gave 16 and zero geometry hits. Across sixteen directions at that radius, only horizontal offsets had hits in Sequence6, averaging 1.625 hits over all directions. Ten-frame temporal shifts had zero detection hits. These controls show why a single spatial offset can mislead.

### Check the original pixels

For each projection use the maximum in a 3×3 neighborhood. Require it to equal the maximum in the centered 5×5 neighborhood and exceed the median of a 15×15 patch by at least 20 grayscale levels. This permits flat saturated peaks. Exclude border patches. The check was developed after viewing diagnostic intensity values, and is exploratory.

| Geometry arm, valid patches | Tests | Old peak | Replacement peak | Ten-frame control | Mean eight-pixel ring hits |
|---|---:|---:|---:|---:|---:|
| Sequence6, one shared detection | 23 | 9 | 19 | 2 | 3.19 |
| Sequence7, one shared detection | 15 | 1 | 9 | 0 | 0.50 |
| Sequence6, both detections retained | 38 | 20 | 33 | 0 | 8.06 |
| Sequence7, both detections retained | 65 | 55 | 47 | 0 | 2.06 |

When one partner changed, 20 tests gained a peak and two lost one. The 28 replacement hits include 23 missing from the detection list. At contrast thresholds 10, 20, 40 and 80 the replacement counts were 28, 28, 21 and 10, against 10 old hits at each threshold. Most of the advantage is in faint peaks. Repeated observations can belong to one physical particle. A peak alone cannot verify an identity.

## Next experiment

Freeze the contrast rule and test independent jet sequences. Score a proposed replacement using three cameras only. In the fourth, test whether a faint peak follows the predicted motion over several frames. Compare old and new predictions with time shifts and several spatial directions. Separately test whether protecting strong existing temporal edges can eliminate the small synthetic link precision loss.

## Reproduction

Use the same Mac environment and inputs as the recovery study. Generate its points first. The commands below overwrite experimental summaries and reversible patches in the indicated output folder. Original Zarr stores are opened read-only.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
out=../motion_trials/recover
for stage in reassign reassign_audit reassign_links reassign_jet reassign_pixels
do
  python -m "scripts.holistic.$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_reassign.py tests/unit/test_motion*.py tests/unit/test_jet*.py tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

Each file in the swaps directory stores rows, old and replacement coordinates, old and replacement detection IDs and neighboring endpoint indices. The patch helper checks the expected source before applying or undoing changes. The selected suite passed 84 tests.

The five-frame image test is in [Temporal-image-results.md](Temporal-image-results.md).
