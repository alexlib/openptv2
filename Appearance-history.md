# Stage 19 · Can two particles explain one peak?

[Aggregate tables](scripts/holistic/appearance_results/) · [Shared peak baseline](Shared-observations.md)

**Decision.** Test the combined signal as a way to rank competing explanations for a peak. Keep Stage 17 tracking unchanged. There is evidence for brightness addition at real projected crossings, but it did not separate supported from unsupported Stage 18 gap candidates.

## Compact observable

For each peak accumulate nonnegative pixel intensity above the median of the four corner values in a 7 × 7 square centered on the integer peak (clipped to a valid window at the border). The sum fits in an unsigned 16-bit field for 8-bit images. The prototype stores a separate two-byte scalar per detection. It uses a full frame during extraction and releases it before the next frame. The tracker receives no image patches or fitted optical model. A fused raster implementation and throughput measurements remain open.

All 720 jet images in the four 45-frame windows reproduced the stored detector coordinates exactly. Use sequences 6 and 7, first frames 1 and 53. No camera-to-camera brightness calibration is assumed. Compare signals in the same camera only.

## Three cameras predict a crossing in the fourth

Use Stage 10 tracks of at least five points reconstructed with one camera omitted. In that view select two distinct tracks projecting within 1.5 px of each other and each within 1.5 px of the same detected peak. Require the second closest detection beyond 2.5 px and closest projected neighbor farther than 0.2 px. For each track find at least three times within 12 frames when its projected neighbors are over 4 px away and the same detection gates hold. Reserve the nearest such time as a single-particle control. Estimate A and B from up to six other separated times using the median.

For observed signal S, favor two particles when the absolute log ratio of S to A+B is smaller than the absolute log ratio of S to A. Repeat with B as owner and average both decisions. Apply the same rule to the reserved single-particle observations. For geometric controls translate the hypothesized separation vector to the separated time. The selected crossings are proxies from other cameras with a one-peak requirement in the test camera. They are not independent ground-truth labels.

| Test | Projected crossing | Separated control |
|---|---:|---:|
| Direction of peak displacement | 31.3% | 10.8% |
| Combined signal | 90.3% | 11.9% |
| Combined signal, first observation per pair | 90.8% | 10.2% |

There were 1,042 observations from 811 camera-window track pairs. The median S/(A+B) was 0.942. Mean distance of the observed centroid from the geometric midpoint was 0.450 px. Weighting projected positions by A and B reduced this to 0.430 px. Swapping weights increased it to 0.515 px. Camera omissions and frames reuse particles. The control is temporally nearby and does not reproduce every failure mode.

## Constructed partner swaps

Use one crossing per pair. Within each camera and window randomly pair crossings, excluding pairs sharing tracks. Randomize which member is designated owner. Compare the sum of the two absolute log errors with the partners kept or exchanged. The score sees brightness alone. These artificial alternatives can be spatially or temporally implausible.

| Subset | Agrees with three-camera assignment | Fraction |
|---|---:|---:|
| All | 329 / 401 | 82.0% |
| Absolute cost difference above 0.2 | 230 / 236 | 97.5% |
| Remaining cases | 99 / 165 | 60.0% |

The exploratory cutoff retained 59% of cases. Each sequence gave 115/118 above the cutoff. This is agreement on a constructed task, not tracking precision or a calibrated confidence probability.

## What failed

On the original 540 one-free-view jet instances, 538 had usable owner and missing-particle histories. Use up to four positions in each direction along the owner chain and up to four at each gap flank for the other track. Require two observations for each reference. Accept any positive shared-view vote. Independent fourth-camera support was 247/302 with a positive vote and 195/236 without. No useful separation appeared. An omitted camera can miss a genuine particle. This result gives no basis for promoting gap estimates to measurements.

In matched synthetic detector controls at 0.8 px separation and 0.20 px owner uncertainty, requiring both geometric and signal support accepted 3,603/4,096 overlaps and 10/4,096 ordinary singles. It also accepted 1,057/4,096 singles brightened to the combined nominal amplitude. A brightening event remains a serious confound. The generator varies subpixel position, width, amplitude and noise. Each reference uses four independently perturbed images. The paired cases reuse random draws across separation and owner-noise levels.

## Next test

Freeze the score and test only candidates that genuinely compete for the same measurements after geometric gating. Compare geometry alone with the additional signal term on identical candidates, with abstention and a matched switch budget. Retain shared peak ownership and exclude imputed samples from acceleration. Check sudden illumination changes, clipping and nearly equal partner signals.

## Reproduction

Use the Stage 18 environment, sibling data, raw jet images and compiled loc_all/peaks.so. The intermediate arrays remain local. The crossing table contains sums for pooling by observation count. A budget value of −1 indicates unavailable history. Hit labels in candidates.csv apply only to the jet rows.

```sh
mkdir -p ../appear19
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.compact_signal ../appear19
python -m scripts.holistic.appearance_trial ../appear19
python -m scripts.holistic.appearance_control ../appear19
python -m scripts.holistic.jet_crossings ../appear19
python -m scripts.holistic.appearance_pairs ../appear19
python -m scripts.holistic.appearance_summary ../appear19 ../appear19
```
