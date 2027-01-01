# Stage 18 · What does an occupied peak tell us?

[Aggregate results](scripts/holistic/shared_results/) · [Reversible ownership](Reversible-ownership.md)

**Decision.** Preserve the Stage 17 solution. A nearby occupied peak often coincides with two projected particles on test_STB. Using its position as a second ray degraded localization. Keep the directional test as a diagnostic. No positions or links were added.

## Paired estimates

Use the remaining Stage 17 gaps. Interpolate between the two ends and find the nearest peak within 1 px in each camera, excluding competing gap predictions that request the same peak. Select times with exactly one free peak, at least one peak claimed by an active point and no existing 3D point within 0.05 R. All comparisons use identical candidates. Original owners are protected throughout.

* Prior interpolates linearly in 3D.
* Ray projects the prior onto the one free camera ray. Its depth depends on the prior.
* Naive intersects the free ray and all selected occupied rays.
* Split assumes equal contributions to a midpoint. Refit the owner without that camera and reflect its projection through the observed peak. Fall back to the occupied peak when fewer than two other owner rays remain.

| Estimate | Mean error in µm | Within 10 µm | Within 30 µm | Jet omitted-camera hits |
|---|---:|---:|---:|---:|
| Prior | 3.21 | 713 | 730 | 445 |
| Ray | 2.87 | 700 | 726 | 443 |
| Naive | 15.14 | 247 | 681 | 411 |
| Split | 17.20 | 227 | 634 | 339 |

Six development windows yielded 730 of 1,110 missing time instances. Compare against the truth identity matched to the earlier endpoint. No selected identity already had a matched position at the missing time. Of 1,381 occupied camera observations, 1,356 had distinct matched identities with both rendered. Of these, 1,354 had projected separations at most 2 px. This tests proximity, not the intensity contribution of each particle. In the three shorter windows, 49 of 54 instances qualified. Prior, ray, naive and split achieved 49, 48, 45 and 44 within 30 µm respectively.

The jet comparison selected only 540 of 11,065 missing instances across 16 rotated omissions. Reserve held-out peaks near existing reconstructions, then match predictions exclusively within 1.5 px. Shifting horizontally 8 px produced one, one, one and two hits respectively. These are conditional location checks on correlated windows. No real identities are known.

## Directional evidence

Refit the active point using at least two other cameras. Project the single-ray estimate and the refitted point. Require separation above 0.2 px and peak displacement toward the proposed particle above 0.1 px with less than 0.2 px perpendicular error. Allow at most 0.1 px overshoot and require the peak within 1 px of the proposal.

On the development windows 1,157 of 1,376 testable occupied observations passed. Moving the proposal ±60 µm along its free ray reduced this to 14 and 18. These are depth perturbations of selected cases. In the jets 170 of 572 passed versus 66 and 63 displaced. The same physical displacement has different pixel scales across datasets. At least one positive vote selected 168 of 540 jet instances. Ray support was 139/168 versus 304/372 without a vote. This small difference does not justify rejection.

## Controlled image experiment

Run the compiled raster detector on 4,096 paired tiles at each separation. Compare a single spot with a two-spot mixture of equal total nominal intensity, with the same random owner location, width, noise and hypothetical second location. The synthetic generator uses Gaussian spots, 0.7–1.1 px widths and fractional weights of 0.25–0.75. No image fitting in the tracker. Add Gaussian prediction noise of 0.08 px per axis and vary owner projection noise. Require exactly one detected peak.

At 0.8 px separation, with 0.05 px owner uncertainty the directional rule accepted 4,077/4,096 overlaps and 126/4,096 single spots. At 0.2 px uncertainty it accepted 3,464 overlaps and 1,086 singles. Proximity alone accepted 4,096 and 4,069. The broader noise condition shows why the original particle's independent localization matters.

**Next experiment.** Estimate owner prediction uncertainty from earlier and later observations, stratify held-out jet support by that uncertainty and test a compact peak-shape statistic against matched single-spot controls. Keep actual measurements separate from interpolated estimates. The observed synthetic gain in mean error from one ray came with more outliers.

## Reproduction

Use the Stage 17 environment, sibling datasets and loc_all/peaks.so. Run from the feature worktree.

```sh
mkdir -p ../shared18
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.overlap_control ../shared18
python -m scripts.holistic.shared_trial ../shared18
```

The shift table includes the paired replay. Sum counts before calculating rates. The um columns are summed distances. Empty fields denote inapplicable measurements.
