# OpenPTV3 stages 11–12 · How much motion survives in compact targets?

**Research checkpoint, 1 January 2027.** Extending both ends of established tracks into unused detections recovers 29.3% of the Stage 10 missing synthetic links in four rounds. Use two rounds as the next comparison point and retain the round number for physics checks. All changes are experimental scripts. GUI and tracking defaults remain unchanged.

[Aggregate results](scripts/holistic/link_results/) · [Stage 10](Predictive-correspondence.md) · [Program](OpenPTV3-research-plan.md)

## Where the links went

Use six 13-frame test_STB windows starting at zero-based frames 0, 13, 26, 39, 59 and 78. Each has 12,500 identities and 12 adjacent intervals. Match 3D points one-to-one within 0.03 mm, maximizing count before minimizing total distance. Score links in segments of at least five positions. A correct link requires the same matched identity at both ends. Precision includes unmatched links in the denominator.

Stage 10 missed 115,663 of 900,000 links. Both reconstructed endpoints were absent within tolerance for 82,159 misses. Only 5,360 had both endpoints matched, and all 5,360 were correct links on segments below the length threshold. This suggests the largest opportunity lies in recovering positions.

The following categories are mutually exclusive, evaluated in order. Use rendered truth projections shifted by half a pixel and a 1.5 px radius for this retrospective diagnostic only. A contested peak may reflect crowding or localization error.

| First applicable condition among misses | Links |
|---|---:|
| Correct but too short | 5,360 |
| Fewer than two nearby camera detections at either time | 5,528 |
| At least two nearby at both times, fewer than two after one-to-one matching at either time | 9,940 |
| Missing 3D anchor after passing the camera tests | 68,212 |
| Matched anchor but missing intermediate 3D position | 26,623 |

Across categories 100,193 misses had two exclusive views at both times. Allowing shared peaks raises this to 110,133. Requiring three exclusive views in at least one of the preceding three frames and one of the following three frames leaves 38,332 exclusive and 39,775 shared-allowed cases. Window edges censor this comparison. These counts describe evidence availability. They do not guarantee unclaimed targets or identifiable motion.

## The experiment

Start with Stage 10 retry. For every endpoint of a chain of at least three positions, predict one step outward using half the displacement over the previous two steps. Project to each camera. Where both 2D observations exist, shift halfway toward the equivalent camera prediction, clipping the difference per coordinate to ±1 px before mixing. Take the closest unclaimed target within 1 px and reject competing claims synchronously. Intersect at least two measured rays. Require prediction error below 0.02 mm on synthetic or 0.065 mm on jet data, speed below 0.2 or 0.65 mm/frame respectively and separation from other points above the prediction error threshold. Append the ray intersection. No image access, OTF or shared target ownership is required during extension.

| Rounds | Correct links | Recall | Precision | Switches | Unmatched links | Four-camera jet links |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 784,337 | 87.149% | 99.795% | 111 | 1,498 | 296,868 |
| 1 | 797,101 | 88.567% | 99.798% | 111 | 1,505 | 306,021 |
| 2 | 811,069 | 90.119% | 99.800% | 111 | 1,517 | 311,961 |
| 4 | 818,205 | 90.912% | 99.801% | 111 | 1,523 | 316,450 |
| 8 | 819,640 | 91.071% | 99.801% | 111 | 1,524 | 319,015 |

No baseline correct link was lost. Four rounds add 31,786 positions. Newly qualifying short chains explain how link gains exceed added positions. The eight-round reversal test compared added edges by original row or new target tuple, including the linked parent. All 26 cases passed, including checks for reuse of old or newly claimed targets. Two-round counts reproduced independently as prefixes of longer runs.

At two rounds, requiring three views gains 10,401 correct links. Two views with 3D prediction alone gain 26,734. Adding 2D motion gains 26,732. The main synthetic improvement comes from permitting two views under a temporal constraint. The camera correction increases jet holdout hits from 38,105/53,082 to 39,872/55,807, slightly reducing their fraction. Added two-round Python time averaged 172 ms per synthetic window and 116 ms per full jet window. Eight rounds averaged 578 and 507 ms respectively. Single runs exclude upstream and scoring costs. No end-to-end speed claim against OpenLPT follows.

## Real data and physics

Jet sequences 6 and 7, starts 1 and 53, 45 frames each. Rotate the omitted camera through all four, reserve held-out peaks near existing reconstructions first, then match all added positions one-to-one within 1.5 px. Repeat with projections displaced horizontally by 8 px. Four rounds give 54,955/77,658 hits versus 264 shifted. By camera in order, support is 69.8%, 80.9%, 53.3% and 83.1%. These are pooled point instances across correlated runs. A hit cannot verify identity. A miss cannot distinguish a ghost from occlusion, weak detection or miscalibration. Rounds five through eight together gives 8,643/13,569 hits (63.7%).

For identity-correct triples in the four-round output, group by the latest round contributing any point. Compute gain as the sum of measured second differences dotted with truth divided by total squared true second differences. Group zero includes short chains promoted by new links. The upper decile threshold comes from all truth triples in each window.

| Latest round | Triples | Median second difference error (µm) | Gain | Upper decile gain |
|---:|---:|---:|---:|---:|
| 0 | 714,656 | 2.10 | 0.997 | 0.997 |
| 1 | 13,311 | 2.88 | 0.990 | 1.001 |
| 2 | 10,683 | 3.31 | 0.956 | 0.948 |
| 3 | 5,645 | 2.41 | 0.940 | 0.969 |
| 4 | 1,479 | 2.46 | 0.924 | 0.931 |

The populations differ. This trend is consistent with motion gates favoring nearly linear continuation, but does not establish the cause. Next, mask known interior points on complete tracks, vary prediction gates on identical triples and compare with direct ray fits using truth-assigned detections. Measure acceptance by true acceleration and separate selection bias from coordinate error. Investigate camera 3 with depth-resolved residuals and independent visibility controls. Repeat on fresh longer sequences before integration.

## Reproduction

Activate the repository environment. Use the same sibling calibration, stored target and blind reconstruction folders as Stage 10. From the feature worktree run

```sh
mkdir -p ../ledger11
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.link_ledger ../ledger11
python -m scripts.holistic.tracklet_trial ../ledger11
python -m scripts.holistic.extension_depth ../ledger11
python -m scripts.holistic.extension_noise ../ledger11
```

The depth table repeats the full eight-round timing for every prefix. The trial table measures separate two-round variants. Aggregate CSVs are included. Raw experimental data remain external.
