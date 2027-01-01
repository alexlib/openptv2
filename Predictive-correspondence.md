# Stage 10 · Predicting correspondence from the surrounding track

[Aggregate tables](scripts/holistic/predict_results/) · [Camera estimator](Ray-trajectory.md) · [Stage 8 recovery](Delayed-recovery.md)

**Decision.** Keep the predictive retry as an experimental option to preserve prior assignments. The full predictive pass with trimming is the stronger synthetic choice when precision is the priority. Leave automatic replacement of accepted centers off. None of these experiments establishes a reduction in identity switches or the real ghost fraction.

## What is held out

For a four-interval gap, use Stage 8's motion gates and unique endpoint pairs. Fit the Stage 9 fast camera model to three observations on each side. All three intervening frames are absent from that fit. Estimate each camera's residual scale from the observed flanks, clipping at three times the floor and adding two floor-level pseudo-observations. Use floors of 0.05 px on test_STB and 0.4 px on the jet. These scales are heuristic.

At each time and camera, reserve occupied targets. Enumerate free peaks within 1.5 px and solve sparse one-to-one matching across predictions, with squared distance normalized by camera scale and an abstention option at the search radius. Identical projected predictions abstain. The trimmed variant drops a view if its normalized distance exceeds both four and twice the second-smallest distance. Require two views at every missing time. Intersect measured rays and require each fit within 0.08 of the two-step search radius of its prediction. The parabolic variant uses two outer velocities with a constant acceleration assumption and fixed scales. The retry freezes every Stage 8 gap and its assigned peaks, then revisits only rejected proposals with trimming. This search is conditional on the surrounding tracker and existing target ownership. It cannot replace a wrong anchor pairing.

## Synthetic evidence

Six test_STB windows starting at 0, 13, 26, 39, 59 and 78. Each contains 13 frames and 150,000 possible adjacent links. One-to-one truth matching at 0.03 mm, segments of at least five observations. These reused blocks are exploratory. No tracking defaults changed.

| Method | Correct | Switches | Unmatched | Gap pass ms/window |
|---|---:|---:|---:|---:|
| Stage 8 | 783,833 | 111 | 1,486 | 54 |
| Predict | 784,096 | 111 | 1,487 | 104 |
| Predict and trim | 784,280 | 111 | 1,447 | 104 |
| Parabola and trim | 784,314 | 111 | 1,445 | 82 |
| Stage 8 plus retry | 784,337 | 111 | 1,498 | 54 + 73 |

The retry accepted 93 more gaps. All previously correct frame/identity pairs remained, with 504 additional correct pairs. Of the 516 extra scored links, 372 are newly inserted and 144 result from short fragments crossing the length cutoff. Precision moved from 99.7967% to 99.7953%. Full trimming reached 99.8017% but lost two previously accepted gaps. Timing is one replay in memory, excluding original tracking, stereo, scoring and reversal. Retry rebuilds proposals and target indexes, so narrowing the search did not save time.

## Real jet recordings

Sequences 6 and 7, windows 1–45 and 53–97. In separate tests rotate the excluded camera before stereo and tracking, reserve its detections for existing 3D points first, then require exclusive matches within 1.5 px on at least two of three recovered frames. The folds can repeat events. These are catalog-level differences. Individual new confirmations do not establish ground truth.

| Method | Four-camera adjacent links | Held-out confirmed gap instances | Shifted control |
|---|---:|---:|---:|
| Stage 8 | 296,810 | 7,166 | 9 |
| Predict and trim | 296,836 | 7,187 | 9 |
| Parabola and trim | 296,722 | 7,114 | 9 |
| Stage 8 plus retry | 296,868 | 7,226 | 9 |

The retry added 11 four-camera joins and took 78 ms extra per 45-frame window. It added 88 gap instances in the rotated tests. Trimming had no effect on jet results at the chosen floor. The synthetic advantage of the parabola did not transfer.

## Reopening existing centers

This is a separate Stage 6 test. Do not add its counts to gap recovery. Screen intervening points with three observations available on each side, using reprojection error or midpoint discrepancy. Exclude the center position and detections during the fit. Match released peaks and free targets with competition between flagged centers. Retain old assignments if a replacement conflicts with an unchanged one. The initial screen and track selection do use the original observations.

Across six synthetic blocks 28,895 replacements gained 320 correct links and lost seven. Unmatched links fell from 1,394 to 1,078 but adjacent switches rose from 105 to 108. The fixed graph means changes to these labels reflect position and association scoring, not repaired track topology. Only 72 positions changed across four full jet windows. The 16 rotated runs changed 19 positions with three net additional held-out hits. Broad reopening is too expensive for this return.

All variants checked reversal of assignment IDs. The center test also checked coordinates to 1e−9 and exclusive ownership. Stage 9 derivative accuracy has not been re-established for these changed assignments.

## Reproduction and next decision

Use the compiled environment and stores from Stages 8 and 9 in the feature worktree.

```sh
mkdir -p ../predict10
python -m scripts.holistic.predict_trial ../predict10
python -m scripts.holistic.center_trial ../predict10
python -m scripts.holistic.predict_retry ../predict10
```

Next, test **alternative endpoints** on short conflicts. Mask the contested connection and compare both permutations and abstention using flanking predictions. Score the lost and gained true identities, including ambiguous cases where an endpoint is absent. Reuse proposal and target indexes before considering an online implementation.
