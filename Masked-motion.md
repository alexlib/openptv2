# Stage 13 · Which accelerations do we lose?

**Decision, 1 January 2027.** Keep the Stage 12 gate. Prediction gates select against strong accelerations. Relaxation helps on masked complete tracks but increases identity errors on natural gaps. No production changes.

[Tables](scripts/holistic/mask_results/) · [Stage 12 protocol and data](Link-recovery.md)

## Controlled replay

Use each of the six synthetic windows from both ends. Keep the first three Stage 10 positions as seeds and remove all 3D points, links into the hidden frames and target reservations there for the following four frames. Replay the measured 2D targets. The seeds were reconstructed offline and may have used future information. This is a conditional experiment on easy tracks. For scoring, require a correct seven-position original chain, then count how often the replay preserves that identity throughout. Use one-to-one 0.03 mm matching. The two directions can observe the same particle.

At step four, 123,822 paths are eligible. Of those, 11,753 belong to the top decile of true second-difference magnitude over all particles at that time. Vary only the 3D prediction tolerance. Keep the camera search radius at 1 px. The selective variant doubles the normal tolerance only with three or more views and residuals below 0.35 px in every contributing view.

| Synthetic tolerance | Complete recovery | Top decile recovery | Gain on accepted paths | Gain on identical triples |
|---|---:|---:|---:|---:|
| 10 µm | 80.37% | 59.56% | 0.967 | 0.967 |
| 20 µm | 96.25% | 92.90% | 0.989 | 0.976 |
| 40 µm | 99.44% | 99.29% | 0.998 | 0.976 |
| Selective | 98.91% | 98.28% | 0.998 | 0.976 |

At normal tolerance the top-decile deficit appeared in all 12 directional blocks (2.47–4.73 percentage points). On the same 99,498 accepted triples, normal and wide gains differed by about 0.0002. Even the original measurements had gain 0.969 on that subset. Direct ray fits to truth-associated targets gave 0.975. This supports a selection effect. It does not explain the entire decline on natural gaps.

Gain uses the Stage 12 definition. Sum each dot-product column and divide by summed energy. For gain only, require available reference fits at all three times. Reference fits use one-to-one associations of rendered projections with targets within 1.5 px, at least two views. Overlaps can still corrupt these fits. Acceptance counts precede reference filtering and repeat across the two sample labels. The squared error columns are sums in square millimeters.

## Natural gaps, four rounds

| Gate | Correct links | Switches | Unmatched | Round-four gain | Round-four p99 error (µm) | Omitted-camera jet hits / added points |
|---|---:|---:|---:|---:|---:|---:|
| Tight | 812,376 | 111 | 1,505 | — | — | 36,770 / 50,613 |
| Normal | 818,205 | 111 | 1,523 | 0.924 | 20.59 | 54,955 / 77,658 |
| Wide | 819,816 | 119 | 1,610 | 0.937 | 31.38 | 60,856 / 87,938 |
| Selective | 818,675 | 113 | 1,525 | 0.877 | 22.68 | 54,963 / 77,670 |

The jet tolerances are 0.0325, 0.065 and 0.13 mm. The rotated holdouts use the Stage 12 reservation rule. Counts are totals across separate runs and differences are net changes. Jet support does not establish identity. Round-four natural triples are different populations (1,479 normal, 1,609 wide and 1,504 selective). Gain close to one can coexist with large errors. No tight-gate derivative run was made.

**Next test.** Separate natural two-view cases by ray intersection angle and localization uncertainty. Test whether a gate scaled by triangulation covariance can recover fast changes without accepting poorly constrained motion along the weak axis. Compare the same identities under matched switch budgets and report extreme errors as well as gain.

## Reproduce

Use the Stage 12 environment and sibling data folders. From the worktree run

```sh
mkdir -p ../mask13
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.masked_motion ../mask13
python -m scripts.holistic.tracklet_trial ../mask13 gates
python -m scripts.holistic.tracklet_trial ../mask13 rescue
python -m scripts.holistic.extension_noise ../mask13 wide
python -m scripts.holistic.extension_noise ../mask13 rescue
```

The normal derivative reference is in the Stage 12 noise table.
