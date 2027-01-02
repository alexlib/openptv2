# Stage 29 | Which interruptions justify a connection?

Use Stage 27 broad mutual proposals. Fit a quadratic to ten positions, five on each side. The score in mm is the distance between fitted and linear midpoints plus three times the square root of the sum of squared 3D fit residuals divided by seven. This heuristic measures departure from smooth motion. It is not a probability. Retain linear interpolation and flag every inserted point.

## Synthetic replay

Gate at 0.03 mm. The optional image guard requires median nearest target distance at most 0.25 px over both endpoints and gap projections in all cameras, excluding misses beyond 1.5 px. This diagnostic grants no ownership. Protect existing observations and reassign labels one-to-one within 0.03 mm for each surviving set separately.

| Starting tracks | Stage 27 fixed correct / added | Fit correct / added | Fit with guard correct / added |
|---|---:|---:|---:|
| Conventional 100 frames | 74,002 / 74,030 | 69,738 / 69,751 | 69,333 / 69,333 |
| Holistic 100 frames | 51,719 / 51,739 | 51,768 / 51,775 | 51,508 / 51,508 |
| OpenPTV3 six short windows | 1,423 / 1,423 | 1,523 / 1,523 | 1,447 / 1,447 |

All use the same synthetic experiment. Thresholds were explored on these data. Zero observed errors cannot establish zero risk. The holistic switch at frame 83 appears to involve two unresolved particles. The inferred position lies 0.0261 and 0.0267 mm from their labeled positions. Four-camera support alone missed this ambiguity. Do not transfer the 0.25 px guard to jets without recalibration.

## Natural gaps in jet sequences 6 and 7

Use a 0.075 mm fit threshold scaled by the ratio of the original motion search tolerances. Apply the motion gate before allocating evidence. Independently rerun with strong detections only and with the full compact target list. Reserve existing observations by nearest exclusive peak within 1.5 pixels. Compute the Stage 28 local correction from these assignments. Require two exclusive peaks at each missing position. Simultaneous competitors can still block each other even if one fails at a later frame. No reassignment of those contested peaks yet.

| Floor | Radius | Fit without offsets | Fit with offsets | Measured links in long segments with offsets | Full OpenLPT agreement / both ends covered |
|---|---:|---:|---:|---:|---:|
| 90 | 0.75 | 529 | 547 | 47,096 | 126 / 127 |
| 90 | 1.50 | 545 | 548 | 47,096 | 126 / 127 |
| 55 | 0.75 | 941 | 1,035 | 151,863 | 24 / 24 |
| 55 | 1.50 | 1,098 | 1,098 | 152,462 | 27 / 27 |

Counts use full compact detections. At 90 and 0.75 px the independent strong-only run accepted 379 versus 547 pooled. Long segments require 20 measured positions and only originally measured adjacent links contribute. Agreement is conditional on OpenLPT coverage. All 64 natural-gap comparisons reversed the direction of pairing and evidence assignment without changing accepted pairs, using the same reserved peak sets.

Run after Stage 27 in the activated environment.

```sh
mkdir ../guard29
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.bridge_guard ../guard29
python -m scripts.holistic.bridge_local ../guard29
python -m pytest -q tests/unit/test_bridge_guard.py
```

[Label replay](scripts/holistic/guard_results/guard.csv) · [Jet ablations](scripts/holistic/guard_results/natural.csv). The ms field combines proposal generation, motion scoring, peak preparation and acceptance, excluding merging and I/O.
