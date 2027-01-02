# Stage 28 | Predicting through an unseen interval

For each jet sequence 6 and 7 track the two sides independently at floor 90. Freeze reciprocal pairs as in Stage 27, extending maximum gap to seven for the last test. Keep only exact boundary pairs. The three missing intervals are 74–76, 20–24 and 44–50. The seven-frame interval was checked after choosing the quadratic with five observations per flank and full local offset. All intervals share calibration and experiments. They are held out of the respective reconstruction, not fresh experiments.

Project the last five observed points on the left and first five on the right. For each track and camera collect exclusive nearest peak minus projected coordinate within 1.5 pixels. Take the componentwise median if at least four samples exist, otherwise use zero. Predict a 3D curve by least squares and add this camera-specific vector only to the projected search position. No calibration files or 3D coordinates are adjusted by the offset. The trial reads compact targets from the raster detector and checks that reversed inputs yield exactly reversed predicted positions and identical offsets.

Count pairs with at least three exclusive peak matches within 0.5 px on **every** missing frame. The global control uses the per-camera median of all track offsets. The shuffled control transfers each track's four offsets together using a seeded permutation.

| Gap | Selected | Linear | Quadratic | Global + quadratic | Shuffled + quadratic | Local + quadratic |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 904 | 580 | 598 | 628 | 423 | 849 |
| 5 | 921 | 495 | 531 | 567 | 345 | 832 |
| 7 | 909 | 433 | 506 | 525 | 315 | 790 |

At the looser 1.5 px radius, linear to local quadratic changes 893 to 894, 908 to 911 and 895 to 900. This is mainly a more accurate image prediction on already selected paths. No identity or 3D accuracy claim follows. Persistent residuals could include calibration, localization and reconstruction biases. A smaller search radius might reduce ambiguity and must be tested on competing candidates.

Stage 27 clarification. Counting only original adjacent observations in repaired segments with at least 20 measured positions gives 43,088 to 46,999 at 90 and 144,108 to 152,269 at 55. The larger published gains include interpolation. The earlier strong-only count used winners of a pooled search. It was not an independent run.

Use Stage 27 caches, including the split runs. Run in the activated environment.

```sh
mkdir ../curve28
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.curve_trial ../curve28 split
python -m pytest -q tests/unit/test_curve_trial.py
```

[All variants](scripts/holistic/curve_results/curve.csv)
