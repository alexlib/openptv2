# Stage 31 | Does a camera correction transfer across recordings?

Freeze mutual partners before opening gap frames. Require exclusive nearest peaks within 0.5 pixels in three cameras on every missing frame. The wide test uses 1.5 px. Cost includes every prediction with misses charged 1.5 px. These are conditional image predictions, not identity accuracy.

Fit a robust quadratic from 3D position to two image residuals per camera on sequence 6 frames 53–97. Reserve targets by nearest projection, iteratively downweight residuals above 0.2 px and cap predicted corrections at 1.5 px. Compare to the componentwise median over five observed frames on each flank. All use the same quadratic trajectory predictor.

| Recording | Selected | Uncorrected | Transferred 3D field | Local | Local wide |
|---|---:|---:|---:|---:|---:|
| 7 | 1,461 | 880 | 1,084 | 1,329 | 1,444 |
| 8 | 486 | 75 | 80 | 266 | 432 |
| 9 | 417 | 17 | 14 | 217 | 367 |
| 10 | 479 | 50 | 38 | 276 | 449 |

Sequence 7 uses the three Stage 28 splits with TIFF peak detection. Its 2D quadratic field reaches 964. The calibration uses earlier frames of sequence 6, so the reverse check in the CSV is secondary. Sequences 8–10 use archived camera coordinates, a different detection pipeline. Reconstruct two independent 13-frame flanks using alternate-frame stereo and symmetric tracking, withholding the middle five frames. Take five evenly spaced windows in each recording. Ignore all stored linkages. A horizontal eight-pixel shift passes zero of the 1,382 paths. No inference about the reason for the domain difference is possible from these tests alone.

Keep the calibration unchanged. Local residuals are more reliable than a transferred field in all four recordings. Wide local coverage on 8–10 is 1,248 versus 1,229 uncorrected. Most of the gain is subpixel agreement.

Use existing Stage 28 caches, jet_cal and jet_dec28 compact recordings in the activated environment.

```sh
mkdir ../field31
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.field_trial ../field31 collect
python -m scripts.holistic.target_transfer ../field31 collect
```

[Sequence 6 and 7 comparisons](scripts/holistic/field_results/results.csv) · [Additional recordings](scripts/holistic/field_results/transfer.csv)
