# Seven-line localization for OpenPTV3

[Measurements](scripts/holistic/stream_results/) · [C kernel](scripts/holistic/stream_peaks.c) · [Python interface](scripts/holistic/stream_peaks.py)

## Paired replay

Apple Silicon CPU, native C prototype and installed OpenPTV2 main 868114e1. OpenPTV2 uses its configured detection_image and target_recognition including high-pass. Input is the same decoded uint8 data. Measured from dispatch to returned target arrays, including output copy for the prototype. Excludes TIFF decode, transfer, correspondence, tracking and storage. The two detector outputs have different fields and counts. Four threads use a shared pool, one task per camera. There is no claim that both libraries scale equally or that this is the fastest possible OpenPTV2 configuration.

Real February 15 jet recordings, 2304 × 1720, frame 52 warm-up, 53–98 measured. Alternate method order. Verify per-camera counts against serial runs. Wide centroid with peak minimum 55 and local contrast 15. Four-camera elapsed time in ms.

| Sequence | Nominal deadline | OpenPTV2 median / p95 | Prototype median / p95 | Prototype maximum |
|---|---:|---:|---:|---:|
| 6 | 10.00 | 22.27 / 23.15 | 2.21 / 2.42 | 2.53 |
| 7 | 6.67 | 22.59 / 23.25 | 2.27 / 2.42 | 2.70 |

This is a short CPU replay. Serial wide detection alone took 6.97 ms median in Sequence7, exceeding its 6.67 ms budget. Parallelism matters. The archived serial paired.csv used the initial 5×5 version at 3a45ef40. Its jet medians were 27.61 and 27.76 ms for OpenPTV2 versus 5.89 and 5.90 ms for the prototype. The newer tiers.csv tests both centroid widths. Timings vary with machine load.

## What survives

One-to-one matches within 1 px. Four-view references are original OpenPTV2 image coordinates used in four-camera reconstructions. Faint references are previously selected wide centroids from the omitted third camera. Neither provides absolute experimental truth. The faint reference and wider centroid use related estimators. These are individual 2D observations, not complete four-view matches or links.

| Sequence | OpenPTV2 detections per image | All peaks | Strong peaks | Four-view retention all / strong | Faint retention all / strong |
|---|---:|---:|---:|---:|---:|
| 6 | 537 | 2414 | 795 | 95.26% / 95.22% | 99.90% / 38.49% |
| 7 | 573 | 2528 | 867 | 94.66% / 94.55% | 99.96% / 44.97% |

Restricting stereo seeds to peak ≥90 removes approximately two thirds of the candidates, with little additional loss against the four-view reference. Keep weak records available for projected queries. This proposed CPU policy is untested in tracking. Against the earlier 5×5 prototype, the 7×7 centroid improved all-peak retention from 91.53% and 91.01%. In the earlier narrow test, shifting the faint reference by 8 px horizontally or vertically produced 11 or 7 matches of 2975 and 4 or 16 of 2553.

On synthetic test_STB frames 78–90 (52 images), compare against all 622,079 rendered centers at 1 px with log peak coordinates, threshold 50 and contrast 20. OpenPTV2 detected 88.83% and the prototype 93.69%. Matched fractions of outputs were 98.59% and 100% respectively. Gaussian rendering and a maximum blend favor peak interpolation. These numbers say nothing about 3D identity.

## Interface and limits

Seven raster lines require 16,128 pixel bytes per jet camera. The C kernel reads rows in order, inspecting a 3×3 maximum with deterministic tie handling and a four-corner background. Border centers within three pixels of an edge are skipped. A log lookup table gives peak offsets. Positive background-subtracted moments give a second center. Each 16-byte native-endian record contains two unsigned 32-bit peak coordinates in 1/256 px, two signed 16-bit centroid offsets at the same resolution, and four bytes for peak, background, area above half contrast and flags (saturation, center discrepancy over 0.5 px, strong). The strong flag is a jet heuristic. Pixel centers use i+0.5. All peaks require about 1% of raw jet bytes before headers, versus 17.1% on dense synthetic images.

The wrapper accepts contiguous rows or strips. It clears its line buffer after a frame and retains no input reference. Replay supplies full decoded images for convenience. The bounded output workspace holds 32,768 records per camera plus a returned copy. Excess peaks are counted and discarded in raster order. No overflow occurred in the measured runs. Production transport still needs camera ID, timestamp, frame number, count, overflow status and backpressure. This is CPU code with floating-point arithmetic. Hardware realization, fixed-point equivalence and sustained acquisition remain open.

## Repeat

Use the installed OpenPTV2 environment, local benchmark and jet stores and volume_trials prepared in the earlier experiments. The folder name below places results beside those inputs. Compile the Python wrapper and native library from matching revisions.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../stream_repeat
mkdir -p "$out"
clang -std=c11 -O3 -Wall -Wextra -Werror -shared -fPIC scripts/holistic/stream_peaks.c -o "$out/peaks.so"
for stage in bench compare tiers parallel
do
  python -m "scripts.holistic.stream_$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_stream_peaks.py
```
