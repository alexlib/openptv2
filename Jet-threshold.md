# Stage 26 | Do the extra jet links predict measured motion?

Research pilot on four-camera jet sequences 6 and 7, frames 53–97 inclusive, 44 transitions each. Use the [Stage 25](Fast-recovery.md) calibration and configuration, varying the reconstruction peak floor in OpenPTV3 and the tracer threshold in OpenLPT. Equal numeric thresholds leave differences in detection, search volume and processing. No ground truth is available.

## Yield and evidence

Count adjacent links in contiguous segments of five or more observations. Long means at least 20 observations. The last column counts boundary predictions supported by raw intensities in at least three cameras.

| Run | Links | Segments | Long links | Raw support |
|---|---:|---:|---:|---:|
| Conventional OpenPTV2 | 29,856 | 1,346 | 23,983 | 1,209/1,230 |
| OpenLPT 130 | 17,524 | 502 | 16,605 | 735/752 |
| OpenPTV3 130 | 17,347 | 998 | 12,951 | 678/687 |
| OpenLPT 90 | 52,337 | 1,470 | 49,980 | 2,193/2,260 |
| OpenPTV3 90 | 57,429 | 3,094 | 43,088 | 2,214/2,259 |
| OpenPTV3 55 | 178,283 | 8,262 | 144,108 | 6,741/7,242 |

Stage 25 shared 13,560 links between OpenPTV3 55 and OpenLPT 130. This covers 77.4% of OpenLPT and 7.6% of OpenPTV3. Match positions one-to-one within 0.1 mm on both frames with consistent segment IDs. At 90 the two methods share 38,457 links. Conventional OpenPTV2 shares 22,834 with OpenLPT 90 and OpenPTV3 55 shares 41,584.

Extrapolate one frame into 52 and 98 from the outermost observation and the velocity over two intervals. In each camera require a 3 by 3 maximum at least 15 intensity levels above the median on a square ring of radius four pixels. This test uses original TIFFs and allows shared pixels. Among 5,429 OpenPTV3 55 endpoints with no OpenLPT 90 segment position within 0.1 mm at the observed boundary, 4,936 pass, versus 2,691 with no motion, 1,345 with reversed displacement and one shifted eight pixels horizontally. By sequence the prediction passes 2,367/2,584 and 2,569/2,845. In the other direction 386/445 OpenLPT 90 endpoints without nearby OpenPTV3 55 positions pass.

A separate detector check assigns each peak to at most one prediction per camera within 1.5 px. For OpenPTV3 55, 165,458 links have peaks in the same three or more cameras at both ends versus seven shifted. This reuses detection information. Only 1,302 links belong to segments with a 3D bounding box diagonal under 0.1 mm. Slow tracers can also meet that criterion. Boundary predictions favor surviving tracks, can count both ends, share calibration and cannot rule out internal identity switches or coherent ghosts. No precision estimate follows.

## Does lowering the threshold help the same particles?

Intersect OpenLPT 90 link IDs (segment and time) matched by both OpenPTV3 settings. Count those belonging to long segments in each run.

| Sequence | Shared | OpenPTV3 90 | OpenPTV3 55 | OpenLPT 90 |
|---|---:|---:|---:|---:|
| 6 | 18,515 | 16,892 | 18,329 | 17,875 |
| 7 | 19,826 | 18,087 | 19,541 | 19,416 |
| Total | 38,341 | 34,979 | 37,870 | 37,291 |

Lowering the floor improves continuity on the common subset in both sequences. The subset selects easy links and long segments can contain wrong joins. Next, admit faint detections selectively between strong segments with reciprocal prediction and exclusive peak use. Test switches on labeled tracks and withhold interior frames on the jet.

## Timing and reproduction

OpenLPT 90 took 45.43 and 49.49 s. Serial OpenPTV3 90 took 5.35 and 5.89 s with partial workload overlap and repeated in 3.91 and 4.39 s with identical arrays. Treat these as pilot times given cache, threading, workload and output differences. OpenLPT 55 was not run.

Use the Stage 25 sibling directories and environment. The script writes per-sequence audit.csv and prints the common cohort counts. In the CSV, far compares OpenPTV methods to OpenLPT 90 and OpenLPT methods to OpenPTV3 55. Long reference counts use OpenLPT 90.

```sh
mkdir ../audit26
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.jet_threshold ../audit26 /tmp/openptv3-stb/build/OpenLPT
python -m scripts.holistic.jet_audit26 ../audit26
python -m pytest -q tests/unit/test_jet_audit26.py
```
