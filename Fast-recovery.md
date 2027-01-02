# Stage 25 · Faster conflict recovery and direct jet timing

[Measurements](scripts/holistic/fast_results/) · [Stage 24](Conflict-recovery.md)

**Decision.** Keep the indexed graph and concurrent camera reader in the experimental pipeline. The next bottlenecks are stereo matching and pair search. Accuracy on the jet remains unresolved.

## Equivalence

Index unique combinations of frame and target IDs once. Use integer neighbor and claim arrays to identify branches and contested observations. Preserve every accepted node. Only unprotected fixed-pair windows whose other views are inside the image need an absence test. Reuse projections from geometric screening and look up each shared node once per camera. Recompute the graph with rejected windows masked.

Across 29 Stage 24 cases, 277,746 five-frame proposals produced identical keep masks and identical initial and final edges. Only 72,665 proposals were unprotected before further visibility and camera checks. The prior evidence and graph code took 10.95 seconds summed over cases and the indexed path took 1.42 seconds (7.7×). This measures only the recovery step on frozen proposals. The optimized path assumes screen projections are already available. The reference recomputes them as in Stage 24. The improved execution preserves the previous synthetic link result by construction. No new synthetic recall claim is made.

## Direct timing on frames 53–97

| Sequence | Conventional OpenPTV2 | OpenPTV3 serial | OpenPTV3 concurrent mean | OpenLPT |
|---|---:|---:|---:|---:|
| 6 | 3.43 s | 5.91 s | 5.10 s | 16.62 s |
| 7 | 3.37 s | 6.46 s | 5.68 s | 16.84 s |

Each run reads 180 TIFFs. The serial and concurrent versions of the new pipeline saved identical track arrays in both repetitions per sequence. Four workers each own a detector and prefetch at most one more frame per camera. Only compact records are passed to tracking. Stereo runs on alternate frames. Concurrent throughput was about 8–9 four-camera frames per second, below the nominal 100 and 150 fps acquisition rates.

These are exploratory wall times, with single runs for the references and serial version, differing output formats, cache state and thread counts. OpenPTV2 uses conventional detection and bidirectional two-phase tracking with Zarr output. OpenPTV3 saves contiguous tracks of five or more observations as NumPy arrays and skips intermediate Zarr. OpenLPT uses the existing polynomial conversion and six-thread CLI preset at threshold 130. CLI timing excludes configuration generation and calibration conversion. Detection settings and search volumes differ. OpenPTV3 uses peak 55 and contrast 15 for reconstruction and contrast 7 for supplemental evidence. One parallel run overlapped a verification task. No equal-quality speedup is established.

## What agrees with OpenLPT?

Keep contiguous runs of at least five positions in each output. Match 3D positions one-to-one within 0.1 mm and require the same reference identity on both adjacent frames.

| Sequence | OpenLPT links | OpenPTV2 links | OpenPTV2 common | OpenPTV3 links | OpenPTV3 common |
|---|---:|---:|---:|---:|---:|
| 6 | 8,258 | 14,427 | 6,197 | 85,963 | 6,262 |
| 7 | 9,266 | 15,429 | 7,226 | 92,320 | 7,298 |

The gain in common links is 137. Shifting OpenPTV3 by 1 mm in x gave one common link. The large number of additional links warrants a matched-density comparison and controls for stationary background and coherent ghosts. Agreement is not precision.

## Previously unused interval for Stage 24

Sequences 8–10 lacked raw four-camera folders here. Use frames 46–52 of sequences 6 and 7, between the prior windows. These short intervals share the same experiments and calibration. Full-camera recovery gained 40 and 116 links respectively over the initial assembly. In eight separate rotating omissions, reserve peaks for the prior reconstructions and initial assembly before matching additions within 1.5 px. Of 1,794 added positions, 969 had an exclusive held-out match versus three shifted by 8 pixels. These checks do not identify individual trajectories.

## Reproduction

Use the Stage 24 environment and sibling caches. Supply the OpenLPT executable path. Use a new output directory. The reference script prints the baseline timings.

```sh
mkdir ../fast25
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.fast_reference ../fast25 /tmp/openptv3-stb/build/OpenLPT
python -m scripts.holistic.fast_pipeline ../fast25
python -m scripts.holistic.fast_pipeline ../fast25 parallel
python -m scripts.holistic.fast_compare ../fast25
python -m scripts.holistic.fast_verify ../fast25
python -m pytest -q tests/unit/test_fast_graph.py
```
