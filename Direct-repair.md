# Stage 30 | Opt-in repair from compact targets

The direct jet research pipeline now accepts bridge_radius. The default remains off. The fit gate uses 0.075 mm, five positions per flank, mutual proposals, local image offsets and at least two exclusive matches in each missing frame. The 0.25 px synthetic guard is not applied to jets. The offset adjusts the search only. The 3D gap stays explicitly interpolated. This is an offline 45-frame pilot, outside the GUI and production Zarr workflow.

## Real jet results

Sequences 6 and 7, 53–97 inclusive. Totals below pool both sequences. Long means at least 20 measured observations. Count only links with two originally observed endpoints.

| Peak floor | Search radius | Joined gaps | Interpolated positions | Original long links | Repaired long links | Gain |
|---|---:|---:|---:|---:|---:|---:|
| 90 | 0.75 px | 547 | 1,252 | 43,088 | 47,096 | 9.30% |
| 55 | 1.50 px | 1,098 | 2,520 | 144,108 | 152,462 | 5.80% |

Long-link gains indicate continuity. They do not increase the number of measured positions. For the two runs combined, every original position and adjacent link survived exactly. All four raw arrays equal the frozen Stage 25/26 arrays. All four repaired arrays repeated exactly. A counted second run opened TIFF images 720 times across four cases of 45 frames and four cameras, as expected without rereading images.

Serial elapsed time per sequence including repair and output ranged from 3.21 to 3.56 seconds at 90 and 5.69 to 6.68 seconds at 55. The extra stage including its file write took 0.23 to 0.38 seconds. Timing varies with caching and system load. No equal-quality OpenLPT timing claim. Compact targets are kept for the full window.

Use 90 and 0.75 px for the next development baseline. It gives the tighter search and broader OpenLPT coverage. Floor 55 is useful for high yield, but only 27 of 1,098 joins have both endpoints covered by OpenLPT 90. The main remaining uncertainty is the identity of faint particles.

## Reproduce

Use the Stage 25/26 sibling caches and activated environment. Supply a fresh destination. The benchmark checks every original observation and adjacent link.

```sh
mkdir ../direct30
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.direct_bridge ../direct30
```

For a single sequence in an existing fresh directory use the Python API.

```python
from pathlib import Path
from scripts.holistic.fast_pipeline import run
run(Path("../direct30").resolve(), 6, 53, 45, floor=90, bridge_radius=0.75)
```

The original five-column output is unchanged. The additional .bridged.npy has new segment IDs, frame, x, y, z and a final interpolation flag. Never treat inserted rows as direct velocity or acceleration measurements. Reusing the same destination overwrites that configuration's outputs.

[Initial measurements](scripts/holistic/direct_results/first.csv) · [Repeat](scripts/holistic/direct_results/repeat.csv) · [Acceptance tests](Bridge-guard.md)
