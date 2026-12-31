# Stage 2 • Temporal selection of weak targets

31 December 2026 · [Stage 1](Target-stereo.md) · [Measurements](scripts/holistic/promotion_results/) · [Selection code](scripts/holistic/stream_motion.py)

## Decision

Keep the strong-seed plus confirmation method for speed. A bounded three-frame ranking is useful for obtaining additional supported links. The current implementation spends more time than the strong-seed baseline and offers no real-time guarantee. No GUI defaults changed.

## Evidence for the additional links

Use the same 46 synchronized frames (53–98) in each jet recording. Keep adjacent links in runs of at least five observations. Match all-peak and strong-plus-confirmation tracks one to one within 0.1 mm per frame. Require the same counterpart ID at both ends. Unmatched all-peak links include reassignments and small coordinate shifts, so the count exceeds the net yield increase.

Repeat stereo and tracking from scratch with each of the four cameras absent in turn. Use triples only. Match these blind tracks to the all-peak links as above. Project into the unused camera and require exclusive targets within 1.5 px at both ends. Repeat with offsets of eight pixels along each image axis. Count each all-peak link only once across rotations.

| Evidence | Sequence6 | Sequence7 |
|---|---:|---:|
| Additional all-peak links | 49,191 | 53,098 |
| Rebuilt by at least one triple | 44,949 | 49,122 |
| Supported in an omitted view | 24,116 | 29,126 |
| Supported in two or more rotations | 20,982 | 25,993 |
| Weak at both ends in a supporting view | 22,890 | 27,899 |
| Shifted controls, horizontal / vertical | 133 / 141 | 314 / 313 |

Of 102,289 extra links, 53,242 passed and 49,047 remain unresolved. The unresolved group includes 40,829 rebuilt without a fourth-view confirmation and 8,218 never rebuilt. A missing fourth observation is expected for some genuine three-view particles. The original all-peak selection used all four cameras. Rotations overlap. Evidence supports the presence of particles, without proving identity or giving a ghost rate. Counts are links rather than unique trajectories.

## Experiment and falsification

Keep only three frames of target records. For each weak peak consider the four nearest neighbors within 22 px in each adjacent frame. Require the norm of the second difference to be at most 1.5 px. First and last frames use strong seeds only. Weak peaks that do not seed stereo can still confirm a triple. The selection is symmetric under time reversal, with one frame of latency.

The initial rule accepted nearly every coherent peak. Comparing against the same number of brightest weak peaks, it produced 61,950 vs 62,401 links on Sequence6 and 69,243 vs 67,945 on Sequence7. Among the 53,242 supported extra links the difference was just 47 (50,250 vs 50,203). A simple motion test alone had little advantage on these recordings.

Cap promotion at 600 per camera per interior frame. Rank coherent triples by the maximum of previous peak + twice the central peak + next peak. Compare with the top 600 current-frame weak peaks. Average seed counts were equal within each sequence. These are exploratory follow-up tests on the same sequences.

| Sequence | Rule | All links | Supported extra links retained | Seconds |
|---|---|---:|---:|---:|
| 6 | Current brightness | 41,210 | 14,302 | 4.88 |
| 6 | Temporal ranking | 42,335 | 14,947 | 5.06 |
| 7 | Current brightness | 42,884 | 15,676 | 4.67 |
| 7 | Temporal ranking | 44,270 | 16,635 | 5.05 |

Temporal ranking recovered 1,604 more supported extra links at the same candidate budget. Support counts concern only matches to the audited extra set. Selection costs about 7.1–7.5 ms per synchronized set versus 0.24–0.25 ms for brightness. Timings include image reads through Zarr linkage output, one run per setting. Stage 1 confirmation took 3.96 and 3.89 seconds. Stage 1 conventional took 4.72 and 4.38 seconds.

## Known identities

Create records from rendered coordinates for every fifth test_STB identity on frames 78–90, add 0.08 px Gaussian coordinate noise and persistent identity-dependent brightness with independent fluctuations. Repeat with 1,500 additional independent random weak records per camera per frame. The underlying measured coordinates are unchanged between runs. Use an 8 px search radius and 0.8 px second difference, the same 0.03 mm one-to-one scoring tolerance and 30,000 possible links. This is a controlled target-level stress test with 3D-only bidirectional tracking, separate from the original image benchmark.

| Rule | Recall without clutter | Recall with clutter | Precision with clutter |
|---|---:|---:|---:|
| Strong seeds | 41.84% | 41.84% | 99.81% |
| Brightness at motion count | 86.10% | 60.79% | 99.76% |
| Motion | 86.26% | 86.26% | 99.85% |
| Brightness cap | 61.90% | 51.92% | 99.79% |
| Temporal cap | 63.82% | 63.53% | 99.81% |
| All | 94.66% | 94.41% | 99.77% |

Independent clutter favors a motion filter. Persistent reflections and coherent false matches need separate tests. The next experiment should use the temporal calculation only around the brightness cutoff and compare supported links per second against simple brightness on a fresh interval.

## Reproduce

Use the Stage 1 environment, the compiled detector in ../loc_all and the original replay stores under ../stereo46. Use a new folder for this iteration. The audit scripts expect frames 53–98 and the Stage 1 directory name.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=../promotion_repeat
for stage in run budget blind unique truth
do
  python -m "scripts.holistic.promotion_$stage" "$out" || exit 1
done
python -m pytest -q tests/unit/test_stream*.py
```
