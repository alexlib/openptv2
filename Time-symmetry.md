# Stage 6 · Time reversal and particle identity

1 January 2027 · [Measurements](scripts/holistic/symmetric_results/) · [Stage 5](Ghost-competition.md)

**Experimental decision.** Keep the symmetric selector available for research. All six windows reproduced the same physical bridge assignments in reverse order, including intermediate target IDs and exact fitted coordinates before segment filtering. Identity errors persist even with perfect reversal. Production defaults remain unchanged.

## Selection

Stage 5 uses the two-phase tracker's forward-first merge. It lets backward proposals claim only free endpoints. Stage 6 runs the same unidirectional proposal generator in both orders and takes the deduplicated union before assigning intermediate detections. Each bridge connects two anchor observations two frames apart. Its midpoint predicts the center in each camera. The Stage 5 reward and selective refinement remain unchanged.

Connect proposals sharing either bounding anchor on the same side or a candidate camera peak. Within each center frame, jointly select disjoint endpoint pairs and three- or four-view subsets. Allow rejection. Order candidates by projected midpoint to break score ties independently of time direction. Abstain on groups with indistinguishable projected midpoints. Groups up to five use exact enumeration. Larger groups first assign nearest peaks and then resolve endpoint conflicts by total retained reward. Rejecting all large groups initially cost 94 correct links on frames 78–90. The fallback removed that loss. This is local optimization with motion history in the proposals. It does not optimize the entire trajectory jointly.

## Synthetic results

Use 0.4 mm anchor search, 1.5 px target radius, 0.03 mm one-to-one truth matching and segments with at least five observations. Each window has 150,000 possible adjacent links. Frames 13–25 were reconstructed from TIFFs for this comparison. Both windows informed development and should be treated as exploratory.

| Frames | Selector | Correct links | Switches | Unmatched | Reversal differences | Acceleration gain |
|---|---|---:|---:|---:|---:|---:|
| 78–90 | Stage 5 | 127,441 | 26 | 245 | 8 | 0.97991 |
| 78–90 | Stage 6 | 127,447 | 26 | 243 | 0 | 0.97983 |
| 13–25 | Stage 5 | 125,622 | 20 | 218 | 23 | 0.98504 |
| 13–25 | Stage 6 | 125,631 | 20 | 215 | 0 | 0.98485 |

On frames 13–25 the stored OpenPTV2 baseline obtained 95,964 correct links and the streaming full-stereo run obtained 110,015. They differ in detection and tracking settings. Only the Stage 5 to 6 comparison isolates selection. Acceleration gain uses the [Stage 5 second-difference statistic](Ghost-competition.md) on each method's correctly paired anchors. The top decile gave 0.9702 and 0.9782 in Stage 6. This check does not establish spectral fidelity.

### Which disagreements matter?

Compare Stage 5 forward and reversed catalogs by anchor indices and exact center target tuple. Label only the two anchors against truth, independent of the fitted center. These are bridge endpoint identities, distinct from the adjacent-link counts above.

| Subset across windows | Same identity | Different | Unmatched |
|---|---:|---:|---:|
| Both orders | 126,480 | 42 | 250 |
| Only one order | 20 | 8 | 3 |
| Only one order and retained by Stage 6 | 16 | 2 | 1 |

Disagreement flags risky cases. Rejecting all disputed bridges would discard 20 genuine endpoint pairs. Of the 44 selected bridges with mismatched anchor IDs, 42 were already common to both orders. Those shared errors are the main next target.

## Real jet data

Use a 1.3 mm anchor search on Sequences 6 and 7. Counts below measure bridge tuples on segments of at least five observations.

| Sequence | Frames | Stage 5 | Stage 6 | Reversal differences before → after |
|---|---|---:|---:|---:|
| 6 | 1–45 | 35,912 | 35,947 | 84 → 0 |
| 7 | 1–45 | 37,366 | 37,400 | 56 → 0 |
| 6 | 53–97 | 34,429 | 34,472 | 72 → 0 |
| 7 | 53–97 | 36,793 | 36,812 | 32 → 0 |

Combined segment count fell from 11,990 to 11,951. Total single-pass in-memory tracking and filling took 2.33 and 2.20 seconds respectively. These single timings exclude image handling, stereo, scoring and storage. No speedup claim.

Separately, rotate an omitted camera before reconstruction on frames 1–45. Among 208 added three-camera bridge tuples, 170 had exclusive center support within 1.5 px in the omitted camera. Shifting predictions horizontally by 8 px gave three hits. Both removed bridges had support. Total confirmations rose from 171,509 to 171,676 including changes to exclusive matches. Physical particles may repeat across folds. This does not validate individual four-camera additions or measure the jet ghost fraction.

## Reproduce

Activate the compiled environment in the feature worktree. Reuse the Stage 5 stores and calibration folders. The first command creates a fresh synthetic store and requires a new destination, original test_STB images, baseline targets and compiled peaks detector. Skip it when that store exists.

```sh
python -c 'from pathlib import Path; from scripts.holistic.stream_truth import run; run(Path("../sym6_stb"),list(range(13,26)))'
mkdir -p ../sym6b
python -m scripts.holistic.symmetric_trial ../sym6b
python -m scripts.holistic.symmetric_identity ../sym6b
python -m scripts.holistic.symmetric_blind ../sym6b
```

**Next test.** Mask the contested bridge and estimate velocity independently from the two flanking track sections. Evaluate the original and alternative pairings symmetrically, including abstention. Measure how many of the 42 shared switches have sufficient neighboring observations and how many genuine high-acceleration trajectories would be disrupted. Freeze thresholds before a new window.
