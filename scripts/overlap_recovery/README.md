# OpenPTV3 experiment 1 — Repairing short gaps

**Correction to af31b289.** The synthetic renderer stamps stored coordinates at (x − 0.5, y − 0.5) in pixel-index space. The earlier visibility scorer omitted this shift. This changes event membership and connectivity counts. The candidate joins, endpoint labels and switch counts are unchanged. This rerun supersedes the earlier 15,228-event table and walkthrough totals. All numbers below refer to the corrected scorer.

On Synthetic-CompleteTest frames 101–400 the skipped-image check connected 14 additional events out of 10,983 compared with strict OpenPTV2. Motion accounted for five. The light check gained 12 and lost three versus motion. All 15 differences arose from changing which candidates survived the fixed budget. No common accepted source changed destinations. See [the assignment experiment](Assignment.md) for a direct test of competing continuations.

## Evaluation

The input is the existing sealed Synthetic-CompleteTest run.zarr (source hash 2a45889f39bc99125af0e9d367ec7eae0bbfb9eff7bb110c24c1d5fe8a350725). We verified 451,303 correspondence positions and 414,377 reciprocal links. Its producing commit is unverified. The comparison invokes the actual relink_trajectory_gaps from OpenPTV2 c948e4eb on in-memory copies. The upstream matcher and tracker are frozen. Only gaps of one or two missing frames are proposed. A gap link skips missing positions without inventing observations.

Development used frames 1–100. Three subsequent 100-frame windows were evaluated separately without cross-window links. The windows share a flow and may share physical particles. They do not establish generalization to independent experiments. Frames 1–8 set robust scales for the endpoint variant. The motion gate was widened from 3 to 30 times the observed velocity-change scale after poor initial coverage. Candidate pairs must pass forward and backward predictions. A greedy one-to-one ranking combines normalized residuals, history length and gap penalties. The patch variant adds 0.5 times the dissimilarity of log flux, width and anisotropy. The light variant instead adds 5 times the mean brightness deficit along a linear interpolation of observed 2D endpoints. This can include light from unrelated tracers. Experiment 1 scores each bridge independently.

A clean view contains exactly one rounded truth centre in an eight-connected component over 40 after background subtraction. An event is a within-block interval with fewer than three clean views, containing a shared observation and bracketed by at least three clean views on both sides. Evaluate all events including missed endpoints. Traverse from the earlier bracket to the later one. Every visited observation must have the correct identity. Particle-frame counts weight each recovered event by its number of shared frames. Identity labels use mutual nearest 3D neighbours within 0.50 mm. A switch counts a new edge with different assigned endpoint identities. An unlabelled endpoint makes a join unknown. These are proxy labels, especially near crossings.

| Method | Added | Same ID | Switch | Unknown | Connected events | Shared particle-frames covered |
|---|---:|---:|---:|---:|---:|---:|
| Stored | 0 | 0 | 0 | 0 | 6065 | 27875 |
| OpenPTV2 strict | 2943 | 2533 | 11 | 399 | 6571 | 33345 |
| Motion | 2943 | 2571 | 4 | 368 | 6576 | 33479 |
| Motion + endpoint descriptors | 2943 | 2570 | 4 | 369 | 6579 | 33506 |
| Motion + skipped images | 2943 | 2565 | 2 | 376 | 6585 | 33649 |
| OpenPTV2 configured acceleration | 3312 | 2760 | 75 | 477 | 6615 | 34043 |
| Motion | 3312 | 2783 | 50 | 479 | 6621 | 34095 |
| Motion + endpoint descriptors | 3312 | 2783 | 50 | 479 | 6621 | 34095 |
| Motion + skipped images | 3312 | 2783 | 46 | 483 | 6621 | 34102 |

The strict reference uses 0.4 mm/frame², bidirectional velocity and uniqueness ratio 1.5. The larger budget uses the run's dacc of 0.8 with the routine's default switches. The larger budget increased unknowns by six versus OpenPTV2. At 0.35 mm the light variant gained 12 and 5 events respectively. The post hoc regression check requires more connected events and covered particle-frames, at least as many confirmed joins, and no more switches than the corresponding stock setting. It does not establish statistical significance. The next comparison should include longer gaps, independent sequences and joint pixel predictions at matched switch rates.

## Reproduce from this worktree

Use the OpenPTV2 environment with NumPy, SciPy, Zarr, imageio, OpenCV and PyYAML. Run from repository root. No writes to the input dataset are required.

```sh
export PYTHONPATH="$PWD/src:$PWD"
root="$HOME/Downloads/HiDImaging/Synthetic-CompleteTest"
python -m pytest -q tests/unit/test_overlap_{reference,bridge,appearance,benchmark,templates,patch_score,audit}.py
python -m scripts.overlap_recovery.benchmark "$root" > scores.jsonl
python -m scripts.overlap_recovery.check scores.jsonl
python -m scripts.overlap_recovery.predict "$root/syn1/test" joins.csv --first 101 --last 200 --budget 1026
```

The prediction command reads only the run directory. It exports one-based frame numbers and zero-based observation rows to a new CSV. The example budget matches the strict reference on that block. It is not a universal setting. The feature currently assumes a four-quadrant 8-bit recording, adjacent reciprocal input links and the Synthetic-CompleteTest naming convention. The benchmark writes join fingerprints to stderr and block metrics to stdout. The committed results.jsonl contains the original block scores.

## Further experiments

[Blind continuation search and WP1/WP2 validation](Blind-search.md) covers competing gaps, empirical controls and reproduction.
