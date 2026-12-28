# Four-camera water jet benchmark

The TAU jet data cover two distinct tests. Sequences 6 and 7 permit image validation. Sequences 8–10 permit longer tracking tests from recorded detections. Sequence 1 is the earlier February 14 comparison. Source data in ~/Downloads/3d_jet stayed intact. Local results are in /Users/alex/Documents/ChatGPT/openptv3/jet_dec28/.

## Image runs

Each entry gives consecutive links and elapsed seconds over 100 synchronized frames. Split tracks at gaps and retain runs of at least five consecutive positions. A run of length N contributes N−1 links. Counts measure yield. No ground truth for identity or accuracy is available.

| Sequence | OpenPTV2 high-pass, 0 rounds | Same, 2 rounds | Endpoint check after 2 rounds | OpenLPT |
|---|---:|---:|---:|---:|
| 1 | 1,728 / 35.2 s | 1,747 / 43.9 s | 1.65 s | 5,546 / 46.8 s |
| 6 | 24,247 / 38.9 s | 25,124 / 67.7 s | 1.68 s | 15,858 / 75.9 s |
| 7 | 24,424 / 39.1 s | 24,760 / 67.4 s | 1.82 s | 15,212 / 106.9 s |

OpenPTV2 used compiled modules from 868114e1, two_phase, both directions, shared correction off. The separate OpenPTV3 endpoint diagnostic starts with loaded positions and reads TIFFs. Its candidates are excluded from the link counts. This does not time the exact synthetic 88.80% extension pipeline.

OpenLPT d45cbcc used six as the OpenMP thread limit and a raw peak threshold of 70 on Sequence 1 and 130 on 6 and 7. A lower threshold of 70 on 6 reached the 240 s timeout. Seventh-degree polynomial fits to refractive projections differed by less than 0.06 px on visible validation samples. This tests conversion, not physical calibration. Reconstruction volumes, detectors and thread budgets differed and jobs overlapped. Times exclude configuration generation. Repeat serially on a common volume at matched quality before claiming a speed advantage. OpenLPT produced longer runs on average on 6 (16,144 positions in 286 runs versus 26,364 in 1,240). Track fragmentation warrants investigation.

## Detector sensitivity

The wide preset uses eps0 0.021 mm, v_max 0.65 mm/frame, thresholds 70, integrated minimum 1,000 and no high-pass filter. Highpass changes all three detector settings together to high-pass on, thresholds 45 and minimum 300. With two rounds, wide yielded 8,893 and 8,313 links on 6 and 7. Highpass yielded 2.83 and 2.98 times as many. Two rounds added only 3.6% and 1.4% over zero rounds with highpass. Selection changed too. Median vertical velocity on 7 fell from 20.4 to 13.5 mm/s. Test spatially matched velocity profiles and stationary detections before choosing a preset. On 1 the original preset yielded 161 links at zero rounds and gain yielded 1,357.

## Endpoint evidence

Predict one frame beyond either end using the preceding three displacements. Refine with cameras 0–2 using intensity centroids, a correction below 0.15 mm and projection residuals below 2 px. Reject neighbors within 0.2 mm and require complete fourth-view patches including controls. Look for a peak at least 20 grey levels above local background within 3 px in camera 3. Compare the same test shifted by ±24 px horizontally.

| Highpass, two rounds | Proposed | Passed geometry and coverage | Fourth-view hits | Shifted hits |
|---|---:|---:|---:|---:|
| 6 | 2,032 | 333 | 326 (97.9%) | 47/666 (7.1%) |
| 7 | 2,208 | 307 | 295 (96.1%) | 67/614 (10.9%) |

All four views contributed to the seed tracks. The check supports local image evidence only. It cannot establish particle identity. Sequence 1 had only one eligible candidate.

![Experimental camera 3 crops](jet-check.png)

## Binary recordings

| Sequence | Recorded IDs | Frames | Links retained | Nominal fps | Median Δy × fps (mm/s) |
|---|---|---:|---:|---:|---:|
| 8 | 6385–10127 | 3,743 | 289,606 | 150 | 22.53 |
| 9 (Sqeuence9 on disk) | 466–1418 | 953 | 61,304 | 100 | 23.58 |
| 10 | 562–2991 | 2,430 | 163,151 | 200 | 23.58 |

Frame counts come from the streams. README durations differ, especially for 8. Verify timestamps before using speeds quantitatively. The inferred little-endian layout has a 15-word header, three words per frame and four per detection. Checked full byte consumption, synchronized consecutive frame IDs and bounds. Rejected 277 of 34,927,427 records for invalid geometry before size filtering. Assumptions include fixed-point centroids with a half-pixel shift and constant intensity 1,000. Retain area 20–500 px and both dimensions 5–30 px. Require at least three cameras, use wide6 settings and check reciprocal temporal links. Elapsed seconds in the JSON exclude decoding. No pixel refinement or OpenLPT image comparison on these streams.

## Reproduce in a fresh output folder

Run from the feature worktree. OpenLPT must already be compiled. The February 14 working YAML supplies defaults. The scripts use each recording day's calibration. The JSON labels stb7, high6 and high7 correspond to OpenLPT on 1, 6 and 7 respectively.

```bash
source ~/Documents/Github/openptv2/.venv/bin/activate
export PYTHONPATH="$PWD"
out=$(mktemp -d)
bin=/tmp/openptv3-stb/build/OpenLPT
for i in 6 7; do
  src="$HOME/Downloads/3d_jet/15022019/Sequence$i"
  python -m scripts.holistic.jet_runs "$out/wide$i" --source "$src" --preset wide
  python -m scripts.holistic.jet_runs "$out/hp$i" --source "$src" --preset highpass
  python -m scripts.holistic.jet_stb "$out/wide$i/r0" "$out/high$i" "$bin" 100 130
done
python -m scripts.holistic.jet_blobs "$out"
python -m scripts.holistic.jet_check "$out" wide6/r0 wide6/r2 wide7/r0 wide7/r2 hp6/r0 hp6/r2 hp7/r0 hp7/r2 high6 high7 full_Sequence8 full_Sqeuence9 full_Sequence10
python -m scripts.holistic.jet_figure "$out"
```
