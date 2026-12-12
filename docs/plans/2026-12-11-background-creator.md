# Background creator: remove the static scene before detection (plan)

Status: approved 2026-12-11 as step 1 of the STB-lite plan (`docs/plans/2026-12-11-stb-lite-plan.md` on branch `shake_openptv2`), built on branch
`feat/background`. Phases 0-4 done (§10, §11). The median background stays **optional** (`masking.median_background`, default off; user, 2026-12-12). Open: §12. Measurements behind it: STB insights §9 and §9.1,
`bench/background_study.py`, `bench/rig_survey.py` (all on branch `shake_openptv2`, with the STB-lite plan).

## 1. Why

Today openptv2 removes the scene with a high-pass filter: it subtracts a 25 px box average from every image. That
keeps anything sharper than the box: wires, fittings, stent struts, reflections, edges. The detector then finds
them as particles. They match with each other or with real particles, and the result is ghosts.

The scene behind the particles barely changes during a run. Taking, at every pixel, the middle value (median)
over frames spread through the run gives the scene without the particles, because a particle sits on a given
pixel in only a few frames. Subtracting that image leaves the particles and the camera noise.

What this did when measured:

| case | today (high-pass) | median background subtracted |
|---|---|---|
| aorta twin, regular PTV, 1 px band (truth known) | 7.4 % ghosts, 70.6 % of particles found | 0.7 % ghosts, 77.4 % found |
| aorta twin, false blobs away from particles, per frame | 835 | 21 |
| two-rig setup, cameras 1–4 | blob count 100 % | 55–74 % (the rest were scene) |
| two-rig setup, cameras 5–8 | 7–9 % of blobs larger than 50 px | ~0 % |
| two-rig setup, cameras 5–8, camera agreement (median / p90 px) | 1.9 / 8.2 | 1.4 / 5.4 |

On the two-rig setup the scene was steady over 500 frames: the frame brightness varied by ≤ 0.16 %, and the background
moved by 0.1–0.2 grey levels between the first and second half of the run.

## 2. What exists today, and what is broken in it

There is already a way to subtract one image per camera: `masking.mask_flag` and `masking.mask_base_name`. Nobody
builds the image for the user, and the subtraction itself has bugs:

1. **Dark pixels wrap around to bright.** Every reader does `np.clip(img - background, 0, 255)` on two `uint8`
   arrays. The subtraction wraps before the clip, so a pixel 10 grey levels darker than the background becomes 246.
   Camera noise is darker than the median at about half of all pixels, so today's subtraction turns half the
   image into bright speckle. Checked: `uint8(10) - uint8(20)` gives `246`. Places:
   - `src/openptv2/pipeline/ptv.py:1022` (`read_frame_images`, also used by the parallel path);
   - `src/openptv2/pipeline/ptv.py:1451` (sequence loop);
   - `src/openptv2/gui/pyptv_gui.py:777`.

   A background saved as 16-bit makes the result `uint16` and wraps the same way.
2. **Three naming conventions.**
   - The pipeline replaces `%d` with camera 1..n.
   - The GUI replaces `#` with camera **0**..n−1.
   - The run log and preview use `%d` (1..n), resolved against the YAML folder.

   The pipeline reads relative to the working directory, which the batch runners set to the experiment folder
   (`batch/pyptv_batch.py:249`) but other entry points may not.
3. **A failed read is silent.** It prints "failed to read the mask" and the run continues without subtraction.
4. **The native image store skips it.** Frames read from `res/images.zarr` are not subtracted
   (`_read_frame_from_native_zarr` says so in its docstring).
5. **The sequence step always high-passes.** Both sequence paths call `simple_highpass` without looking at
   `ptv.hp_flag` (`ptv.py:255`, `ptv.py:1455`); only the GUI's preprocessing step reads it. This needs checking:
   with the background removed, the high-pass may no longer be wanted (see §4, question 2).

## 3. Design

### 3.1 What gets built, per camera

The work is done per camera, or per view for a splitter recording, from the same reader the pipeline uses: file →
8-bit → splitter split → negative. The background is therefore subtracted from exactly the pixels detection sees.

- **Background** (`bg_cam%d.tif`, 8-bit): the per-pixel median over N frames spread evenly through first..last
  (default N = 50).
  - Dense seeding: where particles cover a pixel in more than a few percent of frames, the median is pulled up.
    The tool measures this coverage: the share of frames in which a pixel is above the detection threshold after
    subtraction.
  - Where the coverage is high it warns, and it offers a lower percentile instead of the median (`--percentile 20`).
- **Noise** (`noise_cam%d.tif`, 32-bit float, grey levels): per pixel, the spread of the sampled frames around the
  background (1.4826 × median absolute deviation), smoothed over 15 px.
  - Bright parts of the scene are noisier. The two-rig setup's leftover speckle sat exactly there.
- **Report** (`background_report.json`), per camera:
  - frame brightness flicker (%);
  - drift (first half vs second half, p50 / p99);
  - particle coverage (p99);
  - noise p10 / p50 / p90 against the camera's detection threshold;
  - a warning line for each check that fails.

  If the drift is larger than the noise, a single background is not enough for that run. The tool says so and
  does not write the YAML (a moving background is not part of this plan).

### 3.2 How it is used

One function, `subtract_background(img, bg, noise=None, k=0.0, gvthres=0)`, replaces the three copies of the
subtraction above:

```
out = clip(int(img) - int(bg) - extra, 0, 255) as uint8
extra = max(0, k * noise - gvthres)        # only where the noise is above what the threshold already covers
```

- **The background part fixes bug 1**: signed arithmetic, then clip.
- **The `extra` part is a local detection threshold.**
  - Where the noise is low, `extra` is 0 and nothing changes.
  - Where it is high, the pixel must rise `k` noise levels above the background to be detected.

  Raising the image floor this way, instead of passing a threshold map, leaves the compiled detector
  (`segmentation.py`, a single `gvthres` per camera) untouched. Inside a 3–5 px spot the noise map is nearly flat,
  so blob centres shift by a negligible amount. Phase 0 measures that shift.
- **All readers call it**: `read_frame_images`, the sequence loop, the GUI and the native image store. A missing
  or wrongly sized background is an error, not a printed line.

### 3.3 YAML

The existing keys are kept, and two are added:

```yaml
masking:
  mask_flag: true
  mask_base_name: background/bg_cam%d.tif      # %d = camera 1..n, resolved against the YAML folder
  noise_base_name: background/noise_cam%d.tif  # new; "" = no noise map
  noise_k: 4.0                                 # new; 0 = no local threshold
```

`#` (camera 0..n−1, the GUI's convention) keeps working for old parameter sets (see §4, question 1).

### 3.4 Tools

- `src/openptv2/background.py`: computation only. It contains `estimate_background`, `subtract_background`,
  `write_background` and `background_report`, and is tested.
- A command, `openptv2-background <yaml> [--first --last] [--samples 50] [--percentile 50] [--k 4] [--out background]`.
  - It writes the images and the report.
  - With `--set-yaml` it also writes the `masking` keys into the YAML, so the run is reproducible from the YAML.
- A marimo viewer, `src/openptv2/gui/background_nb.py`.
  - Camera and frame pickers.
  - Panels: raw, background, noise map, today (high-pass), subtracted, subtracted with the local threshold.
  - Each panel shows the detected blobs drawn on it and their count.
  - Sliders for `k`, the percentile and the number of frames.
  - A button that writes the files.

## 4. Questions Phase 0 answers by measurement

1. Which `k` (noise levels) gives the best result? Tried values: 0, 3, 4, 5.
2. **Background with or without the high-pass after it?** The high-pass after subtraction is gentle on small spots
   but reshapes them (it was ×1.6 of the leftover light in the STB work).
3. **Median or a lower percentile?** This matters at dense seeding (test_STB, high-ppp twin).
4. **How many frames?** 20 vs 50 vs 100.
5. **How far does the local threshold move blob centres?** Measured against truth on the twin.

## 5. Phases

**Phase 0: measure (bench only, no product code).** Extend `bench/background_study.py` with:
- background + high-pass;
- the noise map and `k`;
- the percentile;
- the frame count;
- the blob-centre shift (twin, with truth).

Run on:

| case | rig | what it shows |
|---|---|---|
| aorta twin | splitter, refraction, truth | ghosts / found with regular PTV |
| wp2 (CompleteTest-e2e) | splitter, real | track lengths, realism metrics |
| test_cavity | 4 cameras, opposite views | a clean case must not get worse |
| two-rig setup, rigs 1–4 and 5–8 | 4 cameras each, cluttered | blobs, big blobs, matches at a tight band |
| allCam | 4 cameras, legacy | reproduces legacy; must not get worse |
| test_STB | synthetic, dense | percentile choice at high seeding |

The YAML is unchanged except for the background. Results go into this plan.

**Phase 0 results (2026-12-11, `bench/background_phase0.py`, 3 test frames per case not among the sampled ones).**
Matched points with the YAML's band; "all cams" = matched in every camera; agreement = how far a fully matched point
projects from its blobs (median / p90, px). Only the twin has truth.

| case (frames in run) | today (high-pass) | background (median of 100) | median, then high-pass | 20th percentile |
|---|---|---|---|---|
| aorta twin (400), truth: ghosts / found | 7.8 % / 68.8 % | **1.3 % / 75.7 %** | 1.2 % / 70.1 % | **1.0 % / 76.4 %** |
| wp2 (1072): matched / all cams / big blobs | 1123 / 682 / 0.24 % | 1217 / 710 / 0.04 % | 1153 / 691 / 0.02 % | 1220 / 717 / 0.24 % |
| LV wp4 (25) | 1003 / 500 / 0.13 % | 925 / 443 / 0.01 % | 874 / 424 / 0 % | 1014 / 501 / 0.05 % |
| two-rig setup 1–4 (500): matched / all cams / agreement | 627 / 187 / 2.73 | 487 / 179 / 2.57 | 460 / 159 / 2.64 | 529 / 202 / 2.60 |
| two-rig setup 5–8 (500) | 3208 / 2324 / 1.92 (p90 8.1) | 2323 / 1756 / 1.39 (5.3) | 2322 / 1760 / 1.39 (5.3) | 2588 / 2015 / 1.31 (4.9) |
| test_cavity (4): matched / all cams / agreement | 1680 / 457 / 0.76 (3.4) | 805 / 257 / 0.60 (2.0) | 669 / 214 / 0.57 (1.9) | 1390 / 470 / 0.71 (2.2) |
| allCam (5) | 537 / 537 / 0.59 | 469 / 469 / 0.63 | 460 / 460 / 0.63 | 532 / 532 / 0.61 |
| test_STB (100, synthetic, no scene) | 10380 / 6238 | 10393 / 6242 | 10375 / 6226 | 10396 / 6249 |
| case 352 (145, synthetic, no scene) | 200 / 200 | 198 / 198 | 200 / 200 | 198 / 198 |

Answers to §4:
1. **Noise-scaled threshold (`k`): no gain anywhere.** On every case it only removed matches (wp2 1217 → 1065 at
   k = 4; two-rig setup 5–8: 1756 → 1662 in all cameras) without better agreement; the camera noise is 0.4–1.1 grey (p90)
   against thresholds of 3–30. Blob centres moved < 0.04 px. Drop it from Phase 2; the report still prints the noise.
2. **High-pass after the background: no.** It never helped and cost 5 points of found particles on the twin
   (75.7 → 70.1 %). With a background, the sequence step should not high-pass.
3. **Median or 20th percentile:** the 20th percentile was as good or better wherever the run is long: on the twin
   (truth) fewer ghosts and more found, on the two-rig setup 5–8 15 % more points in all cameras with better agreement. Where
   particles cover a pixel often (twin, wp2, LV: up to 30–45 % of frames at the busiest pixels), the median keeps
   some particle light in the background. It leaves slightly more large blobs on wp2 (0.24 %, as today).
4. **Frames:** 20, 50 and 100 frames gave the same results on every long run. **Short runs are the problem:**
   test_cavity (4 frames) and allCam (5) have particles in their background, so subtraction removes half the matches
   on test_cavity. The creator must ask for at least ~20 frames spread through the run, and say so when there are
   fewer.
5. Centre shift from the local threshold: < 0.04 px (moot, see 1).

Neutral where there is no scene (test_STB, case 352): the change does no harm on clean synthetic images.

**Phase 1: fix today's subtraction (tests first).**
- A failing test reproduces the wrap-around.
- One `subtract_background` replaces the three copies.
- One naming rule, resolved against the YAML folder.
- The native image store subtracts too.
- A failed read is an error.
- Decide `hp_flag` in the sequence step.

This phase is useful alone: anyone who already supplies a background image gets a correct result.

**Phase 1 done (2026-12-11).** `src/openptv2/background.py` (`background_path`, `read_background`,
`subtract_background`, `subtract_camera_background`, `apply_backgrounds`) is used by `read_frame_images` (and so the
parallel workers), the serial sequence loop, the native image store, the GUI's high-pass action, the run log and the
preview. Tests: `tests/unit/test_background.py`; on the old code 6 of its 7 tests failed (a pixel 10 grey levels
below the background came out as 246; a 16-bit background gave 255). Behaviour changes: a missing or wrongly sized
background stops the run; `#` now counts cameras from 0 everywhere (it was GUI-only); relative names are read from
the YAML folder when the reader knows it (the parallel workers still read from the working directory, which the
batch runners set to the experiment folder). Not changed: the native image store still skips the ROI mask; the
sequence step still always high-passes (`hp_flag` is left to Phase 0's measurement, since changing it changes every
case's results).

**Phase 2: the creator.**
- `estimate_background`, the noise map, the report, `write_background`, and the command with `--set-yaml`.
- The two new YAML keys in `parameter_models.py`, the GUI parameter tips and the run log, which already hashes
  the mask files (`run_log.py:112`) and will hash the noise files too.

**Phase 3: the marimo viewer.**

**Phase 4: whole-run check and documentation.**
- Detection → matching → tracking on the Phase 0 cases, before vs after, with the realism metrics.
- A user page `docs/background.md`: when to use the creator, how to read the report, and what to do when the
  drift check fails.

## 6. Success criteria

- **Twin, regular PTV at the YAML band:** ghosts ≤ 1 % and found ≥ 75 % (measured by hand: 0.7 %, 77.4 %).
- **Two-rig setup, both rigs:**
  - large blobs (> 50 px) ≤ 1 %;
  - no fewer four-camera matches at the YAML band than today;
  - camera agreement not worse.
- **test_cavity, allCam, wp2:** found particles and median track length within 1 % of today, or better.
- **The local threshold** moves blob centres by < 0.05 px median on the twin.
- **Tests:**
  - the wrap-around test passes;
  - pytest, mypy and ruff stay clean;
  - the pure-Python fallback run passes, as for any change touching `algorithms/` (Phase 1 should not need to
    touch it).

## 7. Not in this plan

- A background that moves over the run (running median). The report detects that case; it gets built when a
  real case needs it.
- A spatially varying spot model, or calibrating on the particles. Those are in
  the STB-lite plan and
  the rig and calibration plan (both on branch `shake_openptv2`). The background is their prerequisite
  (STB-lite plan, §4).
- Keeping more than 8 bits. Measured: no gain on cameras 5–8, +5–17 % faint blobs on cameras 1–4. Revisit only
  if faint particles turn out to be missing.

## 8. Decisions for the user

1. **Keep `#` (0-based) for old GUI parameter sets?** Recommended: yes, read both; write only `%d`.
2. **Where to build.** The background is independent of Shake-The-Box. Recommended: its own branch from `main`
   (`feat/background`), in a separate worktree, so it can be merged alone. The plan document stays here as well.
3. **Default `k`.** Recommended: decide from Phase 0; until then `noise_k: 0` (off), so a plain background
   behaves exactly as described in §3.2 with no local threshold.

## 9. Issue #78 ("median background removal in Cython"): what to take

[Issue #78](https://github.com/alexlib/openptv2/issues/78) attaches `openptv_bgsub.py` (numpy/scipy; the `.c` file is
Cython output from it), an example that writes residual and mask TIFFs, and a marimo demo, all set up on the two-rig setup's
first camera. Compared with this plan and its Phase 0 measurements:

| #78 does | measured / decided here | take? |
|---|---|---|
| temporal median from N frames spread evenly through the run (default 60) | the core of this plan; 20 frames were as good as 100 on every long run | **yes** (default 60 is safe) |
| reads the file's own bit depth (16-bit, float32) | openptv2 reads 8-bit; Phase 0 earlier: 4x finer grey levels gave +5–17 % faint blobs on cameras 1–4, noise only on 5–8 | later, if faint particles are missing |
| marks background pixels at 65520 (the setup's 12-bit saturation, shifted) and zeroes them | subtracting with a clip already gives 0 wherever the background is saturated; 65520 is specific to that setup | no (already covered) |
| one global noise level from differences of consecutive sampled frames (MAD / 0.6745), threshold = 4 x noise | a noise-scaled threshold gave no gain on any case (§5 Phase 0, answer 1); a frame difference has sqrt(2) x the noise of one frame, and sampled frames are far apart, so particles enter the estimate | no; openptv2's per-camera `gvthres` stays |
| its own detection: threshold, 3x3 binary opening, connected components | the opening deletes small particles: on the twin 51–54 % of the particles openptv2's detector finds after median subtraction (median blob 9 px), on the two-rig setup 1–4 82–97 % (median blob 4–6 px). Suited to large bubbles, not tracers. openptv2's `target_recognition` already splits and centres blobs | no |
| writes residual (int16-offset) and mask TIFFs for every frame | a second copy of every image on disk; Phase 1 subtracts in memory where every reader gets its images | no; write only the background image per camera |
| new YAML section `background_subtraction` | `masking.mask_flag` / `mask_base_name` already exist and are fixed (Phase 1) | no new section for the subtraction; the creator's own settings (frames, statistic) can live under `masking` |
| Cython | the work is `np.median` and one subtraction per frame; Cython adds a build step without speed-up | no |
| marimo demo: frame slider, background, residual, mask, zoom | the viewer of §3.4 | **yes**, as `gui/background_nb.py`, without hard-coded paths and with openptv2's detector |

So: #78's median is what gets implemented (the 20th percentile, measured slightly better on long runs, stays an
option), built from the pipeline's own reader (8-bit, splitter, negative), written as one image per camera for the
existing `masking` settings, with the high-pass skipped when a background is subtracted.

## 10. Built (2026-12-11), following issue #78 and the decisions above

Decisions (user, 2026-12-11): build #78's median on `feat/background` in Cython (nogil), with a GUI checkbox and a
YAML setting; skip the high-pass whenever a background is subtracted; refuse fewer than 20 frames unless overridden;
build from the whole recording, not the run's `first..last` (a short test run must work and must not rebuild it).

- `src/openptv2/algorithms/background_kernels.py` (compiled, nogil): `stack_rank` (per-pixel rank of a frame stack by
  counting the 256 grey levels, 0.47 s for 60 frames of 2560x2048 against ~3 s for `np.median`) and `subtract_clip`.
- `src/openptv2/background.py`: `recording_frames` (the frames on disk for every camera), `build_backgrounds`,
  `write_backgrounds` (atomic), `background_is_current` / `ensure_background` (rebuilt when `background.json` no
  longer matches), `subtract_camera_background`, `background_active`, and the command `openptv2-background`.
- YAML `masking.median_background` (GUI: Main parameters, "Median background"), `background_frames` (60),
  `background_percentile` (50), `background_allow_few_frames` (false). Written to `background/bg_cam%d.tif`.
- The pipeline (`detect_frames`, the parallel workers, the older python sequence loop, the parallel batch runner
  before its chunks, the GUI's high-pass action) builds it when needed and skips the high-pass via
  `ptv.detection_image`.
- Viewer `src/openptv2/gui/background_nb.py`; recipe `docs/recipes/background.md`.
- Not taken from #78: the 3x3 opening (deletes 51–97 % of tracers), the global noise threshold, residual/mask TIFFs
  per frame, a new YAML section, the 65520 saturation constant (§9).

**End to end on the aorta twin** (400 frames, `openptv2-batch --mode both`, scored against truth):

| | today | `median_background: true` |
|---|---|---|
| ghosts | 7.5 % | **1.2 %** |
| particles found | 69.5 % | **75.9 %** |
| clean tracks | 94.8 % | 97.1 % |
| points per frame on clean tracks of 10+ frames | 905 | **993** |
| run time (sequence + tracking) | 38 s | 38 s (background included) |

## 11. Real cases end to end, and the two-rig setup study (2026-12-12)

Whole pipeline (`openptv2-batch --mode both`) on scratch copies, today against `median_background: true`. No truth:
"moving / motionless" = points per frame on tracks of 10+ frames whose median step is above / below 10 % of the
median step of all such tracks (motionless long tracks are the scene matched in every camera).

| case | today | median background | note |
|---|---|---|---|
| aorta twin (truth) | ghosts 7.5 %, found 69.5 %, 905 on clean 10+ tracks | ghosts 1.2 %, found 75.9 %, 993 | §10 |
| wp2 (1,072 frames) | moving 907, motionless 5 | moving 948, motionless 1 | |
| LV wp4 (25 of 3,732 frames) | 77 points/frame | 83 | neither run makes tracks (separate issue) |
| allCam (5 frames) | — | refused, as designed | |
| two-rig setup 1–4, threshold 15 | moving 38, motionless 10 | moving 36, motionless 0 | |
| two-rig setup 1–4, **threshold 4** | high-pass: moving 548, 2,864 points/frame | **moving 671**, 2,215 points/frame | 18x today's 38 |
| two-rig setup 5–8 (threshold 3, frames 1901–2332) | moving 681, motionless 12, 3,151 points/frame | **moving 865**, motionless 0, 2,298 | +27 % |

**What the background removes on the two-rig setup** (`bench/background_lost_blobs.py`, frames 2151 and 2276): the blobs the
high-pass finds and the subtracted image does not are (a) static: 9–28 px, on bright structure, and (b) blobs whose
position jitters along static structure (wire edges, the mottled pattern of cameras 5–8). Crops of every one of 24
per rig show the scene, unchanged in the background, and only noise after subtraction; the real bubbles in the same
crops survive. No moving bubble was seen removed.

**Why the two-rig setup seemed to have few bubbles: the threshold.** Cameras 1–4 use grey threshold 15, high enough to keep
the high-pass's scene leftovers down; after subtraction the camera noise is 0.4–1 grey. Detection after subtraction
at lower thresholds, frames 2151 and 2276, per camera and frame:

| rig 1–4 | blobs | matched | in all 4 cameras | disagreement p50 / p90 (px) |
|---|---|---|---|---|
| high-pass, 15 (today) | 1,659 | 634 | 192 | 2.64 / 5.07 |
| background, 15 | 1,134 | 496 | 190 | 2.49 / 4.86 |
| background, 6 | 2,378 | 1,564 | 774 | 2.06 / 4.62 |
| background, 3 | 3,175 | 2,326 | 1,395 | 1.53 / 4.13 |

| rig 5–8 | blobs | matched | in all 4 cameras | disagreement p50 / p90 (px) |
|---|---|---|---|---|
| high-pass, 3 (today) | 4,202 | 3,144 | 2,238 | 1.94 / 8.15 |
| background, 3 | 2,942 | 2,249 | 1,689 | 1.41 / 5.42 |
| background, 2 | 3,181 | 2,504 | 1,940 | 1.32 / 4.84 |

The cameras agree better as the threshold drops, which noise would not do: the new matches are real, faint bubbles,
and the tracks confirm it (moving points on long tracks 38 -> 671 on rig 1–4). With the high-pass, a threshold of 4
also finds more (548) but with a third more points and fewer long tracks: the scene comes back.

**Data problem found:** one frame file of camera 8 is truncated (3 MB of 10 MB); it is the first frame of the rig 5–8
YAML (2333..2400), so that run fails with or without the background ("failed to read 10485760 bytes").

**Run time:** rig 5–8 took 1,953 s with the background against 1,117 s without (432 frames, sequence + tracking);
rig 1–4 at threshold 4 was faster (168 s vs 222 s). Not yet explained (tracking of more, longer tracks?).

## 12. Next

1. **Threshold with a background.** The YAML threshold was tuned for the high-pass; after subtraction it can come
   down to a few times the camera noise. Options: document it (recipe, done), print the noise per camera when the
   background is built so users can choose, or a threshold relative to the measured noise. Decide after a second
   real case with truth (the aorta twin is already at threshold 10 with noise ~1).
2. Explain the slower rig 5–8 run with the background.
3. The two-rig setup's calibration (cameras 1.3–2.6 px apart even with the background): recalibrate or self-calibrate (step 2 of
   the STB-lite plan).
4. Report the truncated camera-8 frame to whoever holds the data.
5. **Soap bubbles need their own detector** (user, 2026-12-12). On the two-rig setup each bubble shows as two or three glints
   (seen in `notebooks/two_rig_setup_background_review.py`), so blob detection counts one bubble as two or three particles;
   the matching then has more wrong partners. A separate step, not part of the background work.

Wiring (2026-12-12): the main GUI's *High pass filter / background* entry builds and subtracts the background and skips
the high-pass, and *Image coord* detects on the result (checked on the two-rig setup 1–4: 1,819 / 1,983 / 977 / 1,146 blobs per
camera with the high-pass at threshold 15, 3,563 / 3,431 / 2,640 / 2,563 with the background at threshold 4); batch and
the GUI's *Sequence* go through `detect_frames`. The bubble detection plugin skips its own background when one is
already subtracted.

## 13. Follow-ups (2026-12-12, branch `feat/background-followups`)

1. **Rig 5–8 was not slower.** Timed stage by stage, 100 frames, nothing else running: detection 11 -> 5 s, matching
   237 -> 134 s, tracking 3 -> 2 s with the background (fewer blobs to match; the rig's band gives ~90 candidates per
   particle). The 1,953 s run in §11 shared the machine with the two-rig setup studies.
2. **Threshold after the background.** Aorta twin, against truth (frames 102, 201, 301):

   | images, threshold | ghosts | found |
   |---|---|---|
   | high-pass, 10 (YAML) | 7.8 % | 68.8 % |
   | background, 10 | 1.2 % | 75.7 % |
   | background, 6 | 1.7 % | 76.8 % |
   | background, 3 | 1.7 % | 77.6 % |
   | background, 2 | 1.9 % | 77.5 % |

   A small gain on the twin (bright spots), a large one on the two-rig setup (§11). Camera noise after the subtraction (RMS of
   frame - background within +-4 grey; a median absolute deviation reads 0 for sub-grey noise on 8-bit images):
   two-rig setup 0.77–0.84, twin 0.50–0.56 grey. **Built:** the background reports each camera's noise and a suggested
   threshold, 3 x noise and at least 3 (= 3 on all three cases, the best measured values), in the log, the command's
   output and `background.json`. The YAML threshold is not changed (a user decision; automatic thresholds left open).
3. **An unreadable image now names its file** (`cannot read image .../00002333.tiff: failed to read ...`); before,
   the run stopped with tifffile's message only. The truncated file itself is a data problem.
4. Soap-bubble detector and two-rig setup recalibration: their own plans, `2026-12-12-soap-bubble-detector.md` (the
   existing bubble detector merges glints but tracks fewer bubbles: brightness-weighted centres differ between
   cameras) and `2026-12-12-two-rig-setup-recalibration.md`.
5. **Relax the size and grey-sum limits too** (2026-12-12, later). The setup's `targ_rec.nnmin` 3–5 and `sumg_min` 50
   dropped about 40 % of the blobs after the background, mostly faint real bubbles. With `nnmin` 1 and `sumg_min` 10,
   points on tracks of 10+ frames over 1901–2100 went 809 → 1,768 (cameras 1–4) and 855 → 1,533 (cameras 5–8), equally
   smooth, no motionless tracks. Added to the recipe (§4); the soap-bubble plan now starts from this baseline and
   proposes a separate `soap_bubble` detection plugin.
