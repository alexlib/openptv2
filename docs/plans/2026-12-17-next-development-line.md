# The next development line: Shake-the-Box, image correlation, rig checks (branch `feat/stb-image-correlation`)

Status 2026-12-17: the two archived research branches are back on one feature branch, on top of today's `main`. This
is probably where openptv2 goes next: getting more from the images than the detected blobs give, and checking a rig and
its calibration before trusting a run.

## What came back

From `archive/shake_openptv2`, the Shake-the-Box research (one squashed commit, the original history in the backup
bundle):

| part | what it does | tests |
|---|---|---|
| `openptv2.stb` (`image_model`, `ipr`, `peaks`, `shake`, `tracking`) | Shake-the-Box: a particle image model, iterative reconstruction from residual images, shaking a particle into place against the images, tracking over time | `test_stb_image_model`, `test_stb_ipr`, `test_stb_tracking` |
| `bench/rig_survey.py` | what a rig and its images allow, on one frame of any case, without truth: depth sensitivity per direction, spot widths, light left after subtracting the matched particles, **camera consistency** (matched point vs its blob, per camera) | none yet |
| `bench/background_study.py` | the median background on a real rig | none (study) |
| `bench/stb_run.py`, `stb_score_truth.py`, `stb_vs_chain.py` | running STB, scoring it against truth, against the normal chain | none (bench) |
| plans | [Shake-the-Box](2026-12-10-shake-the-box.md), [what STB taught us](2026-12-11-stb-insights.md), [STB-lite](2026-12-11-stb-lite-plan.md), [rig design and calibration](2026-12-11-rig-design-and-calibration.md), [matching parallelism](2026-12-11-matching-parallelism.md), [dense route](2026-12-10-dense-route.md), [image-correlation self-calibration](2026-12-08-image-correlation-self-calibration.md) | |

From `archive/vsc/image-correlation` (its code is identical to what `archive/shake_openptv2` carried; merged for its
history):

| part | what it does | tests |
|---|---|---|
| `vsc/imagecorr.py` | the calibration error from the images, without matching: camera B mapped into camera A through a depth plane and correlated; the band's sideways offset is the error | `test_vsc_imagecorr` |
| `vsc/autoband.py` (+111 lines) | the epipolar band from **all** candidate blobs, no matching: a sharp and a broad Gaussian over a floor, fitted to the distances of every blob from every epipolar segment | `test_vsc_autoband` |
| `vsc/correct.py` (small change) | the joint fit also takes points seen by some cameras only (triangulated from those that see them) | through `test_vsc_*` |
| `gui/imagecorr_nb.py` | the correlation-band viewer (marimo) | none (viewer) |
| `gui/trajectories_3d_nb.py` | trajectories in 3D (marimo, plotly) | none (viewer) |
| `bench/vsc_imagecorr_e2e.py` | end-to-end truth test of the image-correlation correction | none (bench) |

## Review first

1. **`rig_survey.py` D as the camera-consistency gate.** Before any image-based step (shaking, residual detection,
   self-calibration), one number per camera says whether the cameras agree on the particles. Decide whether it becomes a
   library function next to `openptv2.calibration_consistency`, and what threshold refuses a run.
2. **The band from all candidates (`autoband.band_from_candidates`)** against main's band, which needs matched points.
   It works before any matching, so it can set `eps0` for the first run. Check on test_cavity, the two-rig setup and a
   synthetic case with truth that both give the same band where both apply.
3. **Partial observations in the joint fit (`correct.py`).** Small, but it changes which points the VSC fit uses: rerun
   the VSC truth benchmark before and after.

## Order of work (from the STB-lite plan, steps 3 and 4, and the rig-design plan)

1. The camera-consistency gate (above), with tests.
2. STB-lite step 3: search limits sized per direction. Measure first whether links are lost at the edge of the box.
3. STB-lite step 4: repair tracks from spots already detected (no images).
4. The image half of STB only behind its test: a dense real case passes the readiness report, and the branch's code beats
   tracking + step 4 by 5 more of every 100 particles on the twin, or 20 % more clean points per frame, with no more ghosts.
5. Rig design: the rig planner (path 1) and depth from trajectories (path 4).

## Checks on this branch

On merging (2026-12-17): ruff clean, mypy clean (174 files), the 22 tests of the new modules pass; full suite including
`tests/gui`: 3,146 passed, 1 failed (`test_plugins_dialog`, broken on main too and fixed by PR #94); pure-Python
fallback: 1,248 passed. Run the full suite, the GUI tests and the fallback before every push (see `CLAUDE.md`).
