# Archived plans

These plans are **historical**: kept for what they measured and decided, but nothing in them is still to be done. Open work lives in one place, [the open-work plan](../2026-12-17-open-work.md); where an archived plan left something open, that item was copied there.

## Archived up to 2026-09

Superseded by the zarr-only `v0.5.6` implementation (`docs/zarr-hdf5-storage.md`, `docs/tracking_guide.md`).

| Plan | Why archived |
| :--- | :--- |
| `2026-08-14-storage-formats-as-built` | Superseded by `docs/zarr-hdf5-storage.md` (run.zarr is sole store) |
| `2026-08-15-*`, `2026-08-16-*`, `2026-08-24-*`, `2026-08-25-*`, `2026-08-26-*` | Transition/parallelization/CI plans — implemented, see `docs/benchmarking_guide.md` |
| `2026-08-17-lagrangian-accuracy` | Early accuracy program — replaced by `tracking-as-joint-tree-forest` + `unified-particle-table` |
| `2026-08-27-track3d-vs-liboptv` / `track3d-vs-3dptv` | Reference comparisons — no phases to execute, kept as docs |
| `2026-08-27-quad-uniqueness-pass-study` | Study done 2026-08-27 — superseded by `verified-pipeline` Phase2 FEATURE verdict |
| `two-subrig-calibration` | Negative result on 4-frame test_cavity — plateau is data quantity, not parametrisation |
| `2026-09-01-zarr-only-final-cutover` | Follow-through of `2026-08-15`/`2026-08-26` — `res/run.zarr` sole DB, PR #36 + `5d44a0c4` |

## Archived on 2026-12-17

| Plan | Why archived |
| :--- | :--- |
| `2026-08-21-trackcorr-interactive-debug` | done: `gui/trackcorr_debug*` |
| `2026-08-27-unified-particle-table` | done on the storage side (`storage/unified_table.py`) |
| `2026-08-30-plate-rig-dots-plate-pipeline` | done: all eight cameras calibrated (recipe: two rigs with a hand-held plate) |
| `2026-08-31-16bit-image-handling` | done: steps 1–3 (`image_scaling.py`, `ptv.grey_scaling`, `targ_rec_scaled`) |
| `2026-09-02-refactor-burgers-synthetic-tests` | done: `tests/helpers/synthetic_scene.py` |
| `2026-09-30-tracker-plan` | work log, done |
| `2026-10-09-trackcorr-two-phase-merge` | overtaken by the tracker setup (trackcorr stays the legacy port) |
| `2026-10-12-ideal-tracker-bootstrap-and-affine-consensus` | done (bootstrap velocity, affine consensus in two_phase) |
| `2026-10-12-spatial-neighborhood-consensus-vfc` | done (`vfc_*`, off by default) |
| `2026-11-19-joint-tracker` | overtaken by the merged-blob loop |
| `2026-11-20-holistic-ptv` | done: merged-blob loop (PR #44, `holistic_rounds`) |
| `2026-11-21-detection-hypotheses-and-events` | study: D0–D1 built (`blob_hypotheses.py`); about 3 % left to gain, D2–D6 dropped |
| `2026-11-21-holistic-next-phase` | study: N1, N2 failed their checks, N4 led to self-calibration; N3, N5, N6 listed in the open-work plan |
| `2026-11-21-what-we-missed` | review; its remaining check (`hybrid_deltat_3d`) is in the open-work plan |
| `2026-11-27-documentation-rewrite` | done: `docs/course`, `docs/recipes` |
| `2026-11-28-align4cam-study` | study: alignment is opt-in (#57) |
| `2026-11-29-differentiable-ptv-study` | study: keep the Sobol analysis, drop the rest |
| `2026-11-29-hidden-partners-pairs-over-time` | study, negative result (#61) |
| `2026-11-29-parallel-sequence` | done (#64) |
| `2026-12-04-yaml-source-of-truth` | done (#73, #74) |
| `2026-12-05-method-pickers-and-generated-forms` | done |
| `2026-12-05-split-detection-correspondence` | done |
| `2026-12-05-volume-self-calibration` | survey, overtaken by the VSC research note and the small-changes plan |
| `2026-12-06-vsc-research-direction` | research note; the work it set out is in the small-changes plan (merged with #80) |
| `2026-12-08-calibration-twists, twist1–5 results` | study: only twist 5 works, twist 3 a small gain; twists 1, 2, 4 on local branches |
| `2026-12-08-implement-band-and-trajectory-fit` | done (#80); the correction map and velocity check are in the open-work plan |
| `2026-12-08-test-cavity-recalibration` | done (#80); why the subset jump rose is in the open-work plan |
| `2026-12-11-background-creator` | done (#82, #83) |
| `2026-12-11-pycalib-adoption-assessment` | study, decided (#75, #76) |
| `2026-12-11-unified-bundle-adjustment` | done (#77, `bundle.py`) |
| `2026-12-12-nonintrusive-calibration-plan` | done (#88) |
| `2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan` | done, opt-in (#85); making it the default is in the open-work plan |
| `2026-12-12-soap-bubble-detector` | done (#86) |
| `differentiable_ptv_nextgen_plan` | abandoned (study #63) |
| `unified-tracker-implementation` | overtaken: the `unified` tracker is retired |
