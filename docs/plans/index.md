# Plans, working notes and reports

These pages are kept out of the navigation on purpose: they are dated, often superseded, and many are proposals rather than documentation. This page lists them so that every page of the site can be reached by a link. For what works today, start from the [documentation map](../index.md).

## Plans (dated ones newest first, then undated)

* [The next development line: Shake-the-Box, image correlation, rig checks](2026-12-17-next-development-line.md) — `plans/2026-12-17-next-development-line.md`
* [Track-guided improvements (STB-lite): what to build now, what to build later (plan)](2026-12-11-stb-lite-plan.md) — `plans/2026-12-11-stb-lite-plan.md`
* [What Shake-The-Box taught us, checked on nine cases (2026-12-11)](2026-12-11-stb-insights.md) — `plans/2026-12-11-stb-insights.md`
* [Plan: better rigs and better calibration (draft)](2026-12-11-rig-design-and-calibration.md) — `plans/2026-12-11-rig-design-and-calibration.md`
* [Parallel stereo matching inside one frame: what to learn from ShakeTheBox (plan)](2026-12-11-matching-parallelism.md) — `plans/2026-12-11-matching-parallelism.md`
* [Shake-The-Box in openptv2: the decision reopened, and a plan (2026-12-10)](2026-12-10-shake-the-box.md) — `plans/2026-12-10-shake-the-box.md`
* [Denser seeding on top of the image calibration: what to build next (plan, 2026-12-10)](2026-12-10-dense-route.md) — `plans/2026-12-10-dense-route.md`
* [Image-based volume self-calibration: correlate the images, do not match particles (plan, 2026-12-08)](2026-12-08-image-correlation-self-calibration.md) — `plans/2026-12-08-image-correlation-self-calibration.md`
* [Learning from AquaCal and COLMAP Underwater: refractive calibration concepts for OpenPTV2](2026-12-12-aquacal-colmap-underwater-study.md) — `plans/2026-12-12-aquacal-colmap-underwater-study.md`
* [Ray residuals in calibration fits, and ray-based plate pose seeds](2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan.md) — `plans/2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan.md`
* [Soap-bubble detector: a detection plugin that gives one target per bubble](2026-12-12-soap-bubble-detector.md) — `plans/2026-12-12-soap-bubble-detector.md`
* [Two-rig setup: why the cameras disagree on bubbles, and how to recalibrate](2026-12-12-two-rig-setup-recalibration.md) — `plans/2026-12-12-two-rig-setup-recalibration.md`
* [Background creator: remove the static scene before detection](2026-12-11-background-creator.md) — `plans/2026-12-11-background-creator.md`
* [The YAML file is the run: output store, run log, overrides, toolkit-free core](2026-12-04-yaml-source-of-truth.md) — `plans/2026-12-04-yaml-source-of-truth.md`
* [What our plugins and GUI could take from TrackNTrace](2026-12-04-plugin-design-from-trackntrace.md) — `plans/2026-12-04-plugin-design-from-trackntrace.md`
* [Going past 20,000 targets per camera: what stops us today](2026-12-04-beyond-20k-targets.md) — `plans/2026-12-04-beyond-20k-targets.md`
* [Study of the differentiable-PTV branch: kurtosis target, soft centroids, Sobol on the real tracker](2026-11-29-differentiable-ptv-study.md) — `plans/2026-11-29-differentiable-ptv-study.md`
* [Hidden partners: pairs over time, the single/merged decision, brightness agreement (2026-11-29)](2026-11-29-hidden-partners-pairs-over-time.md) — `plans/2026-11-29-hidden-partners-pairs-over-time.md`
* [Parallel sequence step: what exists, what was broken](2026-11-29-parallel-sequence.md) — `plans/2026-11-29-parallel-sequence.md`
* [Study: when does `track.align_4cam` help?](2026-11-28-align4cam-study.md) — `plans/2026-11-28-align4cam-study.md`
* [Documentation rewrite: a slow course for beginners, and recipes by situation](2026-11-27-documentation-rewrite.md) — `plans/2026-11-27-documentation-rewrite.md`
* [Branch audit, 2026-11-27](2026-11-27-branch-audit.md) — `plans/2026-11-27-branch-audit.md`
* [Tests & Benchmarks Plan — openptv2](2026-11-26-tests-and-benchmarks-plan.md) — `plans/2026-11-26-tests-and-benchmarks-plan.md`
* [Calibration lab: verify the imaging assumptions one by one, then use what they teach](2026-11-26-calibration-lab.md) — `plans/2026-11-26-calibration-lab.md`
* [What we missed while improving the trackers (review of all feature branches)](2026-11-21-what-we-missed.md) — `plans/2026-11-21-what-we-missed.md`
* [One clear tracker setup: three trackers, two switches, one add-on](2026-11-21-tracker-setup.md) — `plans/2026-11-21-tracker-setup.md`
* [Holistic 3D-PTV: review and next phase (2026-11-21)](2026-11-21-holistic-next-phase.md) — `plans/2026-11-21-holistic-next-phase.md`
* [Detection that keeps its doubts: blob hypotheses for overlapping tracers](2026-11-21-detection-hypotheses-and-events.md) — `plans/2026-11-21-detection-hypotheses-and-events.md`
* [Holistic 3D-PTV: one inference over cameras, space and time](2026-11-20-holistic-ptv.md) — `plans/2026-11-20-holistic-ptv.md`
* [Plan: a joint stereo-matching + tracking algorithm ("joint tracker")](2026-11-19-joint-tracker.md) — `plans/2026-11-19-joint-tracker.md`
* [Plan: Spatial Neighborhood Consensus (Vector Field Consensus / VFC) for Two-Phase Tracker](2026-10-12-spatial-neighborhood-consensus-vfc.md) — `plans/2026-10-12-spatial-neighborhood-consensus-vfc.md`
* [Towards the Ideal Tracker: Bootstrapped Velocity & Local Affine Consensus (Phase 2)](2026-10-12-ideal-tracker-bootstrap-and-affine-consensus.md) — `plans/2026-10-12-ideal-tracker-bootstrap-and-affine-consensus.md`
* [Plan: bring two_phase's good ideas into trackcorr](2026-10-09-trackcorr-two-phase-merge.md) — `plans/2026-10-09-trackcorr-two-phase-merge.md`
* [Tracker plan, in plain words](2026-09-30-tracker-plan.md) — `plans/2026-09-30-tracker-plan.md`
* [Plan: Refactor Burgers 5-frame synthetic tests → on-demand test_cavity-calibrated synthetic factory](2026-09-02-refactor-burgers-synthetic-tests.md) — `plans/2026-09-02-refactor-burgers-synthetic-tests.md`
* [16-bit images: make the grey scale explicit](2026-08-31-16bit-image-handling.md) — `plans/2026-08-31-16bit-image-handling.md`
* [the example rig dots-plate pipeline: hand-held multi-plane → OpenCV → openPTV](2026-08-30-plate-rig-dots-plate-pipeline.md) — `plans/2026-08-30-plate-rig-dots-plate-pipeline.md`
* [Calibration hub: multiple sources/algorithms -> `.ori`/`.addpar`](2026-08-30-calibration-hub-multi-source.md) — `plans/2026-08-30-calibration-hub-multi-source.md`
* [Unified Particle Table: merging 3D positions with per-camera 2D leaves](2026-08-27-unified-particle-table.md) — `plans/2026-08-27-unified-particle-table.md`
* [Interactive trackcorr candidate/parameter debugging](2026-08-21-trackcorr-interactive-debug.md) — `plans/2026-08-21-trackcorr-interactive-debug.md`
* [Actionable Implementation Plan: OpenPTV³ (NextGen Differentiable 3D-PTV & Auto-Research Engine)](differentiable_ptv_nextgen_plan.md) — `plans/differentiable_ptv_nextgen_plan.md`
* [Unified Tracker — Implementation Plan](unified-tracker-implementation.md) — `plans/unified-tracker-implementation.md`

## Archived plans

The [archive notes](archive/README.md) say why these were retired.

* [Two-subrig calibration: exploiting (and fixing) the test_cavity rig geometry](archive/two-subrig-calibration.md) — `plans/archive/two-subrig-calibration.md`
* [Plan: Final ASCII → Zarr Cutover — no more `_targets` / `rt_is` / `ptv_is` / `added` files at runtime](archive/2026-09-01-zarr-only-final-cutover-plan.md) — `plans/archive/2026-09-01-zarr-only-final-cutover-plan.md`
* [Comparison: liboptv `track3d.c` vs openptv2 `track3d_loop_fast`](archive/2026-08-27-track3d-vs-liboptv-comparison.md) — `plans/archive/2026-08-27-track3d-vs-liboptv-comparison.md`
* [Comparison: original 3dptv `track.c` vs openptv2 `track3d_loop_fast`](archive/2026-08-27-track3d-vs-3dptv-comparison.md) — `plans/archive/2026-08-27-track3d-vs-3dptv-comparison.md`
* [Plan: study the 4-camera quad-uniqueness-pass gap between openptv2 and 3dptv.exe](archive/2026-08-27-quad-uniqueness-pass-study-plan.md) — `plans/archive/2026-08-27-quad-uniqueness-pass-study-plan.md`
* [Plan: zarr-only v0.5.6](archive/2026-08-26-zarr-only-v0.5.6-plan.md) — `plans/archive/2026-08-26-zarr-only-v0.5.6-plan.md`
* [2026-08-25 Code Review Fix Plan](archive/2026-08-25-review-fix-plan.md) — `plans/archive/2026-08-25-review-fix-plan.md`
* [Plan: fix v0.5.5 CI failures + store-fed tracking parity](archive/2026-08-25-ci-red-and-zarr-parity-plan.md) — `plans/archive/2026-08-25-ci-red-and-zarr-parity-plan.md`
* [Long-Term Roadmap: Shake-The-Box & Iterative Particle Reconstruction (Task 5)](archive/2026-08-24-shake-the-box-ipr-roadmap.md) — `plans/archive/2026-08-24-shake-the-box-ipr-roadmap.md`
* [Remove `prange`/OpenMP from `track_kernels_corr` and `track.py`](archive/2026-08-24-remove-prange-openmp-plan.md) — `plans/archive/2026-08-24-remove-prange-openmp-plan.md`
* [OpenPTV2 High-Performance Parallelization Master Plan](archive/2026-08-24-parallelization-master-plan.md) — `plans/archive/2026-08-24-parallelization-master-plan.md`
* [Parallel Tracking via Temporal Chunking & Trajectory Stitching (Task 4)](archive/2026-08-24-parallel-tracking-chunking-plan.md) — `plans/archive/2026-08-24-parallel-tracking-chunking-plan.md`
* [Parallelization Plan: Tasks 1–3 (Embarrassingly Parallel & High-Intensity Stages)](archive/2026-08-24-parallel-stages-1-to-3-plan.md) — `plans/archive/2026-08-24-parallel-stages-1-to-3-plan.md`
* [Lagrangian accuracy and trajectory length: reduce ten trackers to the few](archive/2026-08-17-lagrangian-accuracy-program.md) — `plans/archive/2026-08-17-lagrangian-accuracy-program.md`
* [Tracking work — state and next steps (2026-08-16)](archive/2026-08-16-tracking-next-steps.md) — `plans/archive/2026-08-16-tracking-next-steps.md`
* [Zarr-only transition plan: retire `*_targets`, `rt_is.*`, `ptv_is.*`, `added.*`](archive/2026-08-15-zarr-only-transition-plan.md) — `plans/archive/2026-08-15-zarr-only-transition-plan.md`
* [Tracking Quality Overhaul: Warmup Auto-Calibration + Corrective Backward Pass](archive/2026-08-15-tracking-quality-overhaul.md) — `plans/archive/2026-08-15-tracking-quality-overhaul.md`
* [Storage formats as built (2026-08-14) — backward-compatibility reference](archive/2026-08-14-storage-formats-as-built.md) — `plans/archive/2026-08-14-storage-formats-as-built.md`

## Working notes and research proposals

* [Agent Memory: ILP/Temporal-Smoothing Tracker Work](../agent_memory_ilp_tracker.md) — `agent_memory_ilp_tracker.md`
* [Merged-blob ideas for 3D-PTV (brainstorm)](../merged_blob_brainstorm.md) — `merged_blob_brainstorm.md`
* [Unified Tracker (`track.*` Configuration & Architecture)](../tracking.md) — `tracking.md`
* [Plan: Trustworthy Coverage → 100% (algorithms + GUI)](../coverage-to-100-plan.md) — `coverage-to-100-plan.md`
* [End-to-End Differentiable 3D-PTV & Auto-Research Architecture](../differentiable_ptv_autoresearch_architecture.md) — `differentiable_ptv_autoresearch_architecture.md`
* [Holistic 3D-PTV Systems: Co-Designing Calibration and Tracking](../holistic-3d-ptv-systems-research-program.md) — `holistic-3d-ptv-systems-research-program.md`

## Reports

* [C Extension Comprehensive Review Report](../reports/optv_v1/COMPREHENSIVE_REVIEW.md) — `reports/optv_v1/COMPREHENSIVE_REVIEW.md`
* [openptv2 (optv bindings) -- Generated-Code Orientation](../reports/optv_v1/preflight/generated_code_map.md) — `reports/optv_v1/preflight/generated_code_map.md`
