# Plans, working notes and reports

These pages are kept out of the navigation on purpose: they are dated, and many are proposals rather than documentation. This page lists them so that every page of the site can be reached by a link. For what works today, start from the [documentation map](../index.md).

## The plan

* [Open work: one plan for everything still to do (2026-12-17)](2026-12-17-open-work.md) — every open item, in order, with the plan that holds its details.
* [The next development line: Shake-the-Box, image correlation, rig checks (2026-12-17)](2026-12-17-next-development-line.md) — what came back from the archived research branches, what to review first, the order of work.

## Plans with open work (the details behind the plan)

* [Track-guided improvements (STB-lite): what to build now, what to build later (plan)](2026-12-11-stb-lite-plan.md) — `plans/2026-12-11-stb-lite-plan.md`
* [What Shake-The-Box taught us, checked on nine cases (2026-12-11)](2026-12-11-stb-insights.md) — `plans/2026-12-11-stb-insights.md`
* [Plan: better rigs and better calibration (draft)](2026-12-11-rig-design-and-calibration.md) — `plans/2026-12-11-rig-design-and-calibration.md`
* [Parallel stereo matching inside one frame: what to learn from ShakeTheBox (plan)](2026-12-11-matching-parallelism.md) — `plans/2026-12-11-matching-parallelism.md`
* [Shake-The-Box in openptv2: the decision reopened, and a plan (2026-12-10)](2026-12-10-shake-the-box.md) — `plans/2026-12-10-shake-the-box.md`
* [Denser seeding on top of the image calibration: what to build next (plan, 2026-12-10)](2026-12-10-dense-route.md) — `plans/2026-12-10-dense-route.md`
* [Image-based volume self-calibration: correlate the images, do not match particles (plan, 2026-12-08)](2026-12-08-image-correlation-self-calibration.md) — `plans/2026-12-08-image-correlation-self-calibration.md`
* [Two-rig setup: long, correct, smooth trajectories](2026-12-17-two-rig-best-trajectories.md) — `plans/2026-12-17-two-rig-best-trajectories.md`
* [Two-rig setup: why the cameras disagree on bubbles, and how to recalibrate (plan, for approval)](2026-12-12-two-rig-setup-recalibration.md) — `plans/2026-12-12-two-rig-setup-recalibration.md`
* [Learning from AquaCal and COLMAP Underwater: refractive calibration concepts for OpenPTV2](2026-12-12-aquacal-colmap-underwater-study.md) — `plans/2026-12-12-aquacal-colmap-underwater-study.md`
* [A virtual observer camera and a rectified overlay: seeing what the calibration thinks (plan, for discussion)](2026-12-08-virtual-observer-and-rectified-overlay.md) — `plans/2026-12-08-virtual-observer-and-rectified-overlay.md`
* [Plan: detect and correct small camera and window motion from the tracers](2026-12-06-vsc-plan-small-changes.md) — `plans/2026-12-06-vsc-plan-small-changes.md`
* [What our plugins and GUI could take from TrackNTrace](2026-12-04-plugin-design-from-trackntrace.md) — `plans/2026-12-04-plugin-design-from-trackntrace.md`
* [Going past 20,000 targets per camera: what stops us today](2026-12-04-beyond-20k-targets.md) — `plans/2026-12-04-beyond-20k-targets.md`
* [Branch audit, 2026-11-27](2026-11-27-branch-audit.md) — `plans/2026-11-27-branch-audit.md`
* [Tests & Benchmarks Plan — openptv2](2026-11-26-tests-and-benchmarks-plan.md) — `plans/2026-11-26-tests-and-benchmarks-plan.md`
* [Calibration lab: verify the imaging assumptions one by one, then use what they teach](2026-11-26-calibration-lab.md) — `plans/2026-11-26-calibration-lab.md`
* [One clear tracker setup: three trackers, two switches, one add-on](2026-11-21-tracker-setup.md) — `plans/2026-11-21-tracker-setup.md`
* [Calibration hub: multiple sources/algorithms -> `.ori`/`.addpar`](2026-08-30-calibration-hub-multi-source.md) — `plans/2026-08-30-calibration-hub-multi-source.md`

## Archive

Finished plans, plans overtaken by later work, and studies whose result is recorded. The [archive notes](archive/README.md) say why each one is there.

* [Unified Tracker — Implementation Plan](archive/unified-tracker-implementation.md) — `plans/archive/unified-tracker-implementation.md`
* [Two-subrig calibration: exploiting (and fixing) the test_cavity rig geometry](archive/two-subrig-calibration.md) — `plans/archive/two-subrig-calibration.md`
* [Actionable Implementation Plan: OpenPTV³ (NextGen Differentiable 3D-PTV & Auto-Research Engine)](archive/differentiable_ptv_nextgen_plan.md) — `plans/archive/differentiable_ptv_nextgen_plan.md`
* [Soap-bubble detector: a detection plugin that gives one target per bubble](archive/2026-12-12-soap-bubble-detector.md) — `plans/archive/2026-12-12-soap-bubble-detector.md`
* [Ray residuals in calibration fits, and ray-based plate pose seeds](archive/2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan.md) — `plans/archive/2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan.md`
* [Non-Intrusive Calibration Plan (Cold-Start to Refractive OpenPTV2)](archive/2026-12-12-nonintrusive-calibration-plan.md) — `plans/archive/2026-12-12-nonintrusive-calibration-plan.md`
* [Unified bundle adjustment: one sparse-solver core for five drivers](archive/2026-12-11-unified-bundle-adjustment.md) — `plans/archive/2026-12-11-unified-bundle-adjustment.md`
* [pycalib adoption assessment: what to learn, what to adapt, what to avoid](archive/2026-12-11-pycalib-adoption-assessment.md) — `plans/archive/2026-12-11-pycalib-adoption-assessment.md`
* [Background creator: remove the static scene before detection (plan)](archive/2026-12-11-background-creator.md) — `plans/archive/2026-12-11-background-creator.md`
* [Twist 5, the epipolar band from the measured consistency: results (2026-12-08)](archive/2026-12-08-twist5-results.md) — `plans/archive/2026-12-08-twist5-results.md`
* [Twist 4, a ray-space correction field: results (2026-12-08)](archive/2026-12-08-twist4-results.md) — `plans/archive/2026-12-08-twist4-results.md`
* [Twist 3, fit trajectories to the image points: results (2026-12-08)](archive/2026-12-08-twist3-results.md) — `plans/archive/2026-12-08-twist3-results.md`
* [Twist 2, calibrate the error (per-ray uncertainty): results (2026-12-08)](archive/2026-12-08-twist2-results.md) — `plans/archive/2026-12-08-twist2-results.md`
* [Twist 1, match 2D tracks instead of blobs: results (2026-12-08)](archive/2026-12-08-twist1-results.md) — `plans/archive/2026-12-08-twist1-results.md`
* [test_cavity recalibrated on clean dots and particles (2026-12-08)](archive/2026-12-08-test-cavity-recalibration.md) — `plans/archive/2026-12-08-test-cavity-recalibration.md`
* [Implement the measured band (twist 5) and the trajectory image fit (twist 3)](archive/2026-12-08-implement-band-and-trajectory-fit.md) — `plans/archive/2026-12-08-implement-band-and-trajectory-fit.md`
* [Five calibration twists: plan and results (2026-12-08)](archive/2026-12-08-calibration-twists.md) — `plans/archive/2026-12-08-calibration-twists.md`
* [Volume self-calibration: where we stand and where the research goes next](archive/2026-12-06-vsc-research-direction.md) — `plans/archive/2026-12-06-vsc-research-direction.md`
* [Volume self-calibration (VSC): survey and plan](archive/2026-12-05-volume-self-calibration.md) — `plans/archive/2026-12-05-volume-self-calibration.md`
* [Split "sequence" into detection and correspondence; then preview caching and marimo forms](archive/2026-12-05-split-detection-correspondence.md) — `plans/archive/2026-12-05-split-detection-correspondence.md`
* [One method picker per stage, with the method's own options generated](archive/2026-12-05-method-pickers-and-generated-forms.md) — `plans/archive/2026-12-05-method-pickers-and-generated-forms.md`
* [The YAML file is the run: output store, run log, overrides, toolkit-free core](archive/2026-12-04-yaml-source-of-truth.md) — `plans/archive/2026-12-04-yaml-source-of-truth.md`
* [Parallel sequence step (detection and matching): what exists, what was broken (2026-11-29)](archive/2026-11-29-parallel-sequence.md) — `plans/archive/2026-11-29-parallel-sequence.md`
* [Hidden partners: pairs over time, the single/merged decision, brightness agreement (2026-11-29)](archive/2026-11-29-hidden-partners-pairs-over-time.md) — `plans/archive/2026-11-29-hidden-partners-pairs-over-time.md`
* [Study of `feature/differentiable-ptv-autoresearch` (2026-11-29)](archive/2026-11-29-differentiable-ptv-study.md) — `plans/archive/2026-11-29-differentiable-ptv-study.md`
* [Study: when does `track.align_4cam` help?](archive/2026-11-28-align4cam-study.md) — `plans/archive/2026-11-28-align4cam-study.md`
* [Documentation rewrite: a slow course for beginners, and recipes by situation](archive/2026-11-27-documentation-rewrite.md) — `plans/archive/2026-11-27-documentation-rewrite.md`
* [What we missed while improving the trackers (review of all feature branches)](archive/2026-11-21-what-we-missed.md) — `plans/archive/2026-11-21-what-we-missed.md`
* [Holistic 3D-PTV: review and next phase (2026-11-21)](archive/2026-11-21-holistic-next-phase.md) — `plans/archive/2026-11-21-holistic-next-phase.md`
* [Detection that keeps its doubts: blob hypotheses for overlapping tracers](archive/2026-11-21-detection-hypotheses-and-events.md) — `plans/archive/2026-11-21-detection-hypotheses-and-events.md`
* [Holistic 3D-PTV: one inference over cameras, space and time](archive/2026-11-20-holistic-ptv.md) — `plans/archive/2026-11-20-holistic-ptv.md`
* [Plan: a joint stereo-matching + tracking algorithm ("joint tracker")](archive/2026-11-19-joint-tracker.md) — `plans/archive/2026-11-19-joint-tracker.md`
* [Plan: Spatial Neighborhood Consensus (Vector Field Consensus / VFC) for Two-Phase Tracker](archive/2026-10-12-spatial-neighborhood-consensus-vfc.md) — `plans/archive/2026-10-12-spatial-neighborhood-consensus-vfc.md`
* [Towards the Ideal Tracker: Bootstrapped Velocity & Local Affine Consensus (Phase 2)](archive/2026-10-12-ideal-tracker-bootstrap-and-affine-consensus.md) — `plans/archive/2026-10-12-ideal-tracker-bootstrap-and-affine-consensus.md`
* [Plan: bring two_phase's good ideas into trackcorr](archive/2026-10-09-trackcorr-two-phase-merge.md) — `plans/archive/2026-10-09-trackcorr-two-phase-merge.md`
* [Tracker plan, in plain words](archive/2026-09-30-tracker-plan.md) — `plans/archive/2026-09-30-tracker-plan.md`
* [Plan: Refactor Burgers 5-frame synthetic tests → on-demand test_cavity-calibrated synthetic factory](archive/2026-09-02-refactor-burgers-synthetic-tests.md) — `plans/archive/2026-09-02-refactor-burgers-synthetic-tests.md`
* [Plan: Final ASCII → Zarr Cutover — no more `_targets` / `rt_is` / `ptv_is` / `added` files at runtime](archive/2026-09-01-zarr-only-final-cutover-plan.md) — `plans/archive/2026-09-01-zarr-only-final-cutover-plan.md`
* [16-bit images: make the grey scale explicit](archive/2026-08-31-16bit-image-handling.md) — `plans/archive/2026-08-31-16bit-image-handling.md`
* [the example rig dots-plate pipeline: hand-held multi-plane → OpenCV → openPTV](archive/2026-08-30-plate-rig-dots-plate-pipeline.md) — `plans/archive/2026-08-30-plate-rig-dots-plate-pipeline.md`
* [Unified Particle Table: merging 3D positions with per-camera 2D leaves](archive/2026-08-27-unified-particle-table.md) — `plans/archive/2026-08-27-unified-particle-table.md`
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
* [Interactive trackcorr candidate/parameter debugging](archive/2026-08-21-trackcorr-interactive-debug.md) — `plans/archive/2026-08-21-trackcorr-interactive-debug.md`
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
