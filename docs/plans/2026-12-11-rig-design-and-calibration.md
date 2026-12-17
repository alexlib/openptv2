# Plan: better rigs and better calibration (draft)

Status: **draft, 2026-12-11, not approved; nothing built.** Follows from the nine-case survey in
`docs/plans/2026-12-11-stb-insights.md` (`bench/rig_survey.py`).

## Why
The nine-case survey shows that how well a rig sees depth, and how well its cameras agree, decide what any method can do:

| case | depth seen worse than sideways | matched points vs their blobs, median px | what it means |
|---|---|---|---|
| test_STB (ring, about 90°) | 1.4× | 0.03 | everything works, including STB |
| two-rig setup 1–4 / 5–8 (25–57°) | 2.4–2.7× | 2–3 | good geometry, but the calibration or matching is not usable for light-based steps |
| allCam (29–60°) | 2.6× | 0.4–1.0 | acceptable |
| test_cavity (two per side, opposite sides) | 6.0× | 0.7–0.8 | opposite cameras add no depth |
| splitter rigs (17–25°) | 6.0–6.3× | 0.2–0.25 | consistent, but depth is weak by design |

Two separate problems follow:
- **Geometry**: depth precision, which is fixed when the rig is built.
- **Calibration**: how well the cameras agree, which can be fixed afterwards.

Today neither is measured routinely, so users find out only when tracking looks noisy.

## Path 1: rig design guidance, before the experiment
1. **A rig planner (marimo).** Input camera positions, angles and lenses, the volume, and any glass. Output, over the whole volume:
   - how many times worse depth is seen than sideways;
   - the expected 3D position error for a given blob-centre noise (for example 0.1 px);
   - the pixel size at the particle and the spot size;
   - how long the epipolar lines are, and so how many ghost matches to expect at a given seeding.

   The pieces already exist: the `search_directions` Jacobian (`shake.py`), `pixel_size_mm`, `synthetic_rig`, and the epipolar code.
2. **Rules of thumb, written into the docs from measured cases:**
   - Angles between camera pairs of about 40–90° keep depth within 1.5–2.5× of sideways. Pairs under about 20° (splitter) or near 180° (cameras facing each other, as in test_cavity's opposite sides) add little depth.
   - A splitter rig gives up depth for synchronisation and cost. Expect depth noise about 6× the sideways noise, and plan the analysis around it (trajectory filtering).
   - Spot size: about 1–1.5 px wide spots fit best. Around 0.6 px (the splitter recordings) is undersampled, giving biased centres and poor subtraction.
   - Brightness against the detection threshold: very high ratios (20–30) make any model error visible.
3. **Validate the planner** against the nine surveyed cases: its predicted depth ratio and errors should match `rig_survey` and, where there is truth, the measured errors.

## Path 2: calibration quality, measured routinely
1. **Make `rig_survey` (or its parts) a standard report** after calibration and after the first processed frames:
   - camera agreement (projection minus blob, per camera: median and 90th percentile);
   - leave-one-camera-out residuals (already in `openptv2.loco`);
   - the ray-miss distance (`cross_camera_rcm`);
   - depth ratio and spot widths.

   Each gets a traffic-light threshold, for example agreement under 0.1 of the spot width for light-based methods and under 0.3 px for matching only.
2. **Separate the causes of a bad agreement number:**
   - **A constant offset per camera** (as on the aorta twin) means a calibration shift, which self-calibration can fix.
   - **A spread that grows across the volume** means distortion or refraction parameters are off.
   - **A heavy tail with a good median** means wrong matches: the matching band is too wide (suspected for two-rig setup, with eps0 of 0.05–0.5 mm).
3. **Investigate two-rig setup first.** Rerun its matching with a tight band. If agreement drops to sub-pixel, the problem was the band; if not, recalibrate (multi-plane calibration skill, then self-calibration on tracks).
   **Done (2026-12-11, `bench/background_study.py`):** with a 2 px band only 10-18 (cameras 1-4) and ~400 of ~1,750 (cameras 5-8) particles match in all four cameras; the median disagreement stays 1.4-2.7 px after background subtraction. The cameras disagree, not only the band: recalibrate or self-calibrate. Details in `2026-12-11-stb-insights.md` §9.1.

## Path 3: calibrate on the particles (self-calibration) as a normal step
1. Use clean tracks, not single-frame matches, as the calibration input (the STB lesson: commercial STB always does this first, to about 0.1 px). openptv2 already has `vsc` and `trajfit`. Make it a documented step after the first tracking pass, with the Path 2 report before and after.
2. Keep the guards that are already known: a minimum gain and a maximum camera move, and hold anchors or known points for scale. Self-calibration helped wp1/wp2 but hurt lv_multi and can deform the volume.
3. Calibrate the spot shape per camera and per part of the volume from the same clean particles. This is cheap, and it is needed before any subtraction step. Details (frozen model, per-track widths, empirical stamp for irregular spots, pixel-locking check): [STB-lite plan](2026-12-11-stb-lite-plan.md) §4 (details in commit `c3f4d69a`, §5.5).
4. Keep self-calibration cheap (moved from the STB-lite draft). Reprojection is cheap; fitting spots in the pixels costs 100-1000x more, so never do it for every point at every calibration step.
   - **Choose the points, don't take them all.** Camera parameters are few and global, so a well-spread subset fixes them; STB's own VSC uses ~8,000 points sampled evenly over a 10x10x10 grid of the volume from tracks >= 20 long. openptv2 caps at 6,000 / 3,000 points; sample by part of the volume x depth x camera combination x track length instead of at random (edges and depth carry the distortion terms), rotate the subset between rounds, and check on held-out points (`vsc.select`, `vsc.heldout`).
   - **Fit pixels only for suspect points** (shared blob, large leave-one-camera-out residual, dim), once per round; for clean isolated points a fitted centre equals the centroid.
   - **Reuse the Jacobian** for 2-3 Gauss-Newton steps once steps are small, and test trial steps with the linear prediction J·Δ, projecting exactly only the accepted step (`triangulate_weighted(frozen_jacobian=True)` exists).
   - **Batch projections** (one `project_pixels` call per camera per evaluation); remove one-point-at-a-time loops in diagnostics (`vsc.anchors.block_scores`).
   - **Use every 2nd-3rd frame along a track** in `vsc.trajfit`: a smooth path needs fewer, cleaner observations.
   - **Coarse to fine** (already in `joint_self_calibrate`: Huber 8 -> 3 -> 1): early stages on the small subset.
   - **What no fitting fixes:** particles alone cannot fix scale and the frame of reference; anchors or known points remain necessary.

## Path 4: get depth from the trajectory, not from each frame
1. On weak-depth rigs (6×), fit each trajectory directly to its image points over a window of frames: a smooth path whose projections match the blobs. This is `vsc.trajfit`'s idea, used for positions instead of calibration. Depth is then fixed by the motion as well as by one frame's geometry.
2. In tracking, base the move and search limits on the expected error in each direction (the planner's depth ratio) rather than one isotropic millimetre limit. Validate on the aorta twin: 63 % of track ends there were good tracks cut by the current limit, while letting the shake move freely in depth raised the velocity error from 19 to 28–32 µm. The gate must therefore come with trajectory-based depth, not alone.
3. Measure the gain on the twin (truth) and on test_cavity (also 6×), and report velocity and acceleration errors split into sideways and depth.

## Path 5: background (already proposed)
A per-pixel median background per camera or splitter view. It is the biggest single fix measured for test_cavity, two-rig setup and the twin, and it also makes the calibration and spot-shape steps in Paths 2–3 cleaner. Plan: [Background creator](archive/2026-12-11-background-creator.md) (measurements in `docs/plans/2026-12-11-stb-insights.md`, section 9).

## Order and checks
1. Path 2's report, plus the two-rig setup band check: quick, and it decides what to trust.
2. Path 5, the background creator.
3. Path 3, self-calibration as a routine step with before and after reports.
4. Path 4, trajectory-based depth, measured on the twin and test_cavity.
5. Path 1, the rig planner and guidance: valuable for the next experiments, and validated against the surveyed cases.

Every step should be checked on the aorta twin (truth) and the real cases (wp2, test_cavity, two-rig setup, allCam), with openptv2's normal tracking as the baseline, not only STB.
