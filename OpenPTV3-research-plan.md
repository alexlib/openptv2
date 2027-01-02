# OpenPTV3 research program | Real-time target localization

[Research checkpoints](OpenPTV3-milestones.md)

**Stage 32 forecast verified.** [One-sided forecasts](Jet-forecast.md) improve search centers in both time directions. Test priority search plus wide fallback against identity labels before integrating.

**Stage 31 transfer test complete.** [Additional recordings](Field-transfer.md) favor track-local offsets over cross-sequence calibration changes.

**Stage 30 opt-in pilot complete.** [Direct repair](Direct-repair.md) increased measured-link continuity in both jet sequences. Next test independently acquired high-density data and unresolved doublets before promotion.

**Stage 29 pilot complete.** [Bridge guard](Bridge-guard.md) tests ten-observation fits and independent peak ablations. Retain explicit interpolation flags.

**Stage 28 pilot complete.** [Local camera offsets](Camera-offsets.md) improve tight search predictions across three hidden intervals. Next check ambiguity on natural gaps.

**Stage 27 pilot complete.** [Reciprocal gap repair](Gap-bridges.md) joined 530 natural jet gaps at floor 90. Preserve interpolation flags and test crossings and acceleration before integration.

**Stage 26 pilot complete.** [Jet threshold audit](Jet-threshold.md) found that faint peaks improve continuity on shared links. Test selective bridging with held-out interior images and labeled identity switches before promotion.

**Stage 25 timing pilot complete.** [Indexed conflict recovery](Fast-recovery.md) preserved all 29 proposal masks and link sets. Concurrent direct runs took 5.10 and 5.68 seconds per 45 jet frames. Compare at matched density and test the large population of additional tracks before promotion.

**Stage 24 pilot complete.** [Conflict recovery](Conflict-recovery.md) raised development recall to 94.182% with every prior link protected. Weak evidence increased held-out jet support. Next, restrict scoring to conflicts and validate on fresh windows.

**Stage 23 audit complete.** [Rotating camera roles](Camera-roles.md) gave 88.0% independent support for jet confirmations needing weak peaks. The conservative two-camera absence check preserved 94.021% development recall. Test correlated visibility failures and timing before enabling it.

**Stage 22 audit complete.** [Omitted-camera visibility](Visibility-audit.md) found repeated weak peaks for 3,458 of 6,475 interior zero-hit tracks. Test confirmation with compact weak targets and a separate validation camera before changing tracking.

**Stage 21 pilot complete.** [Joint position and velocity search](Anchorless-motion.md) raised development recall to 94.021% at 99.800% precision. Jet omissions left 41.2% of added tracks without a hit. Next, measure expected visibility on matched established tracks and test coherent decoys before promotion.

**Stage 20 pilot complete.** [Symmetric track initiation](Mirror-birth.md) added 1,138 correct links across nine synthetic windows and 931 five-point tracks on four full jet windows. Brightness changed no decisions on established pairs. Next, test paired displacements without an existing 3D anchor and audit camera 2 support.

**Stage 19 pilot complete.** [Appearance history](Appearance-history.md) found strong combined-signal evidence on real projected crossings and constructed partner swaps. Gap validation did not improve. Test natural competing assignments before changing tracking.

**Stage 18 pilot complete.** [Shared observations](Shared-observations.md) confirmed frequent close projections, but using occupied peaks as rays degraded accuracy. Keep active claims protected. Next, test owner uncertainty and compact shape evidence.

**Stage 17 pilot complete.** [Reversible ownership](Reversible-ownership.md) recovered 483 additional correct links with no lost synthetic matches. Jet holdouts favored reassignment in aggregate. Next, quantify losses of individually supported old positions before promotion.

**Stage 16 pilot complete.** [Sparse identity and crossing tests](Sparse-identity.md) separate identity continuity from measured positions. Next, test reversible reassignment of isolated-point claims and protect active trajectories.

**Stage 15 pilot complete.** [Identity across missing observations](Identity-gaps.md) recovered 2,177 additional correct links across nine synthetic blocks at unchanged switch counts. Next, distinguish missing measurements from missing identity and test dense crossings.

**Stage 14 complete · 1 January 2027.** [Directional motion](Directional-motion.md) improved development yield but increased switches on additional frames. Keep the original gate. Next, test competing identities using both ends of a gap.

**Stage 13 complete · 1 January 2027.** [Masked motion](Masked-motion.md) confirms acceleration-dependent selection. Both relaxed variants increased switches on natural gaps. Retain the Stage 12 gate and test triangulation uncertainty next.

**Stages 11–12 pilot complete · 1 January 2027.** [Missing links and symmetric endpoint extension](Link-recovery.md) recovered 33,868 correct links in four rounds. Acceleration gain declined in later rounds. Next, separate selection effects from measurement bias on matched masked triples. Experimental only.

**Stage 10 pilot complete.** [Predictive correspondence](Predictive-correspondence.md) recovered more gaps while preserving the existing switch count. Reopening accepted centers raised switches. Next, test changes to endpoint pairings and reuse the initial search indexes.

**Stage 9 pilot complete.** [Camera trajectory fitting and program review](Ray-trajectory.md) compares 15 variants on fixed recovered gaps. Next, leave a disputed time out of fitting, predict its camera observations and compare assignment alternatives at a common switch budget. Preserve the Stage 8 raw positions.

**Stage 8 pilot complete · 1 January 2027.** [Delayed two-view recovery](Delayed-recovery.md) increased correct link yield in four synthetic windows. Test uncertainty and acceleration fidelity before adoption.

**Stage 7 diagnostic complete · 1 January 2027.** [Flanking motion and two-particle capacity](Flank-evidence.md). Keep the tracker unchanged. Test delayed identity decisions across temporary loss of separate detections.

**Stage 6 pilot complete · 1 January 2027.** [Time symmetry and identity audit](Time-symmetry.md). Exact reversal across six windows. Next, test independent motion estimates on either side of shared identity errors.

**Stage 5 pilot complete · 1 January 2027.** [Ghost sources, joint assignment and acceleration bias](Ghost-competition.md). Next, resolve the union of forward and reverse anchor proposals and test exact reversal. Defaults unchanged.

**Stage 4 experiments complete · 1 January 2027.** [Skipped-frame audit and alternating stereo](Skip-stereo.md) follows [selective motion scoring](Selective-motion.md). Matched tracker tests show a speed gain and a small loss of yield. The real-data ghost fraction remains unknown. Experimental branch only.

**Current objective.** Improve throughput and trajectory quality over the current OpenPTV2 pipeline. Measure each change against the last verified OpenPTV3 implementation as well. Use OpenLPT as a separate quality and runtime reference. The earlier 80/20 idea is an aspiration, not an acceptance threshold.

**Architecture.** This phase is software only. Localize in one pass, release pixels after the local window and keep compact records for correspondence, motion inference and tracking. Preserve the existing OpenPTV2 calibration and storage interfaces. Avoid calibrated OTF fitting and delayed image access.

[First detection benchmark](Streaming-results.md) · [Target-only stereo and tracking](Target-stereo.md) · [Joint trajectory estimator](Joint-localization.md)

**Open fallback question.** Can temporary seed acceptance followed by intervening-frame verification replace hard quality gates, with local stereo fallback around failed bridges? Measure switches, unsupported links, fragmentation and runtime.

## Earlier research program

Follow-up experiments and reproduction instructions are in [Motion-stereo-results.md](Motion-stereo-results.md).

**Research question.** Can time-symmetric multiview motion observations recover more correct 3D particle trajectories at matched precision than sequential reconstruction, without calibrating an optical transfer function (OTF)?

**Decision to make.** Does short image history add enough information to justify its cost and risks before 3D correspondence is fixed? Test that incremental claim first. A separate end-to-end comparison is needed to establish an advantage over OpenLPT.

**Status.** Prospective plan following OpenPTV2 feature work through `bbe3cf37`. Local OpenLPT reference `d45cbcc`. The proposed plugin is experimental. Keep OpenPTV2 defaults, source images, prior calibrations and result stores intact. Record subsequent experiments separately, including negative results.

## 1. Starting evidence and its limits

### The calibrated jet

The TAU jet was recorded by Ron Shnapp in February 2019. On 15 February, Sequences 6 and 7 have 100 frames per camera at nominal 100 and 150 Hz, with a 20 V pump setting. Four 2304 × 1720 camera images are available per frame. The README gives a 6.6 ms exposure. Verify camera metadata before interpreting blur quantitatively. Sequences 8, 9 and 10 contain 3,743, 953 and 2,430 frames of detected blobs. Use them for long-run tracking tests. The binary layout and half-pixel origin are inferred. Intensity was unavailable in the decoded records. There are no known experimental particle identities.

The calibrated conventional baseline uses high-pass filtering, threshold 45 in all views, minimum integrated brightness 300, area 6–500 pixels, widths and heights 2–30 pixels, eps0 0.021 mm, maximum displacement 0.65 mm/frame, two_phase, both directions and shared correction off. Holistic changes only the number of merged-blob rounds from zero to two. It uses track predictions, camera-specific brightness and shared detections to refine points, infer hidden particles and relink. Count adjacent links in consecutive segments with at least five observations.

| Sequence | Conventional links | Holistic links | Segments ≥20 frames, conventional → holistic |
|---|---:|---:|---:|
| 6 | 33,873 | 37,031 | 471 → 548 |
| 7 | 34,813 | 36,379 | 455 → 504 |

This is increased yield. A stationary reflection, duplicate or identity switch can also add links. The earlier OpenLPT runtimes were obtained with different thresholds, volumes and CPU loads, and the OpenLPT configuration used 75 fps. Repeat with corrected settings before comparing speed. The synthetic endpoint experiment and the jet endpoint diagnostic use different procedures.

### Calibration as a competing explanation

A joint fit of camera parameters, refractive interface, target and tracer observations reduced reserved target RMS from 4.91 to 0.71 px. On separate particle checks the median dropped from 1.87 to 0.45 px for Sequence6 and 1.74 to 0.54 px for Sequence7. A later refit used a different target detector and test population. Compare within each study.

| Later model | Reserved target RMS, px | Particle median, Sequence6 | Particle median, Sequence7 |
|---|---:|---:|---:|
| Deployed calibration | 0.787 | 0.430 | 0.481 |
| Exterior and glass | 0.794 | 0.424 | 0.472 |
| Added lens, principal point and affine parameters | 0.724 | 0.384 | 0.432 |
| Double target weight | 0.555 | 0.510 | 0.523 |

The more flexible model improved the image error but increased total Sequence7 reversal disagreements from 363 to 393. None of 30 original complementary camera splits became one complete four-view reconstruction. Keep this candidate separate. A single time offset also fails to explain the fitted motion coefficients consistently across axes and recordings. No timing shift is authorized by those observations.

### Disagreement and ghosts

Reversing the order of Sequence6 under the same bidirectional tracker produced 33,628 shared links among 34,191 distinct retained links. The forward-first merge privileges the processing direction. Of 563 differences, 173 were present in both raw solutions but filtered by track length, 350 were missing without a competing partner, and 40 had a competing partner. Of those 40, 39 involved a two-view point. In 23 of 25 competing point pairs the cameras split into 03 and 12. The 12 reconstruction was consistently higher in Y, with median separation 0.163 mm. Check for one observation reconstructed twice before claiming a particle crossing.

On a fixed synthetic test_STB cloud, retracked over frames 50–99, 27,121 of 27,185 extra links from bidirectional tracking were correct at 0.10 mm. Only 21 of 39 links with competing partners were correct. Even the 417,822 agreed links included 174 identity errors and 105 links touching unmatched points. Strict intersection sacrifices many valid links. Unmatched points include localization errors and duplicates. They are not all confirmed ghosts.

### A promising image test

Generate 2D paths from frames −2, −1, +1 and +2, withholding the central image. Require outer detections within 1.5 px of linear extrapolation and limit the inner-pair separation to 50 px. At 0.5 px, the nearest prediction supported 87/92 disputed Sequence6 detections and 28/28 Sequence7 detections, against 1/480 shifted controls. All four views passed in 25/30 cases. Reversing time gave the same candidate positions. This selected sample tests temporal predictability. Separate real paths in different views can still yield a false 3D match.

![Camera 3, two real examples with the central observation withheld](scripts/holistic/camera3.png)

The cyan circle is centered on the predicted path. The orange cross marks the observed centroid. At frame 37 a second bright spot touches the particle. Preserve an option to abstain.

## 2. Proposed estimator

1. Preserve per-view detections, masks, brightness, image moments and uncertainty. Build short alternative 2D paths with a centered five-frame window. Permit missing or merged observations. Keep competing paths until multiview evidence can distinguish them.
2. At a candidate position X compute the refractive projection Π_c(X) and its local 2 × 3 Jacobian J_c by symmetric differentiation. Check the derivative over a range of increments. Use pixels/frame for image displacement and mm/frame for 3D displacement. Convert to SI time units only after confirming frame rates.
3. Solve the stacked weighted least-squares problem min_V Σ_c ‖u̇_c − J_c V‖²_W. Fit via QR or SVD and flag ill-conditioned configurations. Four views supply eight components for three unknowns. Compare with position-only scoring under identical candidate generation. Common motion in dense coherent flow can defeat this test.
4. For calibrated pinhole pairs the derivative constraint is u̇₂ᵀ F u₁ + u₂ᵀ F u̇₁ = 0 in homogeneous coordinates. Refractive cameras require derivatives of the calibrated projection or epipolar curve. Test the speed benefit of rejecting incompatible pairs before enumerating tuples. Count true combinations removed by every cap.
5. Jointly fit a local trajectory X(k) = X₀ + kV + k²A/2 for k in −2…2 by minimizing the robust weighted image residual across usable cameras and frames. Compare independent triangulation, constant velocity and quadratic motion on exactly the same samples. Use real Δt if estimating velocity and acceleration per second. Under reversal V changes sign and A does not. Constant acceleration is a local approximation.
6. Score one particle, two particles, swap, continuation, disappearance and no-match alternatives. Use withheld evidence, charge for extra free parameters, preserve shared observations once and enforce exclusivity of incompatible assignments. Reopen local conflicts when later evidence changes support. Preserve unresolved cases.
7. Use measured patches, normalized cross-correlation, integrated brightness and second moments for refinement. No explicit OTF. Exposure samples can approximate a continuous motion path. Intermediate predictions contribute no independent data. A symmetric blur alone cannot determine direction.
8. Refit accepted observations with all reliable views. Rotate every possible camera holdout for diagnostics. Keep the camera-specific error vector and geometry conditioning. Calibrate uncertainty on separate data. Never choose a camera to exclude after inspecting its residual and report that result as independent validation.

## 3. Experiments and decisions

| Work package | Controlled experiment | Failure response |
|---|---|---|
| 1. Freeze baselines | Record inputs, calibration, executable revisions, image origins, point units, thread settings, CPU, memory, frame windows and every override. Regenerate original counts. | Resolve convention and loader differences first. |
| 2. Separate optical and temporal effects | Compare static target, sparse tracers, matched spatial cells at different velocities, both frame rates and camera groups. Reserve target points, track IDs and entire sequences. | Retain existing calibration if a reduction fails to transfer. |
| 3. Motion-assisted stereo | Start with a fixed candidate cloud, then enumerate epipolar candidates from 2D detections. Compare position alone, motion alone and combined scores at a locked threshold and equal true retention. Include a shuffled-motion control. | If ideal velocities succeed and measured ones fail, improve 2D hypotheses. If neither succeeds examine geometry and coherent motion. |
| 4. Five-frame fitting | Compare linear and quadratic paths against framewise positions. Withhold a frame and a camera separately. Measure error by speed, density, acceleration and visibility. | Shorten the window, relax priors or abstain where motion changes too quickly. |
| 5. Symmetric linking | Form the union of both candidate directions, solve local conflicts jointly, apply symmetric birth and termination costs. Test frame reversal, detection permutations and camera permutations. | Locate the first asymmetric stage. Retain unresolved ties instead of using iteration order. |
| 6. OTF-free overlap recovery | Vary overlap length, saturation, exposure and appearance. Compare one- and two-path hypotheses at the 30 selected cases and unseen synthetic crossings. | Preserve a shared region when separate positions cannot be justified. |
| 7. Scientific validation | Compare all methods with identical scoring, lookahead and resource accounting. Replicate on fresh data. | Reject coverage gains due to switches, duplicate evidence, loss of acceleration tails or changing the denominator. |
| 8. GUI and storage | Add selectable openptv3 plugin, preview and cancellation, separate Zarr output, camera evidence, alternative assignments, confidence and audit log. | Keep research code opt-in. Input data and previous runs must survive cancellation. |

### Protocol for the first decision

Use synthetic test_STB frames 0–49 for development and 50–99 for evaluation. Avoid window leakage at the boundary. Associate reconstructed points to the manifest one-to-one at 0.03 mm and repeat at 0.10 mm. Use the same coordinate transform and include missing particles in end-to-end recall. For a local candidate test also report conditional recall, false candidates accepted and unavailable motion. Compare at nominal 99% retention of development positives, lock thresholds and report actual test retention. A score using ground-truth identities is a diagnostic ceiling only. Do not use truth to predict motion. Jet sequences provide supporting evidence for transfer, not identity labels. Test all four camera exclusions and report support counts.

### Final benchmark and scientific safeguards

- Compare OpenPTV2 conventional, holistic, OpenLPT and the new plugin on identical images, geometry, volume, physical frame rate, analysis interval and minimum segment definition. Run serially with controlled thread counts. Report stage times, total wall time and peak memory. Disclose lookahead.
- Score adjacent correct links over all eligible true links, precision, unmatched observations, duplicates, switches, fragmentation and long-track survival. Record point and derivative error with known derivatives. Use equal temporal bandwidth and check acceleration variance, flatness, extreme quantiles and Lagrangian structure functions. No derivative truth should be inferred from an unverified sampling interval.
- Report uncertainty by recording or trajectory block. Adjacent frames and overlapping windows are correlated. A selected set of 30 conflicts is useful for regression, insufficient for a general performance claim. Require a fresh density or overlap challenge before changing defaults.
- Motion cannot resolve every identical crossing, complete occlusion, saturation or aliasing. Calibration needs metric anchors. Preserve confidence and missing intervals. A smooth ghost may agree in both directions.

## 4. Handoff and evidence

Maintain separate responsibilities for geometry, image evidence, temporal association, validation and plugin integration. Work in feature worktrees. Review negative results before promoting each step. No claim of novelty follows solely from combining existing mechanisms. Review multiview scene flow, trajectory triangulation, differential epipolar geometry and LPT before publication.

- [Reversal audit and reproduction commands](scripts/holistic/reversal_audit.md)
- [Calibration and image prediction tests](scripts/holistic/jet-spatial.md)
- [Historical jet baseline and limitations](scripts/holistic/jet-results.md)
- [Earlier scoring protocol](scripts/holistic/PLAN.md)
- Local data root on the Mac is `~/Documents/ChatGPT/openptv3`. Keep `jet_cal`, `jet_audit`, `jet_spatial` and historical `jet_dec28` distinct. Synthetic inputs are under `~/Documents/Github/openptv_test_STB` and `~/Documents/Github/pyOpenLPT/test/inputs/test_STB`. The original date folder spells Sequence9 as `Sqeuence9`.
