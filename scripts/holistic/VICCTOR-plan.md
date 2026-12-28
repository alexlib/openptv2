# OpenPTV3 • Recovering crowded trajectories with VICCTOR
28 December 2026 · Research plan and verification record · feature/openptv3-overlap

**Question.** Can joint fitting of overlapping particle images across cameras and time recover particles that temporarily lose stereo support, while preserving identity, acceleration and turbulent fluctuations better than a matched Shake-The-Box run?

**Decision.** Start with residual images and joint 3D fitting in small groups. Keep the current tracker as an initializer. Test a second route for joining fragments where both endpoints already exist. Defer full-volume tomography until a measured lack of candidates justifies it.

Source: [Le Bris et al., Experiments in Fluids 67, 117 (2026)](https://doi.org/10.1007/s00348-026-04232-z), supplied HAL v2. Sections 2.1–2.2, 3.3, 4–6 and appendices A–B. VICCTOR estimates displacements between two exposures. Its reported pair accuracy on other data cannot establish multi-frame identity, acceleration accuracy or superiority on our benchmark. The temporal extensions and tests below are our proposals.

## 1. What we have checked

On the Mac, all three OpenPTV2 stores are present and sealed. The 28 December re-score of their stored outputs and the earlier OpenLPT CLI output reproduced comparison.json byte for byte. No new full reconstruction was run. All methods use 50–99 inclusive, 49 transitions × 12,500 truth particles, a five-sample minimum over the complete run, and one-to-one assignment within 0.03 mm. A correct link must retain the truth identity. All manifest particles remain in the denominator. The second tolerance is 0.10 mm. Eligibility and backward processing use future information.

| Output | Correct links | Recall | Precision | Missing endpoint | Both present, broken |
|---|---:|---:|---:|---:|---:|
| OpenPTV2 1 px | 401,699 | 65.58% | 97.19% | 210,641 | 160 |
| OpenPTV2 0.41 px | 419,785 | 68.54% | 98.90% | 192,500 | 215 |
| OpenPTV2 holistic | 499,574 | 81.56% | 99.61% | 112,668 | 258 |
| Holistic + experimental bidirectional extension | 543,884 | 88.80% | 99.64% | 58,950 | 9,666 |
| OpenLPT STB | 591,466 | 96.57% | 99.71% | 20,179 | 855 |
| OpenLPT STB + same extension | 592,015 | 96.66% | 99.71% | 19,591 | 894 |

The extension is a benchmark-specific extrapolation, clean-peak test and triangulation with collision vetoes. It uses the known Gaussian shape. It does not implement VICCTOR. It gained 44,310 correct links without losing any previously correct link under this matcher. Yet fragmentations rose from 13,882 to 14,475. Even perfect joining at fixed support would reach only 553,550/612,500 = 90.38%. This upper bound motivates recovering new positions. OpenLPT gained 549 correct links with this same offline pass. Report that hybrid separately and retain it as a stronger control.

**Historical provenance.** The original Mac case is ~/Documents/Github/openptv_test_STB. Its run_log.jsonl records openptv2-batch, two_phase, direction both, frames 0–99. The final 1 px YAML and the saved pre-holistic band YAML match the recorded hashes (0adfc28fbb and 8f59919709 prefixes). Apart from output path, the parsed settings differ only in criteria.eps0, 0.0100 to 0.0041 mm at 0.01 mm/px. Both used cn, cnx, cny, csumg = 0.02, corrmin = 33, velocity bounds ±0.2 and dacc = 0.05. The subsequent batch command requested --shared-correction --holistic-rounds 2. The holistic store records later GUI detection/correspondence and tracking, with final YAML hash prefix b3a78b98ef and both flags. The current two_phase_tracking.py returns after running positive rounds, before the separate correction-only branch. Preserve this distinction when reproducing the older build (batch version 0.6.2.dev121). The Windows YAMLs used different thresholds. A clean rerun is required for causal attribution.

**Where the remaining gap occurs.** visibility_audit.py uses truth only after reconstruction. Count views with a rendered centre farther than 3 px from every other rendered centre. Use the smaller count at either endpoint. This proxy mixes crowding and visibility, and says nothing about whether a detector split a blob.

| Clear views | Eligible | Extension correct | OpenLPT correct | OpenLPT alone |
|---:|---:|---:|---:|---:|
| 0 | 15,450 | 5,808 | 12,173 | 6,415 |
| 1 | 85,115 | 55,069 | 75,047 | 20,108 |
| 2 | 203,519 | 177,378 | 196,537 | 19,411 |
| 3 | 221,701 | 219,037 | 221,084 | 2,186 |
| 4 | 86,715 | 86,592 | 86,625 | 49 |

Of 48,169 OpenLPT-only links, 45,934 (95.4%) occur at 0–2 clear views. The share varies from 77.2% at 2 px to 98.5% at 4 px. The 587 extension-only successes should be inspected alongside the failures. For deployment, use inferred overlapping pixel footprints and uncertainty, never truth masks.

**Image formation.** On frames 0, 24 and 49 in all four cameras, render_check.py used the true projected centres and the dataset's sampled Gaussian. Pixelwise maximum reproduced all 12 images exactly. Summation with clipping changed 347,253 pixels and had mean absolute error 14.99 grey levels on 289,847 pixels with two or more individual contributions ≥1. This isolates the compositing rule. It does not test the entire paper's PSF or infer real-camera physics. Under a maximum, a fully hidden emitter can leave zero positive residual. Motion and other views must keep that hypothesis alive.

**Real-data guardrail.** Repeated the nine-window real_check.py audit, with numerical differences below 1e-8 px. Pooling 1,702 WP1 and 1,705 WP2 views, hiding the central frame, linear → joint median errors were 0.2188 → 0.2045 and 0.2069 → 0.1961 px. P90 worsened from 0.4235 → 0.4357 and 0.4102 → 0.4175. Errors above 0.5 px rose from 139 to 200. All chains were prelinked and none contained repeated centroids. Keep linear prediction as a fallback. This test cannot establish identity recovery. In challenge.json, a separate idealized two-clean-view test, true brightness weights beat dropping merged observations in 31/32 pairs. Equal weights had worse median error than dropping them. Brightness must be estimated and its uncertainty carried forward.

## 2. Implementation order and decisions

| Stage | Implementation in the feature worktree | Verification and reason to stop |
|---|---|---|
| 0. Freeze controls | Preserve read-only stores. Rebuild in fresh output paths, save source revision, complete resolved YAML, commands, input checksums and stage times. Reproduce 1 px, band, band + correction only, band + two rounds, and band + both. | Confirm identical detection and correspondence inputs for the last four. Verify actual dispatch and compare both flags with rounds alone. On Windows first run one frame in a cancellable subprocess with a timeout. Log candidate counts, memory and capped fractions. Stop on inconsistent coordinates, runaway lists or partial writes. |
| 1. Image model | Extend pixel_fit.py experimentally with pixel-integrated Gaussian spots, per-camera gains, local background, nonnegative flux and saturation masks. Compare sampled, integrated and empirical PSFs. Use max composition for test_STB. Estimate WP1/2 profiles from isolated earlier frames. | Compare on withheld isolated spots and pairs. Include dark particles, clipping and adjacent bright neighbours. Check intensity conservation for additive rendering, zero residual for exact synthetic fixtures and finite-difference gradients. Reject a model that fits training pixels better while worsening held-out tails. |
| 2. Joint particle cloud fit | Adapt VICCTOR GPCO (§2.1.2, App. B). Join particles sharing pixels in any view into connected groups. Optimize 3D positions and flux simultaneously with robust loss. Use existing calibrated projection.py and pixel_fit.py controls. Precondition the position and flux variables with damped 4×4 curvature blocks. Compare with an unscaled solver at equal iteration cost. | First fix membership and time. Compare unchanged points, current per-camera fits and coupled fits. Test a whole small cloud against the grouped solution. Include halo neighbours and rebuild groups after moves. Report unresolved groups, condition estimates, position and intensity errors, tail errors, runtime and peak memory. |
| 3. Residual recovery | After each fit, use positive residuals to propose new emitters. Keep signed residuals for scoring. Compare existing merge_post.birth_points with local line-of-sight searches in small uncertain volumes. Add a candidate, refit old and new emitters together, then reopen local associations. Keep an explicit no-birth option. | Compare frozen old particles with full local refitting. Withhold camera pixels from both proposal and fit, rotate the withheld camera, and verify on the next unseen frame. Where fewer than two informative views remain, withhold time instead. Reject unsupported births. Stop on stable membership plus no gain on validation data, oscillation or budget exhaustion. |
| 4. Identity and consensus | Reconcile extended endpoints with one-to-one matching before adding a flow prior. Compare two_phase VFC off, existing local affine VFC, and a separate F-VFC-inspired soft inlier probability using nearby displacement hypotheses and an outlier component. Test the paper's relaxed final pass. | Do not equate existing VFC with the paper's F-VFC. Compare continuing, swapping, ending and leaving unmatched at crossings. Measure fragmented tracks, switches, correct triples and acceleration tails by shear. Keep a flow prior only where neighbouring motions predict held-out data. |
| 5. Multi-frame extension | Combine accepted stages with joint.py in 3-, 5- and 9-frame windows. Fit shared pixels once. Compare free flux, constant flux and slowly varying flux. Scale the motion penalty by measured uncertainty, permit high accelerations and retain a motion-only fallback. | Compare two-exposure, causal and offline variants at equal lookahead. Run forward and backward. Test blinks, crossings, dim tracers and acceleration bursts. Require improvement on blind identities as well as conditional fits. |
| 6. Escalate only if needed | If true particles never enter the candidate pool, compare sparse local MLOS + PVR-SMART (§2.1.1, App. A) with the epipolar initializer. Recompute voxel weights from image buffers until active tiles fit memory. Refine local peaks for seeds only. | Measure proposal recall before pruning, ghosts per true point, convergence and bytes per recovered link. Benchmark GPU/full-volume work only if the local search demonstrably misses recoverable particles. Do not copy another rig's intensity cutoff, voxel pitch or iteration count. |

### Proposed objective and first executable comparison

For a group, predict each image from background plus camera response to the projected emitters. Use each camera/time/pixel only once. Minimize robust noise-normalized image residuals plus optional uncertainty-weighted trajectory curvature and flux variation. Charge for extra emitters when comparing membership hypotheses. Limit the first experiment to one frame with fixed identities, then add time. Keep a record of candidates discarded at every cap. Optimize only on fitting pixels. Use a separate validation split to choose stopping parameters, leaving the test data untouched.

Start on development frames 0–49 with groups flagged by predictions from earlier frames. Include clean controls, missed positions and ambiguous forks. For each, save the raw patch, prediction, signed residual before and after, proposed positions, flux, uncertainty and acceptance reason. Audit failures by cause (no seed, poor fit, rejected, wrong assignment). Route ambiguous, unsupported groups to abstention. Do not infer visibility from the manifest in this step.

### Promotion rule

1. Score every stage against its immediate predecessor and both OpenLPT controls on the same images. Record gains and losses separately. A result must improve true-link recall at equal or better precision and avoid higher switch rate, worse upper-tail acceleration errors or reduced retention of true extreme events. No smoothing or extra lookahead for a single method.
2. Use synthetic truth for identity and motion. Report paired central differences in mm/frame and mm/frame² on test_STB. Include all eligible samples in coverage. Use Synthetic-CompleteTest for physical derivatives. Add independently seeded additive sequences spanning densities, calibrated noise, occlusion and spatial brightness drift. Keep previously inspected test_STB frames as regression data.
3. For WP1 and WP2 reserve disjoint recordings or time blocks. Remove the held-out camera or frame before detection and initialization. Report held-out residual, extremes, stability and false additions on negative controls. Verify transfer in both directions. Real images alone cannot certify identity or 3D truth.
4. Freeze tuning before independent replication. Use paired intervals over independent sequences, with temporal blocks for within-recording uncertainty. Require the lower confidence bound for recall improvement above zero and report precision uncertainty. If inconclusive, retain baseline. State hardware, wall time, memory, dropped hypotheses and user-visible cancellation latency.

### Reproduction

Run at the feature worktree root with the OpenPTV2 virtual environment active and PYTHONPATH including src and the worktree. See stb/README.md for the C++ reference. The argument below is the final snapshots directory, not a path to a single CSV. The scripts expect the Mac case paths specified in comparison.py and real_check.py.

```bash
export PYTHONPATH="$PWD/src:$PWD"
folder=/tmp/openptv3-stb/out/ConvergeTrack
python -m scripts.holistic.comparison "$folder"
python -m scripts.holistic.extend "$folder"
python -m scripts.holistic.visibility_audit "$folder"
python -m scripts.holistic.render_check
python -m scripts.holistic.real_check
python -m pytest -q tests/unit/test_holistic_*.py tests/unit/test_overlap_*.py
```

Artifacts beside this plan include comparison.json, extend.json, visibility_audit.json, render_check.json, motion.json, challenge.json and real_check.json. Timing fields vary. The current evidence supports the prioritization and the extension experiment. The VICCTOR-inspired optimizer and a matched independent win remain open.
