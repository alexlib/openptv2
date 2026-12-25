# OpenPTV3 research plan • 25 December 2026

**Can a common fit across particles, cameras and time recover more correct trajectories through overlap than Shake-The-Box while preserving the motion we want to measure?**

## Decision rule

Use the same raw image sequence, camera geometry, scoring frames, minimum track length and one-to-one truth matcher. No truth in prediction. The primary comparison is adjacent true links recovered at equal or better link precision. Also report correct links per eligible particle, missed and unmatched points, identity switches, fragmentation, position RMSE, velocity and acceleration errors, upper acceleration quantiles, runtime and memory when measured. Compare the same temporal bandwidth. Include an offline versus offline comparison and report any lookahead. Reject improvements obtained solely by discarding difficult tracks or suppressing real acceleration. A lower residual alone is insufficient.

Use pyOpenLPT test_STB, frames 50–99, 0.03 mm primary association and 0.10 mm sensitivity, tracks of at least five frames for all methods. Count all manifest particles, including missed ones. Separate a rerun of the named open implementation from its published summary and from commercial DaVis. If only published summary metrics are available, use their exact evaluator separately and leave unmatched metrics open. Include the existing OpenPTV2 holistic run. The development and test sequences already have some prior exposure. Require replication on a fresh density or overlap challenge and uncertainty by independent sequence before claiming general superiority.

## Execution order

1. **Freeze reference data.** Record versions, coordinate conventions, calibration, input counts, time units, settings and file provenance. Test projection and match correctness with known examples. Establish a reproducible STB comparator.
2. **Fit continuous paths together.** Freeze input track identities first. Optimize calibrated multi-view residuals and time regularity jointly over a window. Represent a shared observation once with contributions from its members. Compare unchanged input, trajectory-only smoothing, robust separate fits and coupled fits. Check a range of regularization strengths on development data. Report results on omitted measurements and on matched truth with identical support.
3. **Diagnose remaining losses.** Count true links with neither, one or both endpoints reconstructed, and losses in the association step. If missing observations dominate, prioritize reappearance and new particles. If swaps dominate, reopen discrete assignments. If motion errors grow in the tails, relax the prior. Keep failures visible.
4. **Challenge observability.** Include a controlled case with fewer than three isolated views at every instant. Perturb brightness, overlap duration, image noise and calibration independently. Report group conditioning, abstentions and failures. Test actual detected pixels after idealized controls.
5. **Open the discrete search.** Seed alternatives from unclaimed image evidence and track ends, allow continuation, swap, birth, exit and no match. Refit local groups, score on unused pixels and charge for extra particles. Only then consider spatial gradients. Compare against a motion-only control before accepting each addition.
6. **Validate transfer.** Run Synthetic-CompleteTest and both WP recordings. Hold out samples and test contamination by earlier four-view reconstruction. Distinguish experimental consistency from known identity. Require robust gains on a separate matched STB challenge before promoting a new default.

Each milestone gets a runnable script, a check against its preceding baseline and a recorded decision. Keep source inputs and the production tracker unchanged. Results and amendments go in a separate log.
