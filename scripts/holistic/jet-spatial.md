# Spatial calibration and motion in the water jet

Experiments on 100 frames each of Sequence6 and Sequence7. The selected camera files in jet_cal were unchanged. All new models are experimental. Source and output root on this Mac is /Users/alex/Documents/ChatGPT/openptv3. The reversal audit supplies jet_audit/False, True and pairs.csv. Entry points below use the activated OpenPTV2 environment with PYTHONPATH pointing to the overlap worktree. Use a fresh output directory for each batch pair.

## Calibration test

Use jet_spatial.py to collect four-camera track interiors away from the image edge and extract original-image centroids at 15% and 60% of the local signal. Neither simple centroid improved median vertical pair agreement over the original detector. jet_residual.py fits a cubic XYZ field and optionally speed to the vertical difference between the 12 and 03 triangulations. A position-only correction reduced upper-tail errors but generalized unevenly. A motion term reduced some errors. In jet_challenge.py a joint XYZ cubic plus three velocity components yielded apparent diagonal slopes of −0.41, +1.68, −0.72 ms and −0.40, +2.80, −0.30 ms in the first 45 frames. They give little support to imposing a single delay. Velocity range and uncertainty differ by axis. These slopes do not measure actual synchronization.

jet_refit.py fits 800 samples drawn from Sequence6 frames 2–45 with inverse track frequency weights plus plate observations. It reserves every fourth target starting at index 1. Compare saved and reloaded camera models on the same detections. Sequence6 uses 1,345 four-view observations from 140 disjoint IDs at frames 56–99. Sequence7 uses 17,893 observations. These are held out of the new fit, with prior calibration and selection history shared. Results are exploratory. Plate RMS uses OpenPTV numbered dots, different from the earlier custom centroid measurement.

| Model | Plate RMS px | Sequence6 median / p90 px | Sequence7 median / p90 px |
|---|---:|---:|---:|
| Current | 0.787 | 0.430 / 1.205 | 0.481 / 1.072 |
| Exterior and shared glass | 0.794 | 0.424 / 1.151 | 0.472 / 1.041 |
| Also lens, principal point and affine terms | 0.724 | 0.384 / 1.041 | 0.432 / 0.974 |
| Same, double plate weight | 0.555 | 0.510 / 1.295 | 0.523 / 1.229 |

Rerun jet_reverse_runs.py for each input, followed by reversal_audit.py with jet, jet_disputes.py and jet_pairs.py as in reversal_audit.md. Output folders under jet_spatial are rev6, rev7 and base7. Baseline Sequence6 is jet_audit. Use the corrected conventional and sequence7 inputs and replace only the eight calibration files in isolated copies for the lens variant. The new calibration increased retained links from 33,873 to 34,213 and 34,813 to 35,242. Partner-conflict links decreased from 40 to 14 and 10 to 4. Total disputed links changed from 563 to 519 and 363 to 393. The median Y separation in the original 23 cases decreased from 0.162 to 0.154 mm. jet_retention.py checked identical detection IDs and coordinates. Of 30 complementary splits across both sequences, 23 still yielded two separate pairs and seven yielded a three-observation grouping. None grouped all four original detections. No automatic calibration replacement.

## Symmetric image test

jet_bridge.py uses existing links to identify adjacent observations. jet_blind.py removes that dependence. Within each camera, enumerate pairs at t−1 and t+1 up to 50 px apart. Require extrapolated positions at t±2 to have detections within 1.5 px. Predict the center by interpolation. No center observation or 3D link enters generation. Select the nearest prediction to each disputed detection for scoring. The disputed test population was selected by prior 3D tracking. This measures temporal support conditional on that selection. It does not prove a common physical identity. The four controls are displaced by 24 px along either image axis.

At 0.5 px, 87/92 and 28/28 detections were supported, versus 1/480 shifted controls. All four cameras passed in 18/23 and 7/7 cases. Reversed predictions matched exactly. Inspect jet_blind_plot.py and the figure for a displaced centroid at frame 37. Do not merge solely on this test. Next compare one continuous 3D path against two independently supported paths over the same window, with explicit unresolved outcomes.

![Measured and predicted particle centers](camera3.png)
