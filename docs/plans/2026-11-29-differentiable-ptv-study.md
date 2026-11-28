# Study of `feature/differentiable-ptv-autoresearch` (2026-11-29)

One commit (`68a93bd9`, 2026-08-13, 2357 lines) on top of an old main. The branch stays on the remote until the user decides. The study
did not install torch (the user declined the download), so the torch functions were read, and the ideas were tested in numpy against
the truth benchmark (`scripts/synth_bench.py`). Scripts: `scripts/study_differentiable/`.

## 1. What the branch holds

| Part | What it is | Verdict |
|---|---|---|
| `differentiable/` (torch) | soft threshold, soft-argmax and moment centroiding, a pinhole projection with Brown distortion, closest point between two rays, a Sinkhorn matcher, a soft link matrix, a Savitzky-Golay filter as a convolution, a physics loss (kurtosis of the acceleration, spectrum, track length, reprojection, ghost entropy) | a parallel toy pipeline: two ideal cameras, no multimedia, no connection to detection, matching or tracking of openptv2 |
| `autoresearch/` | Sobol indices (Saltelli, scipy only), Adam for torch objectives, `differential_evolution` for black boxes, a CLI `openptv2-autotune`, an objective that runs the toy pipeline | the Sobol part is sound and tested against the analytic case; the rest depends on the toy pipeline |
| `benchmarking/jhtdb_client.py` | one HTTP request per point to the JHTDB service; falls back to an Ornstein-Uhlenbeck walk | untested against the real service (no network here); the fallback duplicates `scenario.py` |
| `benchmarking/synthetic_optical_projector.py` | Gaussian blobs, laser sheet, noise, ghosts through `CameraRig` | overlaps the L2 renderer of `synth_bench.py` and `scenario.py` |
| NaN guard in `track_kernels_track3d.py`, `LazySubmodule` fix | two small fixes | already in main (checked) |
| marimo dashboard, `pyproject` extra `differentiable` | | needs torch and MoLab, not tested |

Main has meanwhile `benchmarking/param_search.py`, which already tunes the tracker against the acceleration kurtosis with a coordinate search.

## 2. Does the central claim hold? "Tune to the Lagrangian physics (acceleration kurtosis)"

The plan uses `|K_a(tracks) - K_a(truth)|` as the target that the tuning should minimise. Test: for every finished tracker run of
three benchmark cases (39 runs: plain `two_phase`, spatial-consensus variants, merged-blob loop, the oracle), compute K_a of the tracks
(Savitzky-Golay, window 7, tracks of 15+ points, no truth needed) and compare with the true errors.
`kurtosis_vs_truth_error.py`.

| case | true K_a | Spearman(|dKa|, velocity error vErrC) | Spearman(|dKa|, acceleration error) |
|---|---|---|---|
| 1x | 45 | -0.02 | -0.23 |
| 2x | 44 | +0.10 | -0.16 |
| 4x | 47 | +0.11 | -0.15 |

**|dKa| carries no information about the true error.** Even the oracle (perfect linking of the same points) has K_a 17 to 19 against
44 to 47 of the truth, because the position noise of the measurement adds Gaussian acceleration noise that pulls the kurtosis towards 3,
and the filter cannot remove it. The kurtosis of a track set measures the noise, the filter window and which particles were kept; the
links are a small part of it. A tuner that minimises |dKa| would tune the noise level, not the tracker. (The consensus runs have lower K_a
and lower velocity error at the same time: that is a coincidence of two effects, not a measure.)
A kurtosis target needs a noise model to be usable; the real use of acceleration statistics is as a check of a finished result,
not as a loss.

## 3. Soft (differentiable) centroiding against the plain centroids

Blobs of sigma 1.2 px, 9 x 9 patch, noise 3 grey, random sub-pixel centres; rms error of the centre in px
(`centroid_estimators.py`, numpy copies of the torch code):

| peak | hard threshold, grey weights (best t) | hard threshold, weights grey - t (best t) | soft gate + moment centroid (best t) | soft-argmax |
|---|---|---|---|---|
| 60 | 0.092 | 0.064 | 0.066 | 0.114 |
| 120 | 0.053 | 0.034 | 0.032 | 0.094 |
| 220 | 0.031 | 0.019 | 0.019 | 0.192 |

* The soft-gate moment centroid is as good as the best hard-threshold centroid with grey - t weights, not better. Its real advantage is
  that the error stays flat when the threshold gets large (a hard threshold above the peak fails, 5.7 px); the optimum of the threshold
  is wide, so a gradient is not needed to find it (a one-parameter scan does).
* `soft_argmax_2d` is not a centroid estimator for a Gaussian blob: the softmax of the grey values puts the weight on the brightest pixels
  and the error grows with the amplitude (0.19 px at peak 220). It should not be used for centroiding.
* Isolated blobs are centred to 0.02 to 0.03 px; the benchmark's 0.08 px is dominated by merged blobs (the earlier studies). The choice of
  the centroid formula is not where the error is.

## 4. Sensitivity analysis on the real tracker (the part worth keeping)

The branch's idea of "which parameters actually move the result" is right, and its Sobol code is a few lines of scipy. We ran it on the
real tracker: 224 runs of `two_phase` on the 4x benchmark case (60 frames), five parameters, Saltelli sampling, base size 32
(`sobol_two_phase.py`). Outputs: velocity error on the common set (vErrC) and yield.

| parameter (range) | effect on vErrC | effect on yield |
|---|---|---|
| `vfc_gate` (0.1 to 1.0 mm/frame) | dominant (total-order index about 1) | dominant |
| `vfc_radius` (5 to 15 mm) | none | none |
| `leaf_weight` (0 to 3) | none | none |
| `max_gap` (1 to 3) | negligible (corr. 0.11) | negligible |
| `confirm_auto` (2 to 8) | none | none |

(The first-order indices of a base size of 32 are noisy, some are negative; only the order is reliable. 224 runs, 6 workers, about 8 min.)
The span over the whole space is small outside the gate: sd 0.019 of vErrC; most of it is the gate. `leaf_weight`, `confirm_auto`,
`vfc_radius` can be left alone at this density.

**The best sample is a trap.** The lowest vErrC (0.297, 24 % below plain `two_phase`'s 0.390) has gate 0.11 and a yield of 0.175 against
0.227: the optimiser found that throwing away a quarter of the particles lowers the error of the rest. Binned by gate:

| gate | vErrC | yield |
|---|---|---|
| 0.10 to 0.25 | 0.339 | 0.206 |
| 0.25 to 0.40 | 0.369 | 0.224 |
| 0.40 to 0.60 | 0.381 | 0.227 |
| above 0.60 | 0.385 | 0.227 |

Any automatic tuner needs the error and the yield together (a constraint on the yield, or a Pareto front) or it will tune to emptiness. The branch's
loss has a track-length reward for this, but it is the term that does not depend on the parameters differentiably, and the
whole is anchored on a kurtosis that is uncorrelated with the error (section 2).

## 5. What is not worth taking

* Gradients through the pipeline: the real bottlenecks of openptv2 are discrete (merged blobs, association, broken tracks); the soft operators
  are, at best, equal to the existing hard ones (section 3) and a soft Sinkhorn plan converges to the Hungarian assignment `two_phase` already uses
  (it would add a confidence, not accuracy; untested). Nothing was found that a gradient finds and a scan or a Sobol run does not.
* A torch dependency (about 200 MB) for it.
* The JHTDB client without a test against the service; the second renderer.

## 6. Recommendation

1. **Drop** the torch pipeline (done: the branch's remote was deleted on request, tip `68a93bd9` is in the backup bundle), the dashboard and the `differentiable` extra (the remote branch can then be archived: its tip is in the backup bundle).
2. **Keep, as a small PR** (done: this PR): `benchmarking/sensitivity.py` (Saltelli/Sobol, scipy only, with the analytic test), and the two study scripts
   (`sobol_two_phase.py`, `kurtosis_vs_truth_error.py`) as the record. Add the yield to every tuning objective.
3. **Do not** use |dKa| as a target. If `param_search.py`'s `fluidity_score` is used, its kurtosis term has the same problem (it rewards less noise
   and fewer particles); consider replacing it with the benchmark's common-set error plus yield.
4. Open question for the user: a real-DNS ground truth (JHTDB) would give the benchmark true turbulent accelerations instead of the synthetic
   flow; worth a separate test of the client with network access.
