# Non-Intrusive Calibration Plan (Cold-Start to Refractive OpenPTV2)

**Date:** 2026-12-12  
**Branch / Worktree:** `feat/nonintrusive-calibration` (`/Users/alex/Documents/Github/openptv2-wt-nonintrusive-cal`)  
**Sources:**
- `StereoCalibrationFromPTVData` (Kolotov 2013): track-based cross-camera matching without epipolar geometry, IRLS `F`, `calcRtFromFK`.
- `MultiCamSelfCal` (Svoboda, Martinec, Pajdla 2003/2005, BiWi-TR-263): single-point rank-4 projective factorization, missing-data completion, Euclidean stratification, and iterative radial distortion.
- `openptv2`: `selfcal.joint_self_calibrate`, `vsc.dumbbell`, `calibration_import.calibration_from_opencv`, `calibration_seed`, `synthetic_rig.TruthRig`, and `MmLut` multimedia ray-tracing.

---

## 1. Why This Is Needed

`openptv2` currently has strong **refinement** tools (`vsc.run`, `autocalibration.tracer_self_calibrate`, `selfcal.joint_self_calibrate`, `vsc.dumbbell`), but **all of them require an existing `.ori` that is already close enough for epipolar correspondence**:
- `vsc.run` aborts if fewer than `200` particles match consistently.
- `vsc.dumbbell` / `selfcal.Dumbbell` refines an already-good calibration, but gets trapped in local minima if started from scratch—especially for a **short** wand $L$ where orientation leverage is small.

Without a physical calibration plate inside the tank, we need **cold-start** methods that establish correspondences and initial camera poses from **sparse particles or a small wand**, and then hand off to `openptv2`’s refractive bundle adjustment.

---

## 2. Two-Stage Architecture

Every non-intrusive method follows the same two-stage pattern:

```text
[Stage 1: Cold-Start / Loose-Guess Bootstrap]
   ├─ Idea 1 (1 bright particle, >=3 cams, no guess)   ──► Svoboda rank-4 + Euclidean stratification
   ├─ Idea 2 (~10 bright particles, >=2 cams)          ──► Track-based matching (StereoCal / loose-epi)
   └─ Idea 3 (short wand / mini-dumbbell, >=2 cams)    ──► Stage 1 on midpoint/tips + scale lock
          │
          ▼  Initial Calibration list (pinhole/radial) + obs_px (N, C, 2) with NaNs
[Stage 2: Refractive Metric Refinement in openptv2]
   └─ openptv2.selfcal.joint_self_calibrate(..., dumbbell=...) with MmLut (n1, n2, n3, d)
          │
          ▼
[Verification]
   └─ cross_camera_rcm, held-out reprojection RMS, 3D affine/metric error vs TruthRig
```

**Why two stages?**  
Stage 1 assumes a **pinhole** camera model (plus optional radial distortion), which cannot represent air–glass–water refraction (`mmp_n3 != 1`). However, Stage 1 gets the cameras into the global convergence basin of `openptv2`, where Stage 2 (`joint_self_calibrate` with `MmLut` active) absorbs the true refractive geometry.

---

## 3. Detailed Design of the Three Ideas

### Idea 1: Single Particle (Unknown Initial Guess, $\ge 3$ Cameras)
* **Module:** `src/openptv2/nonintrusive/svoboda.py` (pure Python/NumPy/SciPy, no Octave/MATLAB dependency).
* **What:** A single bright particle (or laser/LED spot) moving through the volume over ~200–500 frames.
* **Why:** 1-to-1 correspondence per frame (zero ghosts), works with **no initial `.ori` guess**, and handles partial camera visibility (occlusions).
* **How:**
  1. **Single-blob detection:** Detect blobs per frame/camera using `openptv2` target recognition; keep observations with a single clean bright blob (rejecting merged/streaked frames).
  2. **Pairwise RANSAC 7-point `F`:** Validate correspondences across camera pairs and discard outliers/reflections.
  3. **Projective depths & missing-data completion:** Estimate Sturm–Triggs projective depths $\lambda_j^i$ from fundamental matrices/epipoles and fill unobserved entries via rank-4 subspace completion (Martinec–Pajdla).
  4. **Rank-4 SVD & Euclidean stratification:** Factorize $W_s = P X$ and solve for the $4 \times 4$ rectifying homography $H$ imposing zero skew, square pixels, and principal point near image center (yielding $K_i, R_i, t_i$ for each camera).
  5. **Convert & Stage 2:** Convert $(K_i, R_i, t_i)$ into `openptv2` `Calibration` objects (with `pix_x, pix_y` and `MmNp`), optionally align to approximate camera centers (`seed_rig` / Umeyama similarity) if known, and run `selfcal.joint_self_calibrate` with `MmLut`.
* **2-camera fallback:** When $C = 2$, use `IRLS`/`RANSAC` `F` + SVD Essential decomposition (`calcRtFromFK` with nominal `f0, Cx0, Cy0`).

### Idea 2: ~10 Larger, Brighter Sparse Particles ($\ge 2$ Cameras)
* **Module:** `src/openptv2/nonintrusive/sparse_tracks.py`
* **What:** ~10 larger/brighter particles (distinguishable from dim tracers by area/`sum_grey`) recorded over ~100–300 frames.
* **Why:** 10× faster volume coverage than a single particle, works in natural flow without waving a target, and works with **2 or more cameras**.
* **How:**
  1. **Bright-particle filtering & 2D tracking:** Filter detected targets by `sum_grey` / pixel area, then link per-camera 2D detections into smooth 2D tracks (or `SuperSlice`-style temporal projections).
  2. **Cross-camera track matching:**
     * *Mode A (Unknown guess, moderate vergence):* Symmetric nearest-neighbor matching on 2D track descriptors `[CentroidX, CentroidY, MajorAxisLength, MinorAxisLength, Orientation]` (from `StereoCalibrationFromPTVData`), followed by `IRLS` `F` estimation and `E` decomposition (or Svoboda if $\ge 3$ cams).
     * *Mode B (Rough initial guess from `seed_from_lookat` or bumped `.ori`, arbitrary vergence):* Match 2D tracks across cameras using **track-averaged loose epipolar distance** (15–30 px band) + temporal overlap + 2D motion consistency.
  3. **Subpixel extraction & Stage 2:** Extract subpixel centroids per frame along matched tracks and run `joint_self_calibrate` with `MmLut`.

### Idea 3: Short Wand / Mini-Dumbbell (Unknown Guess + Metric Scale)
* **Module:** `src/openptv2/nonintrusive/wand.py`
* **What:** A short rigid wand of known length $L$ (e.g., $L = 10\text{--}30\text{ mm}$) with two bright tips (or an elongated rigid particle whose two endpoints are resolvable) moved through the volume over ~150–300 frames.
* **Why:** Locks **absolute metric scale (`mm`)** inside the refractive fluid without a plate, and removes the need for a good initial `.ori` guess that `vsc.dumbbell` currently requires.
* **How:**
  1. **Endpoint extraction:** Detect 2 blobs per camera per frame (or fit the major axis of an elongated wand blob to extract its two endpoints).
  2. **Stage 1 (Unscaled pose from scratch):** Compute the per-frame midpoint (or track both tips) and run Idea 1 ($\ge 3$ cams) or Idea 2 ($2$ cams) to obtain unscaled camera poses $(K_i, R_i, t_i)$ and `F` matrices.
  3. **Tip disambiguation & deterministic scale lock:** Using the Stage 1 poses, resolve the 2-way tip correspondence per frame by epipolar/triangulation residual, triangulate $(X_A, X_B)$, compute $L_{\text{unscaled}} = \text{median}(\|X_B - X_A\|)$, and **rescale all camera translations $t_i$ by $s = L_{\text{true}} / L_{\text{unscaled}}$**.
  4. **Stage 2 (`openptv2` Dumbbell + Multimedia BA):** Run `joint_self_calibrate(..., dumbbell=Dumbbell(obs_px, L_true))` with `MmLut` enabled, spanning diverse 3D orientations ($u_z^2 \in [0, 1]$).

---

## 4. Synthetic Image Generator & Ground-Truth Verification

To validate every step from **cold start to well-calibrated `openptv2`**, we will build a reusable synthetic test generator (`src/openptv2/nonintrusive/synth.py`) using `openptv2.synthetic_rig.TruthRig`:
1. **Truth Rig:** 4-camera cavity-like refractive setup (`mmp_n1 = 1.0`, `mmp_n2 = 1.49`, `mmp_n3 = 1.33`, `d = 10.0 mm`, radial/decentering distortion) via `TruthRig.from_cals`.
2. **Realistic Image Rendering:** Project 3D particle/wand positions to `(x, y)` via `TruthRig.project()`, then render 8-bit grayscale images with 2D Gaussian PSFs (`gx = x - 0.5, gy = y - 0.5` matching `openptv2`’s `targ_rec` convention), realistic background noise, and optional random occlusions/distractor specks.
3. **Full End-to-End Cold-Start Tests (`tests/unit/test_nonintrusive_cal.py`):**
   * **Test 1 (Idea 1):** Render 250 frames of 1 moving bright particle with 15% occlusions → detect from images → run cold-start Svoboda + Stage 2 `joint_self_calibrate` (with **no** initial `.ori`) → verify RCM $< 0.10\text{ mm}$, reprojection RMS $< 0.5\text{ px}$, and affine-aligned 3D error $< 0.2\text{ mm}$.
   * **Test 2 (Idea 2):** Render 150 frames of 10 bright particles (+ dim background noise) → detect & 2D-track → match tracks from a perturbed `seed_from_lookat` guess ($\pm 5^\circ$ / $\pm 15\text{ mm}$) → Stage 2 `joint_self_calibrate` → verify RCM $< 0.10\text{ mm}$ and 3D error $< 0.2\text{ mm}$.
   * **Test 3 (Idea 3):** Render 200 frames of a short wand ($L = 12\text{ mm}$) → detect 2 tips from images → cold-start Stage 1 + scale lock + Stage 2 `joint_self_calibrate(..., dumbbell=...)` (with **no** initial `.ori`) → verify metric scale error $< 0.5\%$, RCM $< 0.10\text{ mm}$, and camera position error $< 0.3\text{ mm}$.
