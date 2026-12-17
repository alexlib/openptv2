# Non-Intrusive Cold-Start Multi-Camera Calibration for Refractive PTV

!!! abstract "Overview & Publication Scope"
    This document presents a **two-stage, plate-free, cold-start calibration framework** for multi-camera Particle Tracking Velocimetry (PTV) through refractive interfaces (air–glass–fluid):
    
    1. **Refractive Svoboda Extension (Idea 1)**: Extends Svoboda, Martinec, & Pajdla’s single-point projective factorization and Euclidean stratification to **multimedia refractive PTV** by coupling a pure-Python cold-start bootstrap with `openptv2`’s `MmLut` ray-tracing bundle adjustment.
    2. **Sparse Bright-Particle Track Matching (Idea 2)**: Adapts Kolotov’s (2013) track-based cross-camera correspondence—matching temporal trajectories instead of single-frame blobs—to ~10 large/bright particles amidst dim regular tracers.
    3. **Short-Wand Cold-Start + Metric Scale Lock (Idea 3)**: Removes the good-initial-guess requirement of `openptv2`’s existing dumbbell calibration by bootstrapping unscaled poses from wand midpoints, locking scale deterministically from a short known length $L$, and refining under `MmLut` + `Dumbbell` constraints.

---

## 1. Why Existing Methods Fall Short

Standard PTV calibration relies on a physical 3-D target or multi-plane plate placed inside the test section. When the facility cannot be opened—or when cameras are bumped, shifted, or re-aimed after setup—existing self-calibration tools (`openptv2.vsc.run`, `tracer_self_calibrate`, `vsc.dumbbell`) **require an initial `.ori` already close enough for epipolar matching** (typically within 1–2 px, or a few mm/deg for dumbbell refinement).

Meanwhile, classical targetless computer-vision methods (`MultiCamSelfCal` by Svoboda et al., 2005; `StereoCalibrationFromPTVData` by Kolotov, 2013) assume **pinhole cameras** (plus radial distortion) and **cannot model refraction** across air–glass–liquid walls (`n1 -> n2 -> n3`).

Our solution bridges both worlds in **two stages**:

```mermaid
flowchart LR
    A["Raw 8-bit Images<br>(1 particle / 10 bright / short wand)"] --> B["OpenPTV2 Target Recognition<br>(subpixel grey-weighted centroids)"]
    B --> C["Stage 1: Cold-Start Bootstrap<br>(Pinhole + RANSAC F + Stratification / E-sweep)"]
    C --> D["Unscaled / Approximate .ori<br>+ Clean Multi-Cam obs_px"]
    D --> E["Optional Scale Lock<br>(Wand L_true / L_unscaled or Rough Centers)"]
    E --> F["Stage 2: Refractive Bundle Adjustment<br>(openptv2.selfcal.joint_self_calibrate + MmLut)"]
    F --> G["Calibrated .ori / .addpar<br>(RCM < 0.10 mm, RMS < 0.4 px)"]
```

---

## 2. Idea 1: Refractive Extension of Svoboda Single-Particle Calibration

**Module:** `src/openptv2/nonintrusive/svoboda.py`  
**Minimum cameras:** $\ge 3$ (with a 2-camera Essential-matrix fallback).  
**Initial `.ori` required:** **None.**

### Step-by-Step Algorithm

```mermaid
flowchart TD
    S1["1. Detect single bright blob per frame/cam<br>(reject multi-blob or blurred frames)"] --> S2["2. Pairwise 8-pt RANSAC F<br>(discard reflections & outliers)"]
    S2 --> S3["3. Sturm-Triggs projective depths<br>+ Rank-4 SVD missing-data fill"]
    S3 --> S4["4. Dual Absolute Quadric Stratification<br>(or Multi-View E-sweep for narrow FOV)"]
    S4 --> S5["5. Sparse-Jacobian Pinhole BA<br>(soft_l1 loss, camera 0 fixed)"]
    S5 --> S6["6. Convert to OpenPTV2 Calibration<br>+ Stage 2 MmLut joint_self_calibrate"]
```

1. **Single-blob detection**: `extract_single_particle_obs` keeps frames where each camera sees at most one bright blob above `min_sumg`, yielding `obs_px (N, C, 2)` with `NaN` for occluded/dropped views.
2. **Pairwise RANSAC `F`**: `_reject_pairwise_outliers` computes Hartley-normalized 8-point fundamental matrices across camera pairs and drops observations that fail epipolar consensus (`votes < pair_count` for $\ge 3$ cameras).
3. **Projective factorization & Euclidean stratification**:
   - Estimates projective depths $\lambda_j^i$ from the reference camera’s fundamental matrices and completes missing entries via iterative rank-4 SVD (`_estimate_projective_depths_and_fill`).
   - Solves for the Dual Absolute Quadric $\Omega^*$ (`_euclidean_stratify`) imposing zero skew, square pixels, and centered principal point.
   - **PTV telephoto safeguard**: Narrow-FOV PTV lenses (e.g. $100\text{ mm}$ lens on a $640 \times 512$ sensor, $f \approx 5833\text{ px}$) make the linear DAQ system ill-conditioned ($f^2$ scaling $\sim 300\times$ larger than principal-point terms). When DAQ produces out-of-bounds intrinsics, `_is_sane_intrinsics` automatically triggers `_multiview_essential_init`, which sweeps a coarse focal-length grid, decomposes $E_{0,c} = K_0^T F_{0,c} K_0$ with cheirality, and chains relative baseline scales linearly.
4. **Refractive handoff (`Stage 2`)**: Converts $(K_i, R_i, t_i)$ via `calibration_from_opencv` (attaching `ControlPar.mm` refractive indices $n_1, n_2, n_3$ and glass thickness $d$) and runs `joint_self_calibrate` with `MmLut` ray-tracing enabled.

### Synthetic Refractive Validation (4-Camera `cavity_rig`, $n_3 = 1.33$, $d = 6\text{ mm}$)

![Idea 1 Camera Snapshots](images/nonintrusive/fig1_idea1_camera_snapshots.png)

![Idea 1 Stage 1 vs Stage 2](images/nonintrusive/fig2_idea1_stage1_vs_stage2.png)

* **Observed metrics** (`scripts/generate_nonintrusive_cal_figures.py`):
  * Stage 1 (pinhole) RMS: `0.067 px` $\rightarrow$ Stage 2 (`MmLut` refractive) RMS: `0.057 px`
  * Cross-camera Ray-Convergence Miss (RCM) median: `0.0557 mm` $\rightarrow$ `0.0542 mm` (below the `0.10 mm` target)
  * Affine-aligned 3-D error vs. `TruthRig`: `0.0528 mm` median

---

## 3. Idea 2: ~10 Larger, Brighter Sparse Particles (Kolotov Track-Matching Extension)

**Module:** `src/openptv2/nonintrusive/sparse_tracks.py`  
**Minimum cameras:** $\ge 2$.  
**Use case:** Natural flow with ~10 larger/brighter seeding particles mixed into regular dim tracers, starting from a rough initial guess (e.g. bumped `.ori` or `seed_from_lookat` off by 20–50 px—far beyond `vsc.run`’s 1–2 px limit).

### Why Temporal Tracks Beat Single-Frame Blobs
In Kolotov (2013), particles are matched across cameras using **2-D trajectory segments** rather than isolated points. We extend this to `openptv2` with:
1. **Intensity/area gating (`filter_bright_blobs`)**: Rejects dim background tracers (`sum_grey < min_sumg` or `n_px < min_n_px`).
2. **2-D per-camera tracking (`track_2d_per_camera`)**: Linear-velocity-predicted Hungarian linking.
3. **Cross-camera track matching (`match_tracks_across_cameras`)**:
   - With a rough `init_cals`: matches tracks using OpenPTV2 ray-tracing epipolar cost (`_two_cam_epipolar_cost`) + **triangle-closure verification** across non-reference camera pairs.
   - Without `init_cals` (moderate vergence): symmetric nearest-neighbor matching on 5-D track PCA descriptors `[cx, cy, major, minor, angle]`.
4. **RANSAC + Annealed Refractive BA + Polish**: `_reject_pairwise_outliers` strips track-crossing jumps, `joint_self_calibrate(..., anneal=(15.0, 4.0, 1.0))` pulls in 20–40 px initial errors, and a post-BA `2.5 px` trim + polish pass locks onto pure inliers.

![Idea 2 Sparse Tracks](images/nonintrusive/fig3_idea2_sparse_tracks.png)

* **Observed metrics** (10 bright particles + 12 dim distractors, perturbed initial guess):
  * Clean multi-camera points recovered: `185`
  * Polish RMS: `0.66 -> 0.178 px`
  * Cross-camera RCM median: `0.0273 mm`

---

## 4. Idea 3: Short Wand Cold-Start + Deterministic Scale Lock

**Module:** `src/openptv2/nonintrusive/wand.py`  
**Minimum cameras:** $\ge 2$ ($\ge 3$ for full unknown-guess Svoboda).  
**Initial `.ori` required:** **None.**

### Solving the Dumbbell Cold-Start & Short-$L$ Problem
`openptv2.vsc.dumbbell` requires a good initial `.ori` and can stall in local minima when started $> 3\text{ mm}$ from truth, especially for a **short** wand $L$. We eliminate both limitations:
1. **Midpoint Bootstrap (Stage 1)**: Extract frames with 2 bright tips per camera (`_extract_wand_frames`) and run `svoboda_calibrate` on their **2-D midpoints**—requiring **zero initial `.ori`**.
2. **Tip Disambiguation & Scale Lock (Stage 1.5)**: Test both tip permutations per frame via DLT triangulation, keep consistent frames, compute $L_{\text{unscaled}} = \text{median}(\|X_B - X_A\|)$, and **rescale all camera translations by $s = L_{\text{true}} / L_{\text{unscaled}}$**.
3. **Refractive Dumbbell BA (Stage 2)**: Run `joint_self_calibrate(..., dumbbell=Dumbbell(obs_px, L_true, xyz0=xyz_scaled), free_cc=True)` with `MmLut`.

![Idea 3 Short Wand](images/nonintrusive/fig4_idea3_short_wand.png)

* **Observed metrics** ($L = 12.0\text{ mm}$ short wand, zero initial `.ori`):
  * `L_unscaled = 0.052` $\rightarrow$ deterministic scale factor `232.03`
  * Stage 2 RMS: `5.16 -> 0.334 px`
  * Recovered wand length median: `12.045 mm` (**0.38% relative error**)
  * Cross-camera RCM median: `0.0788 mm`

---

## 5. Step-by-Step Tutorials

### Prerequisites: Collecting Physical Metadata

Before running any non-intrusive calibration, record these physical parameters in `parameters_Run1.yaml`:

1. **Sensor & Optics:** `imx`, `imy` (pixels), `pix_x`, `pix_y` (mm/pixel, e.g. `0.014` for Mikrotron EoSens GE), and lens focal length `f_mm` (e.g. `60.0 mm`).
2. **Refractive Interfaces (`ptv.mmp_*`):** `mmp_n1` (air, `1.0`), `mmp_n2` (glass wall, `1.49`), `mmp_n3` (water/fluid, `1.33`), `mmp_d` (glass thickness in mm, e.g. `8.0`), and the glass-wall plane distance `z_glass` (mm) from the volume center.
3. **Particle Discrimination:** Intensity/area thresholds (`sumg_min`, `nnmin`..`nnmax`) separating bright calibration beads/wand tips from dim tracers.

---

### Tutorial A: Single Moving Particle (`calibrate_single_particle`)

Use when you can sweep **one bright LED, fluorescent bead, or bubble** through the measurement volume over `100–300` frames ($\ge 3$ cameras, no initial `.ori` required):

```python
from pathlib import Path
from openptv2.algorithms.parameters import ControlPar
from openptv2.config.parameter_manager import ParameterManager
from openptv2.algorithms.parameter_converters import get_target_par
from openptv2.nonintrusive import calibrate_single_particle
from openptv2.nonintrusive.svoboda import extract_single_particle_obs
from openptv2.nonintrusive.synth import detect_targets_in_sequence

pm = ParameterManager()
pm.from_yaml("parameters_Run1.yaml")
cpar = ControlPar.from_yaml("parameters_Run1.yaml")
tpar = get_target_par(pm.parameters)

# 1. Detect blobs across frames [10001..10200]
detections = detect_targets_in_sequence(Path("img"), tpar, cpar, first=10001, last=10200)

# 2. Keep frames with at most 1 bright blob per camera
obs_px = extract_single_particle_obs(detections, min_sumg=200)

# 3. Stage 1 (Svoboda) + Stage 2 (MmLut refractive bundle adjustment)
# Optional: pass align_centers=np.array([...]) to align world frame to rough camera positions
svo_res, sc_res = calibrate_single_particle(obs_px, cpar, stage2=True)

cals = sc_res.cals if sc_res is not None else svo_res.cals
for c, cal in enumerate(cals, start=1):
    cal.write(f"cal/cam{c}.tif.ori", f"cal/cam{c}.tif.addpar")
```

---

### Tutorial B: Sparse Bright Particles + Scale-Locked Tracer VSC (`calibrate_sparse_particles`)

Use when `~10–30` **larger/brighter spheres** (e.g. `550 µm` silica spheres) move amidst smaller regular tracers (`50 µm`), starting from either a rough initial `.ori` or a physical rig sketch.

#### B.1 API Quick-Start

```python
from openptv2.nonintrusive import calibrate_sparse_particles

obs_fit, sc_res = calibrate_sparse_particles(
    detections,
    cpar,
    init_cals=rough_cals,   # or None for descriptor-based matching
    min_sumg=1200,          # keep only large/bright calibration particles
    min_n_px=34,
    max_step_px=20.0,
    max_epi_px=40.0,
)
for c, cal in enumerate(sc_res.cals, start=1):
    cal.write(f"cal/cam{c}.tif.ori", f"cal/cam{c}.tif.addpar")
```

#### B.2 Worked Real-Data Walkthrough (`nonintrusive_3dptv_calibration_demo`)

In the companion demo repository (`nonintrusive_3dptv_calibration_demo`, using 2 cameras from Traugott & Liberzon, *Int. J. Multiphase Flow* 88, 2017):

1. **Set physical metadata in `parameters_Run1.yaml`:** `1280 × 1024 px`, `pix_x = pix_y = 0.014 mm`, `mmp_n1 = 1.0`, `mmp_n2 = 1.49`, `mmp_n3 = 1.33`, `mmp_d = 8.0 mm`, glass wall at `z = +150 mm`, nominal lens `f = 60.0 mm`.
2. **Cold-start on large `550 µm` spheres:** Filter the top 10% brightest/largest blobs (excluding bottom-wall glare `y >= 840 px`), track in 2-D (`len >= 15`, displacement `>= 15 px`), match across cameras, orient to `+Z` toward the cameras, lock `f = 60.0 mm`, and run refractive `joint_self_calibrate`:
   - `Cam 1 = [-39.26, 0.00, 325.64] mm`, `Cam 2 = [+58.04, -0.96, 312.71] mm`, `cc = 60.00 mm`, `glass = [0, 0, 150]`.
   - Held-out `119` manual ground-truth pairs: **`0.615 px` median** (`p90 = 1.986 px`).
3. **Track tracers & run scale-locked VSC:**
   ```bash
   openptv2-batch parameters_Run1.yaml 10001 10079
   ```
   Then refine principal points and radial/decentering distortion on tracer correspondences from `res/run.zarr` while keeping scale locked (`hold_cam=0`, `free_cc=False`, `ext_sigma_scale=0.5`):
   - Baseline locked: `98.156 -> 98.153 mm` (`-0.003%`), held-out GT error improved to **`0.581 px` median** (`p90 = 1.821 px`).
   - Final `openptv2-batch` run yields **`471` trajectories** (`5,990` rows) with physical speeds at `160 fps` of **`median = 0.0468 m/s`, `p90 = 0.0934 m/s`**.
4. **Inspect in GUI or `marimo`:** Run `openptv2-gui -w .` or `marimo edit trajectories_3d_nb.py`.

---

### Tutorial C: Small Flowing Dumbbells / Short Wand (`calibrate_short_wand`)

Use when sweeping or flowing a **short rigid two-dot wand or dumbbell** of known length $L$ (e.g. $L = 12\text{ mm}$) through the volume ($\ge 3$ cameras, **zero initial `.ori` required**):

```python
from openptv2.nonintrusive import calibrate_short_wand

# detections: list[frame][cam] of (x, y, n_px, sumg) with 2 bright wand tips per frame
wand_res = calibrate_short_wand(
    detections,
    length_mm=12.0,
    cpar=cpar,
    min_sumg=80,
)
print(f"Scale factor={wand_res.scale:.2f}, RMS={wand_res.selfcal.rms_after_px:.3f} px")
for c, cal in enumerate(wand_res.cals, start=1):
    cal.write(f"cal/cam{c}.tif.ori", f"cal/cam{c}.tif.addpar")
```

> **Tip on wand orientation diversity:** To minimize depth-to-transverse scale anisotropy, sweep the wand across both horizontal ($u_z^2 \approx 0$) and depth-aligned ($u_z^2 \approx 1$) orientations over `N >= 150` frames.

---

## 6. Roadmap to Journal Publication (*Meas. Sci. Technol.* / *Exp. Fluids*)

The synthetic `TruthRig` pipeline already proves end-to-end feasibility from raw images to sub-0.1 mm RCM. To prepare a manuscript combining **Refractive Svoboda (Idea 1)**, **Kolotov Track-Based Sparse Calibration (Idea 2)**, and **Short-Wand Scale Locking (Idea 3)**:

1. **Ablation & Sensitivity Study (Synthetic)**:
   - Sweep refractive index ($n_3 \in [1.0, 1.33, 1.49]$), glass thickness ($d \in [0, 20]\text{ mm}$), and interface tilt to quantify how much Stage 2 `MmLut` improves over Stage 1 pinhole Svoboda as optical distortion increases.
   - Sweep wand length ($L \in [5, 10, 20, 40]\text{ mm}$) and frame count ($N \in [50, 100, 200, 400]$) to establish minimum-$L$ / minimum-$N$ guidelines for $< 0.5\%$ velocity-scale error.
2. **Real-Experiment Validation**:
   - **Single bright particle / LED** waved or advected in a water tank with known glass wall thickness, compared against a ground-truth multi-plane plate calibration (evaluating leave-one-camera-out residual, RCM, and held-out plate 3-D error).
   - **~10 large neutrally-buoyant particles** (or bubbles) recorded in a live flow alongside standard tracers, verifying that Idea 2 recovers tracking yield and velocity statistics matching plate calibration.
   - **Short rigid wand / mini-dumbbell** in water, verifying absolute 3-D metric scale against a caliper-measured reference length in the volume.
