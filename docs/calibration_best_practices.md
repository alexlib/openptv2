# Calibration Best Practices & Troubleshooting Guide

This guide compiles practical lessons, best practices, and troubleshooting workflows derived from real-world multi-camera and 4-view optical splitter datasets.

---

## 🚀 The Core Playbook: 6-Step Calibration Workflow

When calibrating a complex multi-camera or splitter rig in OpenPTV, follow this systematic workflow:

```mermaid
graph TD
    A["1. Raw Image Detection<br>(hp_flag off)"] --> B["2. Seed Verification<br>(4 manual points)"]
    B --> C["3. Coarse Sortgrid Pass<br>(radius = 15 px)"]
    C --> D["4. Coarse Exterior Resection<br>(cc, xh, yh)"]
    D --> E["5. Fine Sortgrid Pass<br>(radius = 8-10 px)"]
    E --> F["6. Flag Search & Joint Bundle Adjust<br>(RMS < 1.0 px, RCM < 0.1 mm)"]
```

### Step 1: Detect Targets on Raw Images
- **Do NOT apply high-pass filtering (`hp_flag`) to calibration plate images.**
- High-pass filtering creates ringing artifacts around bright calibration target dots, shifting the grey-weighted centroid and corrupting subpixel precision.
- High-pass filtering is for dim particle tracking images, not bright calibration plates.

### Step 2: Seed Verification
- Select 4 well-spread, unambiguous seed points per camera (`man_ori`).
- Ensure the initial reprojection overlay lands reasonably near the target dots before proceeding to full bundle adjustment.

### Step 3: Coarse-to-Fine Search Radius (`sortgrid`)
- **The Problem**: Starting directly at a tight search radius ($\text{radius} = 3\text{--}5\text{ px}$) on an unrefined orientation guess drops outer target points and gets trapped in a sparse local minimum ($17\text{--}35$ points matched, $\text{RMS} > 2.0\text{ px}$).
- **The Solution**: 
  - First, execute a **coarse pass** at $\text{radius} = 15\text{ px}$. This captures $70\text{--}80$ target points across the entire plate.
  - Fit coarse exterior parameters (`cc`, `xh`, `yh`) to pull the camera pose into global alignment.
  - Second, execute the **fine pass** at the target radius ($\text{radius} = 8\text{--}10\text{ px}$, below half the dot spacing) to select the clean inlier set at subpixel precision. 5 px drops correct points: on `test_cavity` (dots 24-32 px apart) it kept 31 of the 43 points of camera 1.

### Step 4: Existing Orientation (`.ori`) Reuse
- When re-calibrating or refining an existing dataset, **reuse the existing `.ori` files** as the initial guess.
- Resection from 4 manual clicks (`external_calibration`) is an analytic fallback for bootstrapping from scratch; reusing a previously converged `.ori` avoids 4-point pose perturbation on complex refractive paths.

### Step 5: Candidate Distortion Model Selection
- Evaluate candidate distortion flag sets greedily by reprojection RMS:
  1. Base: `["cc", "xh", "yh"]`
  2. Radial: `+ ["k1", "k2"]`
  3. Decentering & Higher-order: `+ ["k3", "p1", "p2"]`
  4. Glass Interface / Splitter Tilt: `+ ["interf"]`
- *Note*: Distortion terms must be initialized from the refined camera pose (`copy.deepcopy(cal)`), not reset back to the 4-point seed.

### Step 6: Joint Plate Bundle Adjustment & RCM Check
- After per-camera resection achieves subpixel RMS ($< 1.0\text{ px}$), run `joint_plate_bundle_adjust` (`openptv2.autocalibration`).
- Evaluate **Cross-Camera Ray-Convergence Miss (RCM)** distance:
  - **Reprojection RMS** measures how well each camera reprojects onto its own image plane.
  - **RCM** measures whether rays from multiple cameras actually intersect in 3D object space.
  - Target: **RCM median $< 0.10\text{ mm}$** ($100\ \mu\text{m}$).

---

## ⚡ 4-View Splitter Rig Considerations

On 4-view optical splitter rigs (`cal_splitter: true`):
1. **Shared Frame Multiplexing**:
   - All 4 camera channels share a single physical raw image (e.g. $1024 \times 1024$).
   - Target recognition splits the frame into four sub-quadrants (e.g. $512 \times 512$).
2. **Target File Isolation**:
   - Derived per-camera target filenames (e.g., `cam_1.tif_targets`, `cam_2.tif_targets`) are derived from each camera's `.ori` path rather than the shared image path to prevent target file collisions.
3. **Refractive Wall / Glass Vector**:
   - Splitter optical paths often introduce slight keystone distortion due to mirror tilts and glass interfaces.
   - Enabling the `interf` flag (glass interface vector tilt) allows the solver to absorb refractive wall tilt that Brown's radial/decentering model cannot represent.

---

## 🎯 Volume Self-Calibration: What to Update to Get the Best Results

Volume self-calibration (VSC) uses the particles of a recording to repair the cameras, set the matching band and give
positions, velocities and accelerations with error bars. Does it help my recording, and how to apply it, step by step:
[vsc-how-to.md](vsc-how-to.md). How to run it: [vsc-user-guide.md](vsc-user-guide.md); where it
applies: [vsc-applicability.md](vsc-applicability.md). What follows is what to change, in the lab and at the computer,
to get the most out of it. The numbers come from the wp1/wp2 recordings and from simulations with known truth
(2026-12-08).

### What limits the accuracy after VSC

| Source | Size on wp2 | What can be done |
|---|---|---|
| the calibration block's own errors (plane depths, dot centres) | about 230 um for a realistic block outside the volume | a better block, placed inside the volume (below) |
| centroid error that comes with the blob's shape, fading over 4-16 frames | about 2/3 of the 0.21 px left after VSC | nothing in calibration; it is in the error bars of `trajectory_fit` |
| error tied to the place in the image or in the volume (optics, pipe, far wall) | about 1/3 of it | larger near the pipe and the far wall; a cleaner light path |
| merged or very small blobs | 6 % of blobs, 1.7-2.2 times the typical error | weighted down automatically; fewer merged blobs with lower seeding |
| particles stuck on walls and the pipe | 14.5 % of the points | flagged `STILL` after tracking; clean surfaces |

### In the lab

| Do | Why |
|---|---|
| **Know the block's depth coordinates well** (the CNC drawing, the plane positions) | VSC cannot correct the block: after VSC the volume is as accurate as the block, no better. A plane 0.1 mm off plus dots biased by uneven light leave about 230 um; an ideal block about 30 um. |
| **Put calibration points inside the measured volume**, or spread over its whole depth | In simulation this halves the systematic error (227 to 99 um). A block in front of the volume has to extrapolate. |
| **Use a deep block**: depth at least a tenth of its width, 40 points or more | A flat or thin block cannot say where the volume is in depth; VSC then does not use it. Under 40 points the report warns. |
| **Light the block's dots evenly** | Dots centred wrongly by uneven light are the block's second largest error. |
| **Take the block images just before or after the recording**, with nothing moved in between | If the cameras move after the block images, VSC still makes them agree again (the matching recovers), but the position of the volume stays as wrong as the movement made it. |
| **Fix the cameras rigidly** | VSC fits one set of cameras for the whole recording; cameras that vibrate during it are not corrected. |
| **Measure the fluid's refractive index** (refractometer) and enter it as `mmp_n3` | VSC does not fit it: it cannot be told apart from a camera change. With water and glycerol, measure the mixture you use. |
| **Record a dumbbell or any rigid object of known length** in the volume | The only check of the velocity scale that does not rely on the block. On wp1/wp2 VSC changes velocities by about 1.5 % from place to place, and nothing in those recordings can confirm or reject it: the incompressibility of the flow was tried and is not sensitive enough (a made-up 1.5 % error changes the measured divergence by 0.03 % of the velocity gradient, below its scatter). Checked with `python -m openptv2.vsc.dumbbell --recording <dumbbell parameters.yaml> --length <mm> --cameras <vsc.run output>`. |
| **Keep particle images at about 5-12 pixels in area** (2.5-4 px across) | On wp2 blobs of 5-12 pixels have the smallest centroid error; under 5 pixels it is 1.1-1.4 times larger, merged blobs of 12 pixels or more 1.7-2.2 times. wp2's typical blob (7 pixels) is already right. |
| **Seed so that blobs rarely merge** | Merged blobs are 6 % on wp2. Fewer particles per image means fewer merged blobs but fewer tracks; the trajectory fit already weights merged blobs down. |
| **Clean the walls and the pipe; avoid particles settling on them** | 14.5 % of wp2's points do not move: particles on the pipe and on the front and back walls. They are flagged afterwards, but they also take part in matching and tracking. |
| **Keep the light path clean and the fluid mixed** (no index layers, no curved or scratched surfaces in view) | Part of the error left after VSC is tied to the place in the volume and is largest near the pipe and the far wall. It stays the same over the recording, as a fixed optical cause would. |

### Check that every calibration dot has the right number

```bash
uv run --extra viz marimo run src/openptv2/gui/disparity_nb.py -- --yaml <experiment>/parameters_Run1.yaml --source calibration
```

How to use the viewer, with screenshots: [disparity-viewer.md](disparity-viewer.md). It numbers the dots as the calibration does (`detect_plate` settings, `sortgrid.radius`) and checks
each against the other cameras and the target's known coordinates; a dot with the wrong number is shown and listed. On
test_cavity it found one: dot 23 of camera 1 had been given a faint speck next to the dot (35 pixels, brightness sum 834
against 10 326 for the dot), which passed `detect_plate.sum_grey: 100`. A higher `sum_grey` would drop such specks.

### In the parameter file

| Setting | What to set |
|---|---|
| `criteria: eps0` | about 1 px before VSC (`eps0` = pixel size in mm); after VSC the reported value, with the new cameras only |
| `cal_ori: fixp_name` and the calibration images | the block and the images of this setup: VSC reads them to find the block |
| `mmp_n3` | the measured refractive index of the fluid |

### At the computer

1. Detection, matching and tracking as usual, with `criteria: eps0` about 1 px before VSC.
2. `uv run python -m openptv2.vsc.run <parameters.yaml> --out <folder>`; read the report (table below).
3. In a **copy** of the experiment: copy the new `.ori`/`.addpar` files into `cal/`, set `criteria: eps0` to the reported
   value, run correspondences and tracking again.
4. `uv run python -m openptv2.trajectory_fit <parameters.yaml> --out <folder> --window-sweep` (then `--length` as
   recommended); keep points whose flag has none of
   `SHORT` (2), `POOR` (4) and, for flow statistics, `STILL` (8).
5. Run VSC again after anything touched the cameras, the window or the tank, or when the matched particles per frame
   drop.

### In the reports

| Report line | Act when |
|---|---|
| block "too flat" or "only N points" | the block cannot hold the volume: improve it next time |
| consistent matches, corrected cameras | fewer than as calibrated: nothing is written; the starting cameras stay |
| held-out block 3D error | much worse than as calibrated: the cameras moved after the block images, or something is wrong |
| residual shared by neighbouring particles | above 0.07 px: the camera model leaves a patterned error (optics, pipe, lighting) |
| velocity change | above 1 %: check with a dumbbell before relying on velocity magnitudes |
| standard error of the correction | under 2: the shift of the volume is not determined by this recording |
| matching band "Do not set" | the cameras disagree by more than 2 px: recalibrate |
| trajectory fit: window warning | use a shorter `--length` |
| trajectory fit: share flagged `STILL` | large: clean the surfaces next time |

---

## 📊 Summary Checklist

| Objective | Recommended Setting / Action |
| :--- | :--- |
| **Image Preprocessing** | Raw image detection (`hp_flag = 0`) |
| **Sortgrid Radius** | Coarse ($15\text{ px}$) $\rightarrow$ Fine ($8\text{--}10\text{ px}$) |
| **Outlier Rejection** | Drop worst reprojecting points until inlier $\text{RMS} \le 1.0\text{ px}$ |
| **Quality Criteria** | Reprojection $\text{RMS} < 1.0\text{ px}$ AND $\text{RCM} < 0.10\text{ mm}$ |
| **Calibration block for VSC** | Deep (depth $\ge$ width/10), 40+ points, evenly lit, depths known, inside or across the volume |
| **Independent scale check** | A dumbbell or rigid object of known length recorded in the volume |
| **After VSC** | New `.ori`/`.addpar` and the reported `eps0`, in a copy of the experiment |
| **Post-processing** | `trajectory_fit`; drop `SHORT`, `POOR` and (for flow statistics) `STILL` points |
