# Volume self-calibration: where we stand and where the research goes next

Status: research note, 2026-12-06, branch `feat/volume-self-calibration` (local, not pushed). Return
here before continuing VSC work. Details and numbers: [../vsc-disparity-and-3d.md](../vsc-disparity-and-3d.md);
first plan and benchmark baseline: [2026-12-05-volume-self-calibration.md](2026-12-05-volume-self-calibration.md).

## The goal (the user, 2026-12-06)

Not a smaller disparity number for its own sake: **better tracking, fewer ghosts, higher-fidelity fluid
mechanics** (positions, velocities, accelerations, gradients).

## The situation we assume

- A careful **manual 3D calibration with known points** exists and sets the frame and scale.
- That set of points is **finite** and **does not always cover the whole field of view**; outside it
  the calibration extrapolates.
- After it, the **tracers show** that some cameras may **jitter or vibrate**, adding to the position
  noise; the **air/glass/water** path (window, tank) may move too.
- The changes are **small**, but they may change **in time**.

## What we have learned (2026-12-05/06)

1. **Disparity cannot see a common change of all cameras.** Shift, rotation and scale of the whole
   volume are invisible; with free interior and lens terms, affine stretches and shears nearly so
   (wp2 geometry: about 40 mm of deformation per px of disparity; cameras on both sides of the volume
   constrain it about 7 times better). `vsc.frame.weak_modes` measures this for any rig.
2. **A free joint fit of cameras and points drifts along those directions** when the data hold an error
   the model cannot represent: on the truth benchmark it reached 0.026 px while moving the volume by
   1.9 mm (wedged window) and 0.14 px while moving it by 11 mm and scaling it by 1.6 % (smooth
   distortion).
3. **Correcting with the points held fixed** (each camera refitted to fixed triangulated points,
   repeated: Wieneke's grid method, MyPTV, OpenLPT) reached the same or smaller disparity and left the
   volume where the calibration put it. `vsc.correct.correct_with_fixed_points`.
4. **VSC fixes consistency between cameras, never the frame.** The literature agrees in practice:
   the plate is the reference; Wieneke (2018) and Novara et al. (2019) admit an origin shift and
   re-anchor with marks or features in the images; nobody discusses scale or deformation; **no VSC
   paper found checks 3D against an independent reference**. The 0.02 px results are disparity
   statistics.
5. **Ghosts.** Up to about half the matching band, ordinary matching gives mostly real particles and
   corrections work. Beyond that, candidate-based disparity maps are dominated by ghosts (wp2 density:
   2 % real at 2 px error). DLR builds its maps from Shake-The-Box tracks, i.e. from particles. Our
   first time filter (same 2D tracks meeting repeatedly) does not separate them yet.
6. Today's tracer self-calibration starts only while matching works (about half the band); where it
   starts it reaches 0.007-0.03 px on camera errors; it cannot represent a smooth distortion (0.14 px).

## What the new framing changes

The assumed errors are **small and partly time-dependent**, on top of a good static calibration. That
favours, in this order:

1. **Measure before correcting.** From the tracers of a run, per camera and per frame (or block of
   frames): the mean image shift and rotation of its residuals against the 4-camera positions. A
   vibrating camera shows a time series; a static error shows a constant; noise shows neither. Same for
   the spatial residual map (where the target did not reach, the map shows the extrapolation error).
2. **Correct only what moves, with the fewest parameters.** A vibrating camera needs a per-frame image
   shift (2 parameters) or a small rotation, not a new calibration (Michaelis & Wolf 2011; Novara 2019;
   Wieneke 2018 for leaving stable cameras out). A moving window is, to first order, the same image
   shift for the cameras behind it.
3. **Keep the target as the anchor.** Static corrections refit with fixed points and, where possible,
   with the target points in the same fit (`selfcal.KnownBody`), so that regions the target covered
   stay tied to it and regions it did not cover are corrected for consistency only.
4. **Judge by what we want.** For every correction, before and after, on held-out frames: ghost share,
   matched yield, track length, acceleration noise (jitter), position consistency between camera
   subsets, and the 3D change (shift, scale, deformation). A smaller disparity that does not improve
   these is not accepted.
5. **Independent 3D check when available**: target points not used, a dumbbell or scale bar moved
   through the volume, a traverse, a wall or reflection visible in the images.

## Research questions

1. How large and how fast is the camera and window motion in our real recordings (wp1, wp2,
   lv_multi)? A per-frame per-camera residual time series answers it; its spectrum separates vibration
   from drift and noise.
2. How much of the position noise and of the 3/4-camera jump does that motion explain?
3. What does a per-frame image-shift correction do to tracking (ghost share, track length,
   acceleration noise) on those recordings?
4. Where does the target coverage end in each recording, and how large is the residual field outside it?
5. Does a better consistency let us shrink the epipolar band, and how many ghosts does that remove
   (ghost share against `eps0`)? This is the direct link to fewer ghosts.
6. Disparity maps from particles only: 2D tracks that survive missed detections, and the requirement
   that a candidate's disparity stays constant along its track; or 3D tracks of the tracker once the
   calibration is within the matching band (as DLR does).
7. A cheap independent length for the real recordings (dumbbell, scale bar, held-out target points).

## What exists on the branch

- `openptv2.vsc.benchmark`: truth rig from any experiment, error kinds (camera drift, wedged window,
  smooth distortion), moving or random particles, scores incl. the 3D error split.
- `openptv2.vsc.frame`: `frame_error`, `weak_modes`.
- `openptv2.vsc.correct`: `correct_with_fixed_points`.
- `openptv2.vsc.disparity`: candidates within a wide band, disparity peaks per camera and sub-volume,
  `unambiguous` and `persistent` filters. `openptv2.vsc.tracks2d`: calibration-free blob tracks.
- Not yet in the benchmark: time-dependent camera or window motion, partial target coverage. Both are
  needed for the questions above.

## Ideas from Ling et al. 2026 (Phys. Fluids 38, 095150; read 2026-12-06)

"A three-dimensional tomographic PIV approach for cross-interface imaging in confined space based on
reverse ray-tracing": Tomo-PIV through a quartz cylinder (optical engine, 46/66 mm, n = 1.46). Their
contribution is a reconstruction kernel (spherical voxels, Snell's law inside the projection, sparse
storage, GPU), which does not transfer to PTV. What does:

1. **A curved window is a gap we already name** (docs/synthetic-rig.md: "Not modelled: curved or
   non-planar windows"). Their numbers show what ignoring it costs, and that it is anisotropic: through
   the cylinder the velocity error of the uncorrected model is a bias of 15 % and 24 % in the two
   components across the curvature, and 2 % along the axis (random error 15-24 % against 19 % along the
   axis, which is ghosts). A smooth per-camera lens polynomial (our `k1, k2, p1, p2`) is radial, a
   cylinder is a 1D lens, so it will not absorb it. Not worth building a model first: add a
   **cylindrical-window error kind to the truth benchmark** and see what the three camera models of
   `vsc.select` can and cannot absorb; only then decide on a physical model.
2. **Pixel to ray is explicit, 3D to pixel is not.** Tracing back from the pixel through the surfaces
   (Snell at each normal) needs no iteration; the forward projection through a curved surface does
   (a root-finding, or a lookup table as our planar `mmlut`). Triangulation and the epipolar band only
   need the explicit direction, tracking and reprojection need the forward one. Relevant if 1 is built.
3. **Physical model plus few parameters, again** (as Zhang 2026): their physical model costs 1-5 % of
   reconstruction correlation against a free polynomial and 70 % less time, and is recalibrated for a
   changed window or index by changing its inputs. In `vsc.select` this suggests a candidate whose
   parameters are physical (window tilt, thickness, index) instead of lens terms; `frame._PARAMS` has
   none of them yet. The benchmark's "wedged window" error is exactly that case.
4. **Velocity error split into bias and random part**, normalised by the largest velocity
   (RMS^2 = bias^2 + sigma^2, per component). We judge corrections by yield and tracks; for the
   fluid-mechanics goal the useful number is what each part of the 3D error does to the velocity. A
   shift of the volume should leave velocities alone, a scale error scales them by the same fraction,
   a smooth deformation biases them by its gradient. The truth benchmark already has moving particles
   with a known flow (`step_mm`, `flow`), so this can be measured: **velocity bias and random error
   against the shift / rotation / scale / linear / non-linear parts of `frame_error`**.
5. **Their calibration test is ours**: attitude angles perturbed by up to 0.05 degrees (0.8 px on the
   image) leave the bias within 2.5 % with the physical model (random error 17 % and 13 %, with 10 %
   image noise). Their acceptance for the calibration was a mean reprojection error below 0.4 px,
   which is what our real recordings show (0.34 to 0.43 px leave-one-out).
6. **Their own experiment has no reference either**: "self-consistency reflects physical plausibility
   rather than accuracy against an external reference". Their checks are reprojection of the
   reconstruction onto the raw images (the uncorrected model shows a compressed, narrower measurement
   volume) and the same speed found in two zones. For step 7 this adds a cheap check: **the known
   container as a ruler** (a wall must come out where the vessel is; the extent of the point cloud
   against the known cell size and against the region seen by all cameras).

Not useful for us: spherical voxels, MART, sparse voxel storage, GPU, and their seeding-density result
(0.075-0.1 particles per pixel is tomography; PTV works at 0.006 here).

## Sources read

Wieneke 2018 (FT), Wieneke patent US8120755 (FT), Michaelis et al. ISPIV 2021 (FT), Novara et al.
ISPIV 2019 (FT), Schanz et al. ISPIV 2019 (FT), Barta, Liberzon & Shnapp 2025 (FT), Zhang et al. 2026
(FT), Ling et al. 2026 (FT); Wieneke 2008, Cornic et al. 2016, Discetti & Astarita 2014 (abstracts only). Code: proPTV,
MyPTV, OpenLPT (read, not run). Links in [../vsc-disparity-and-3d.md](../vsc-disparity-and-3d.md).
