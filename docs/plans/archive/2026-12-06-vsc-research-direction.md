# Volume self-calibration: where we stand and where the research goes next

Status: research note, 2026-12-06, branch `feat/volume-self-calibration` (local, not pushed). Return
here before continuing VSC work. Details and numbers: [../vsc-disparity-and-3d.md](../../vsc-disparity-and-3d.md);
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

## Ideas from Treibitz et al. 2012, "Flat Refractive Geometry" (IEEE TPAMI 34(1); read 2026-12-07)

A camera behind a flat window looking into a medium is not a single-viewpoint camera. The viewpoints form
a caustic of extent O(d), d being the distance of the lens centre from the window (closed form: R =
(1 - 1/n^2)(r_i/f)^3 d, Z = -n[1 + (1 - 1/n^2)(r_i/f)^2]^1.5 d). Their model has one physical parameter
beyond the pinhole, d; calibrated from objects of known length at known range (a single frame can do),
validated against a ruler: the physical model errs by 1-2 %, a perspective model with radial polynomial
by 10-15 %, biased. What matters for us:

1. **The refraction distortion is not transversal**: it depends on the object distance as well as the
   image radius. A radial lens polynomial (our `k1, k2, p1, p2`) is a function of image position only,
   so it can match a depth-dependent error at the depths of the data and be wrong at every other depth.
   This is the function-class reason why the lens terms win on matches and raise the strain error
   (velocity study): they bend the depth structure.
2. **Effective focal length is about n f**: a wrong fluid index is a magnification error that a polynomial
   cannot recognise; n, f and d are degenerate to first order and are separated only by objects at the
   edge of the field of view or at several ranges ("the calibration is the intersection of the solution
   sets"). Tracers fill a range of depths; a calibration block is a second, farther range.
3. **Errors in 3D from errors in pixels**: delta z = eps (eps + r_persp)(z - Z_eff)... (their eq. 37): 1 px
   of 400 gives 2.5 mm at 1 m. A refractive mismatch is small in pixels and large in depth.
4. **SVP is acceptable at constant range and small angles** (field of view under about 30 degrees), bad
   at unknown ranges and wide angles; a sensor tilted 2 degrees against the window gives large errors.
5. Their calibration is validated against known lengths. The same independent check as step 7.

openptv2's multimedia model already traces Snell's law through a flat window (so it is non-SVP and
depth-aware), which the polynomial packages (Soloff in proPTV/MyPTV) are not. The point of the paper for
VSC: **a correction should be made in the physical parameters (index, window distance and thickness,
tilt), not in image-plane polynomials**, and it needs two depth ranges to be identifiable.

### What we measured with it (2026-12-07; scratch scripts, wp2 geometry, benchmark with truth)

*Physical errors are invisible in the disparity.* Truth differs from the model in one physical
parameter; 3D error of the same blobs triangulated with the model:

| wrong parameter | disparity | 3D error | after shift+rotation | note |
|---|---|---|---|---|
| fluid index +0.4 % / +1.4 % / +2.1 % | 0.004 / 0.015 / 0.022 px | 192 / 758 / 1129 um | 43 / 169 / 252 um | non-linear part 40 / 158 / 235 um |
| glass thickness +0.5 / +1.0 mm | 0.009 / 0.017 px | 252 / 504 um | 2 / 5 um | a shift only: harmless for velocities |
| glass index +0.02 | 0.002 px | 98 um | 0 | |
| window tilt 2 / 5 mrad | 0.002 / 0.004 px | 7 / 17 um | | |

The fluid index is the dangerous one: a 2 % error is a 0.02 px disparity and a 235 um non-linear
deformation, as large as the 0.5 px smooth distortion that gave 2.7 % strain error.

*Tracers carry some information on the index, in simulation.* `selfcal.joint_self_calibrate(...,
free_multimedia=("n3",))` with a flat prior (sigma 0.2), 2500 tracers, 0.15 px noise: truth +2 % gives
+1.2 % fitted, +4 % gives +2.6 % (about 60 % recovered); the non-linear 3D error falls 221 -> 95 um and
434 -> 153 um, where with n fixed it does not move (221 -> 221), and the disparity is 0.009 px in
every case, so only the 3D check sees it.

*On the real recordings the unanchored estimate is reproducible and wrong.* The same fit on wp2, wp1 and
lv_multi moves the YAML's 1.41 to 1.326, 1.295 and 1.282 (-6 to -9 %), stable between independent halves
of the frames (wp2 1.320 / 1.309, wp1 1.287 / 1.285, lv_multi 1.284 / 1.289) and between held cameras.
Effect alone: velocities -1.8 to -2.5 % in scale and 5-7 % anisotropic (a stretch of the depth
direction), 2-5 mm of 3D movement. **The known calibration block contradicts it**: the starting
calibration puts the block's points 0.36 mm (wp2) and 0.23 mm (lv_multi) from their known positions,
every unanchored joint fit (index fixed or free) moves them 2-9 mm in depth. The joint fit with the
points free drifts along the weak depth mode and stability across halves does not protect against that.

*Anchored with the block, the physical parameters stay where they were.* The joint fit with 70 % of the
block's points as `KnownBody` anchors (30 % held out, three random splits; all four fits use the same
tracer points):

| | held-out block 3D error, rms / median um | tracer matches 0.5 / 1 px | fitted index |
|---|---|---|---|
| wp2, starting calibration | 386 / 330 | | 1.410 |
| wp2, anchored, index fixed | 280 / 192 | +59 % / +10 % | 1.410 |
| wp2, anchored, index free | 280 / 189 | +59 % / +10 % | **1.409** |
| wp2, anchored, index and glass thickness free | 282 / 193 | +60 % / +10 % | 1.410 |
| lv_multi, starting calibration | 234 / 162 | | 1.410 |
| lv_multi, anchored, index fixed | 182 / 148 | +43 % / -7 % | 1.410 |
| lv_multi, anchored, index free | 180 / 146 | +45 % / -5 % | **1.401** |

So (a) the anchored joint fit keeps the whole tracer gain and improves the independent target
(-28 % and -23 % rms); (b) with the block as a second range the index stays at its nominal value on both
recordings, i.e. the "index about 1.3" was the unanchored weak mode, not the fluid; (c) the 3D
accuracy is now limited at 0.2-0.3 mm in the block region, to be explained (detection noise of the
dots, the pairing made with the current calibration, the block itself).

**The fluid (the user, 2026-12-07):** water and glycerol in an unknown ratio, chosen so that a silicone pipe
inside the fluid is almost transparent (index matched; no large reflections are seen). So the YAMLs'
n3 = 1.41 is a physical choice (a mix of about 55-60 % glycerol by mass, roughly, between water 1.333 and
glycerol 1.474), not a copied default, and I withdraw the earlier suspicion that it was copied from the
test_splitter fixture. Consequences:

1. **The index is a real, uncertain parameter**: the ratio is unknown (so n3 is known to perhaps 0.01 =
   0.7 %), it changes with temperature (a few 1e-4 per kelvin) and with water taken up from the air or
   evaporated. The benchmark gives about 0.8 % of depth stretch per 1 % of index error (an upper bound: the
   plate calibration in the fluid absorbs part of it). A refractometer reading of the fluid at the working
   temperature (0.001 or better) would remove it as an uncertainty, at no computing cost.
2. **A physical bound rejects the tracer-only estimate by itself**: it returned 1.282 and 1.295 on lv_multi and
   wp1, below water (1.333); no water-glycerol mix has that index. The prior of a fit should be a bound
   (1.333 to 1.474) around the measured value, not sigma 0.2 around the YAML.
3. **A matched pipe is not a measurable source of error, but "no reflections" is a weak test**: reflection
   goes with the square of the index step (0.01 gives a reflectance of about 1e-5, invisible), bending with
   the step itself. By the slab formula the lateral displacement of a ray crossing a wall of thickness t at
   angle theta is about t theta (delta n / n): 3 mm, 0.3 rad and delta n = 0.01 give about 6 um (an estimate,
   not a measurement); only a step of a few hundredths would matter, which the ratio and temperature
   drift of a mix could reach over a long run. The cylindrical-window case measured above is the
   window (acrylic 1.49 against fluid 1.41), not the pipe.
4. The anchored fit returns 1.409 (wp2) and 1.401 (lv_multi): consistent with the intended index, but the
   simulation of the anchored fit detecting a *wrong* index has not been done.

### Do we need the index? Calibrating with a wrong n, and n as an optional fit (2026-12-07)

Simulation on the wp2 rig: the truth index is 2 % above the model's; a plate calibration in the fluid
(each camera fitted to the target points, exterior and focal length free, 0.1 px noise) is followed by
triangulating tracers in the measurement volume (z -20..20); the velocity is measured on particles moving
through the known flow, positions triangulated with the fitted cameras.

| calibration target | n used | tracer 3D error / after shift+rotation (um) | velocity gain iso / rest, strain |
|---|---|---|---|
| 3D target filling the volume (z -20..20) | model, 2 % wrong | 73 / 60 | -0.20 / 0.58 %, 0.6 % |
| | fitted from the target (found 1.4382, exactly the truth) | 4 / 2 | 0.00 / 0.01 %, 0.0 % |
| block away from the volume (z -60..-25, 35 mm deep) | model, 2 % wrong | 220 / 72 | -0.28 / 0.60 %, 0.6 % |
| | fitted from the block (exactly the truth) | 14 / 5 | -0.01 / 0.04 %, 0.0 % |
| one plane at z = 0 | model, 2 % wrong | 228 / 227 | -0.65 / 1.60 %, 1.9 % |
| | "fitted" from the plane (flat residual, an arbitrary +3 %) | 357 / 357 | +1.04 / 2.54 %, 2.9 % |
| | true n (oracle) | 8 / 6 | 0.01 / 0.05 %, 0.1 % |

1. A calibration made *in the fluid* absorbs most of a wrong n into the camera parameters (2 % error:
   0.07-0.22 mm, velocity gain 0.2-0.3 %), if the target has depth; with one plane it cannot (0.23 mm,
   gain 0.65 %, strain 1.9 %). Not recalibrating after the fluid changed (temperature, ratio) is the
   expensive case: 2 % gave 1.1 mm and a 5-7 % depth stretch (measured above for 6-9 %).
2. **n is identifiable from a depth-spanning target** (the residual has a parabola, 0.139 px at the truth, 0.184
   and 0.188 at -2 % and +2 %) and fitting it removes the error (73 -> 4 um, 220 -> 14 um); from **one plane it
   is degenerate** with focal length and distance (the residual is flat to the third digit) and a free n
   makes the result worse (357 against 228 um).
3. **On the real blocks the profile is almost flat**: with the exterior and the focal length free, wp2's
   residual is 0.553, 0.545, 0.547, 0.557, 0.564, 0.574, 0.598, 0.645 px at n = 1.333, 1.36, 1.38, 1.40,
   1.41 (YAML), 1.42, 1.44, 1.47; lv_multi's 0.646, 0.624, 0.623, 0.636, 0.648, 0.663, 0.701, 0.777; with
   the lens terms free as well, 0.419-0.438 and 0.497-0.515 (no minimum). A 0.5 px floor of other errors
   (dot detection, lens, the pairing) hides a 0.02-0.03 px signal: the real block does not determine n to
   better than about +-0.04.
4. **The glass vector is a different case**: its distance and thickness errors are almost pure shifts (1 mm
   of thickness: 504 um, 5 um non-linear, harmless for velocity) and its tilt is small; n is the one that
   scales depth (effective focal length n f) and bends velocities. They are alike in being weak from one
   plane and degenerate with each other and with the focal length to first order (Treibitz 2012).

**Decision (the user, 2026-12-07): n3 remains a measured input and is never fitted; calibration is always
made with a target that spans depth.** No optional n3 fit is added to the calibration or to VSC. The
index comes from a refractometer reading at the working temperature (a recalibration, or a new reading,
when the fluid or its temperature changes). The simulations above stay as the reason: a free n is
degenerate with focal length and distance from one plane and not determined by the real blocks.

## Three more papers on refractive calibration (read 2026-12-08): no breakthrough for PTV

Seegraeber et al. 2024 (arXiv 2405.18018, an open-source underwater calibration tool, flat and dome ports);
Zhang et al. 2026 (Meas. Sci. Technol. 37 486001, refraction-aware calibration and rectification for
underwater stereo); Xu et al. (OCEANS 2026, dome port with decentering, backward ray tracing). All three are
underwater vision with one or two cameras at 0.4-1 m; none addresses volumetric PTV. What they say and what
it means for us:

1. **Do not fit what is known.** Seegraeber: "commonly known parts of the housing parameters (thickness, radius,
   the three indices) are not optimized but considered constants; experiments show this improves stability".
   Zhang: intrinsics and stereo extrinsics are calibrated *in air*, the indices measured, and only the window
   (air-layer thickness, normal) is estimated underwater, because "the sensitivities of the image radius to f
   and to the air-layer thickness d0 become approximately linearly dependent under small angles", which makes
   the Hessian nearly singular (the f / d / n degeneracy of Treibitz et al. again). This is the user's n3
   decision, from three independent groups.
2. **Object-space objectives and physical constraints next to reprojection** (Zhang: ray-to-ray distance in mm,
   known checkerboard lengths, planarity, Huber kernel, a Pareto front and a weighted Chebyshev pick; Xu: the 3D
   error against known points through backward ray tracing; Seegraeber: a "virtual camera" error that avoids
   the iterative forward projection). We already have all of it in other forms: the block as known points
   (`vsc.anchors`), the ray-convergence miss distance (`cross_camera_rcm`), the dumbbell length
   (`vsc.dumbbell`, `selfcal.Dumbbell`); the virtual-camera error would only make the fits faster.
3. **Validation with a ball bar**: Zhang report 0.96 mm average absolute length error on a 100.24 mm bar
   (about 1 %) at 400-600 mm with a 120 mm baseline. The synthetic dumbbell of `vsc.dumbbell` resolves 0.1 %
   along the viewing axis with 100 poses of 20 mm in a PTV volume, ten times finer.
4. **Depth-range-constrained epipolar geometry** (Zhang): in a refractive system the epipolar line is a curve
   that depends on depth, so they remap the images to minimise the worst vertical error over the working depth
   range. The matcher of openptv2 uses the chord between the projections of the ray at Zmin and Zmax
   (`epi_mm`). **Measured here** (3000 random pixels, every camera pair, the library's own ray tracing and flat
   projection, 21 depths between the volume's Zmin and Zmax): the true curve is at most **0.093 px (wp2) and
   0.079 px (lv_multi)** from the chord, median 0.02 / 0.015 px, against a matching noise of 0.35 px and a band
   of 1 px. A curved epipolar search would gain nothing; not built.
5. Their real calibrations report 0.21-0.25 px RMSE for checkerboard corners in air under good lighting, the same
   level as the independent part of our dot scatter (about 0.25 px): the detection noise of our dots and
   tracers (0.35 px) is not far from the best these groups obtain.
6. Window tilt: Zhang's real housings show glass normals 9-32 mrad off the optical axis and an air-layer
   thickness 20 % off its design value. In our geometry (thin window, small angles) a window tilt of 5 mrad
   is 0.004 px and 17 um, a thickness error of 1 mm a pure 0.5 mm shift (harmless for velocities): the
   physical window parameters are not where our errors are.

Verdict: these papers confirm the choices already made (n3 measured and fixed, known parameters not fitted,
object-space and length checks, physical models) and the one new geometric idea for matching is below
the noise. No new branch was opened. What could still change the numbers lies on the experiment side
(the lighting of the block, a camera angle that is larger, a refractometer reading, a dumbbell in the
volume) and in detection noise, not in the calibration model.

## calibmar (MDSKiel/calibmar, read 2026-12-08): nothing for ghosts, trajectories or velocities; one design idea

BSD-licensed C++/Qt tool (Seegraeber et al.) on COLMAP's refractive camera models: camera, stereo and
housing (flat and dome port) calibration from checkerboard or ArUco targets, SIFT auto-calibration with a
masking target, a live "Calibration Wizard" (Richardson et al. 2013). It has nothing on tracer matching,
ghost detection, tracking or velocities. The refractive projection is explicit backward ray tracing; forward
projection (a 12th-degree polynomial for a thick flat port) is avoided by a "virtual camera" error (speed only);
the known housing parameters (indices, thickness, radius) are constants and only the interface normal and distance
(flat port) or the decentering (dome) are fitted, with the camera intrinsics given from an air calibration;
the parameter standard deviations come from the Ceres covariance of the fit. Of this we already have the
index decision, the parameter uncertainties (the bootstrap of `vsc.trust`) and the explicit ray tracing.

The one idea worth taking is the **Calibration Wizard**: choose the next target pose that minimises the
expected uncertainty of the camera parameters, from the Jacobian. Applied to a whole layout and asked where
it matters, in the measured volume (`vsc.design`: covariance of each camera's parameters from the target's
Jacobian with a weak prior, propagated through the triangulation to the volume; the velocity change is the spread
over draws of the gradient of the induced displacement). wp2 rig, 120 dots, 0.35 px noise, 12 parameters per camera,
the target alone:

| target layout | 3D error from the calibration, rms (x / y / z) | velocity change 1 sigma: scale / rest / varying |
|---|---|---|
| the real block: four planes z -70 .. -25 | 67 um (12 / 11 / 65) | 0.03 / 0.15 / 0.31 % |
| four planes across the volume z -20 .. 20 | 40 um (7 / 6 / 39) | 0.04 / 0.14 / 0.24 % |
| the block and the volume z -70 .. 20 | 41 um | 0.02 / 0.12 / 0.24 % |
| two planes at the volume's edges z = -20, 20 | 39 um | 0.03 / 0.13 / 0.23 % |
| two planes far away z = -70, -25 | 58 um | 0.02 / 0.14 / 0.30 % |
| one plane in the middle z = 0 | 53 um | 0.10 / 0.28 / 0.26 % |
| one plane far away z = -47 | 154 um (31 / 26 / 148) | 0.08 / 0.30 / 0.32 % |

With the focal length of each camera unknown too, the numbers move by under 10 % (72 / 41 / 42 / 39 / 62 / 54 / 161 um).

1. **The statistical calibration uncertainty is small**: 40-70 um in the volume, 0.2-0.3 % in the velocity, and
   almost all of it in depth (5-6 times the lateral error): averaging 120 dots over 12 parameters per camera
   beats the 150-230 um of a single dot. Consistent with the correction being determined to 9-12 um.
2. **A target in the volume helps by 40 %** (67 -> 40 um), and **two planes at the volume's edges are as good
   as four** or a block that reaches across it; a single plane far from the volume is the worst (154 um, 2.3 times
   the block), a single plane in the middle is fine in position but has the largest scale and stretch
   uncertainty of the velocity (0.10 / 0.28 %).
3. This is a floor from noise only. The systematic errors found before (lighting-biased dots, planes whose depth
   is wrong by about 0.1 mm, the index, a bowed window) are larger than 40-70 um and are not reduced by where
   the target stands; what the layout can do is to make the block independent of the volume's extrapolation.

## Sources read

Wieneke 2018 (FT), Wieneke patent US8120755 (FT), Michaelis et al. ISPIV 2021 (FT), Novara et al.
ISPIV 2019 (FT), Schanz et al. ISPIV 2019 (FT), Barta, Liberzon & Shnapp 2025 (FT), Zhang et al. 2026
(FT), Ling et al. 2026 (FT), Treibitz et al. 2012 (FT), Seegraeber et al. 2024 (FT), Zhang et al. 2026 MST 486001 (FT), Xu et al. 2026 (FT), the calibmar source (read); Wieneke 2008, Cornic et al. 2016, Discetti & Astarita 2014 (abstracts only). Code: proPTV,
MyPTV, OpenLPT (read, not run). Links in [../vsc-disparity-and-3d.md](../../vsc-disparity-and-3d.md).
