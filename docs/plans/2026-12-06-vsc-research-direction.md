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

## Sources read

Wieneke 2018 (FT), Wieneke patent US8120755 (FT), Michaelis et al. ISPIV 2021 (FT), Novara et al.
ISPIV 2019 (FT), Schanz et al. ISPIV 2019 (FT), Barta, Liberzon & Shnapp 2025 (FT), Zhang et al. 2026
(FT); Wieneke 2008, Cornic et al. 2016, Discetti & Astarita 2014 (abstracts only). Code: proPTV,
MyPTV, OpenLPT (read, not run). Links in [../vsc-disparity-and-3d.md](../vsc-disparity-and-3d.md).
