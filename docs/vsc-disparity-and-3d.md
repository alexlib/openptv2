# Why a small disparity can hide a large 3D error, and how to keep the volume right

Study for volume self-calibration (VSC), 2026-12-06. Code: `openptv2.vsc.frame` (what the disparity
cannot see), `openptv2.vsc.correct` (correction with fixed points), `openptv2.vsc.benchmark` (truth
benchmark). Plan: [plans/archive/2026-12-05-volume-self-calibration.md](plans/archive/2026-12-05-volume-self-calibration.md).

## 1. The reason, in one line

The disparity of a particle compares its image with the projection of *its triangulated position*.
If every camera is changed by the same transformation `T` of space, every triangulated point moves to
`T(X)` and every projection lands exactly where it did before: **all disparities stay the same**.

```
f_c  ->  f_c o T^-1   (every camera)      X  ->  T(X)   (every point)      disparity unchanged
```

So self-calibration can only determine the cameras *up to* such a `T`. Which `T` are possible depends
on how flexible the camera model is:

| camera model | transformations the disparity cannot see |
|---|---|
| pinhole, interior fixed | shift (3), rotation (3), uniform scale (1): 7 |
| pinhole + free focal length, principal point, lens terms | the same 7, plus deformations that are *nearly* invisible |
| a free polynomial per camera (Soloff, as in proPTV and MyPTV's extended model) | most smooth deformations of the volume |

Flat windows and the glass thickness give the cameras a length scale, so in a refractive rig the scale
is in principle visible, but only extremely weakly (see the numbers below).

## 2. How weak, on our rigs

`vsc.frame.weak_modes` computes, for a rig and a set of free camera parameters, the changes of the
cameras that move the triangulated volume most per pixel of disparity they cost. Measured on the wp2
geometry (four cameras on one side, about 12-15 degrees apart, volume 72 × 76 × 40 mm) and on the
in-repo cavity rig (cameras on both sides of the cell). The figure is mm of RMS motion of the volume
per px of RMS disparity:

| rig, free parameters | modes 1-7 (shift, rotation, scale) | mode 8 | mode 9 | mode 10 |
|---|---|---|---|---|
| wp2, exterior only | over 500 mm/px | 3.5 | 1.5 | 0.4 |
| wp2, exterior + interior + lens (openptv2 selfcal) | over 870 mm/px | **43** | **38** | **24** |
| cavity, exterior only | over 30 mm/px | 2.7 | 0.5 | 0.4 |
| cavity, exterior + interior + lens | over 42 mm/px | 6.1 | 3.0 | 2.3 |

How to read it:

- The first seven are truly invisible (hundreds of metres per pixel, limited only by numerical
  precision). They are a shift, a rotation and a uniform scale of the whole volume.
- With interior and lens terms free, the next modes on wp2 become **ten times weaker**: affine
  stretches and shears of the volume (about 90 % of their motion is linear). Deforming the wp2 volume by
  1 mm RMS this way costs only 0.02-0.04 px RMS disparity, which is less than the centre-finding noise.
- Cameras on both sides of the volume (cavity) constrain these deformations about 7 times better than
  cameras on one side with small angles (wp2).

So "disparity 0.01 px" says nothing about these deformations. They must be fixed by something else.

## 3. What happens when they are not fixed

When the data contain an error the camera model can represent (a camera moved), a fit lands near the
right answer and the weak modes do not matter much. When the data contain an error the model *cannot*
represent (a wedged window, a bent window), the fit spends the weak modes to buy a little disparity.
The truth benchmark shows this, comparing the current joint fit (cameras and points free together,
held by priors) with a correction that keeps the triangulated points fixed (section 4). wp2 geometry,
1500 particles, 8 frames:

| error | method | disparity px | 3D error um | scale - 1 |
|---|---|---|---|---|
| wedged window, 0.5 px | start | 0.50 | 175 | -0.08 % |
| | joint fit (today's selfcal) | 0.026 | **1883** | **-0.46 %** |
| | fixed points | **0.015** | **171** | -0.08 % |
| smooth image distortion, 0.3 px | start | 0.30 | 206 | -0.05 % |
| | joint fit | 0.14 | **11520** | **+1.6 %** |
| | fixed points | 0.136 | 238 | -0.04 % |
| camera drift, 0.5 px | start | 0.50 | 134 | -0.03 % |
| | joint fit | 0.007 | 81 | -0.01 % |
| | fixed points | 0.007 | 135 | -0.03 % |

The joint fit reached a small disparity while moving and scaling the volume by up to 11 mm and 1.6 %.
Holding the points fixed reached the same or a smaller disparity and left the volume where the starting
calibration put it. On the cavity rig the pattern is the same and smaller (fixed points: warp 0.078 px
against 0.138 px for the joint fit, 3D error unchanged instead of +33 %).

Note what "fixed points" does *not* do: in the drift case the volume stays 134 um off, almost all of it
a rigid shift and a 0.03 % scale left by the starting calibration. **VSC fixes consistency, never the
frame**; the frame comes from the calibration target.

## 4. What the established methods do

Each keeps the frame by never letting the volume move freely during the correction:

- **Wieneke (2008), LaVision VSC:** the disparity of each sub-volume is removed from the camera
  mappings *at the triangulated positions*; the points are not moved, then triangulated again with the
  corrected mappings, and so on. The frame and scale are those of the plate calibration.
- **MyPTV (`calibrate_with_particles`):** the trajectory points are taken as "true" positions in lab
  space, held fixed, and each camera is calibrated alone against them (user manual).
- **proPTV (`refine_calibration.py`):** the disparity is applied to the image positions of the
  *calibration target's markers*, and the polynomial is fitted to those markers' **known** XYZ. The
  target's coordinates remain the anchor, so the polynomial's huge family of invisible deformations is
  never used.
- **OpenLPT (`modules/vsc`):** a joint fit of all cameras, but with the points held fixed within each of
  three stages and the parameters bounded around their current values.
- **openptv2 today (`selfcal.joint_self_calibrate`):** cameras and points free together, held only by
  priors and one fixed camera. This is the variant that drifted above. Its anchored use (a `KnownBody`
  or a `Dumbbell`) is the right fix when an anchor exists.

The same lesson outside PTV: Zhang et al. (2026, Meas. Sci. Technol. 37 245001, underwater stereo DIC)
found a high-order distortion model and a physical refraction model with similar reprojection errors
(0.43 and 0.13 px) but 0.047 against 0.014 mm out-of-plane displacement error, and needed a physical
prior on the refractive index to stop the fit from drifting. They judged 3D accuracy only against
independent references (a displacement stage, the measured window angle, an in-air reconstruction).

### What the literature says about the frame (read 2026-12-06)

FT: full text read; ABS: abstract only.

- **Wieneke's method** (patent US8120755, FT; Exp. Fluids 2008, ABS): the disparities are averaged at
  the points of a fixed world grid, and the mapping is refitted so that each grid point projects onto
  its image position plus the disparity. The world grid points stay where they are; triangulation is
  redone every iteration. So the frame is the plate's.
- **Wieneke 2018** (Meas. Sci. Technol. 29 084002, FT): "VSC actually changes the origin of the
  coordinate system". By default it picks the global shift that minimises all corrections together;
  when only one camera moved, that camera is left out, to keep the origin. Rotation is "not
  considered". He recommends reference marks visible in the recordings to reset the coordinate system,
  because the placement of the plate may not be accurate enough. Scale and deformation are not
  discussed.
- **Cornic et al. 2016** (ABS): self-calibration "induces a change in the world frame coordinates";
  the velocity bias is small, but the absolute position "cannot be accurately recovered". They refit
  only the exterior (pinhole) parameters.
- **Michaelis et al., ISPIV 2021** (FT): a non-parametric correction field on a 3D grid reached an
  average disparity of 0.02 px (largest 0.5 px), against 1 px without it, on a 4-camera pipe flow.
  The checks were the wall velocity going to zero and even particle counts, **not an independent 3D
  reference**. The often quoted "12 px reduced to 0.02 px" is from Michaelis & Wolf 2011 (ISPIV,
  vibration correction), not read here.
- **Novara et al., ISPIV 2019** (FT): per-image VSC removed errors of up to 120 px to below 0.1 px but
  introduced "a significant unsteady shift of the origin", which they removed by anchoring to the
  reflection of the model surface seen in the images.
- **Schanz et al., ISPIV 2019** (FT): the disparity maps are built from **Shake-The-Box tracks**,
  smoothed in time and projected back, against the refined image peaks, averaged in 10 × 10 px bins
  (about 2000 entries each). That is, from particles, not from candidate matches with ghosts.
- **Barta, Liberzon and Shnapp 2025** (FT): a polynomial (Soloff) model faithfully absorbs errors in
  the assumed plate positions; correcting those positions by up to 2.8 mm strongly reduced the 3D
  error. A flexible model inherits the world error of its target.

No VSC paper found reports a measured 3D error against an independent reference before and after the
correction. The claims of 0.01-0.02 px are disparity statistics plus checks that the flow looks right.
The common deformation of all cameras that a disparity cannot see is left as the plate calibration set
it, and is never checked.

## 5. Rules for openptv2's VSC

1. **The calibration target sets the frame; VSC never moves it.** Correct with fixed points (section 4),
   not with a free joint fit.
2. **Prefer the physical model with few parameters**; free lens terms make the weak modes ten times
   weaker. Add terms only when held-out frames show they help.
3. **Report the 3D change of every correction** (shift, rotation, scale, linear deformation) next to the
   disparity, and refuse a correction that moves the volume by more than its noise.
4. **Check 3D against something independent**: target points not used in the fit, a dumbbell or a scale
   bar seen during the experiment, or a translation stage. A disparity alone is not evidence.
5. **Build the disparity maps from particles, not ghosts** (next section): as Schanz et al. (2019) do,
   from tracked particles, smoothed in time.
6. **Use a physical datum in the images when there is one** (a wall, a reflection, reference marks), as
   Novara et al. (2019) and Wieneke (2018) do, to put the origin back.

## 6. Ghosts in the disparity maps (step 1, first results)

Wieneke's method takes the disparity of every candidate match, ghosts included, and relies on the peak
standing out. With wp2's density (1500 particles, 4 cameras, 512 px views) the truth benchmark measures
how many candidates are real particles (`vsc.disparity`):

| calibration error | search band | all candidates: true share, peak error (median / max) | unambiguous candidates | candidates persisting 6 frames in 2D tracks |
|---|---|---|---|---|
| 0.5 px | 3 px | 38 %, 0.012 / 0.031 px | 97 % true, 240 per frame, 0.012 / 0.033 px | 88 % true, 93 per frame |
| 2 px | 6 px | **2 %**, 0.16 / **1.3 px** | 3 per frame | 2 % |
| 5 px | 15 px | **0 %**, 3.0 / 6.5 px | none | 0 % |

So at the wp2 density the peak statistics hold only while the error is well inside the band; beyond
1-2 px the "particles" are almost all ghosts and the maps are wrong. Requiring each blob to be used by
one candidate only gives real particles but, at this density, too few once the band is wide.
Persistence in 2D tracks, as first implemented (tracks broken by every missed detection, a ghost made
of particles that move together persists too), does not separate them yet.

What follows from it:

- Large errors are first reduced on **few, isolated, unambiguous particles** (a sparse subset of
  blobs, or the start of a recording with low seeding), with a coarse grid, then the band is narrowed
  and the density raised. Wieneke recommends low seeding for VSC for this reason.
- A ghost filter in time needs 2D tracks that survive missed detections (gap closing) and a test that
  the disparity of a candidate stays constant along its track, not only that the tracks keep meeting.
- Within the matcher's band, the existing matching already gives mostly real particles (1-2 % ghosts
  on the benchmark), and correction with fixed points works from there.
