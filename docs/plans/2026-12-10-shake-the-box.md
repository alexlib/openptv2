# Shake-The-Box in openptv2: the decision reopened, and a plan (2026-12-10)

**For approval; nothing is built.** The user reopened the 2026-11-21 decision "do not rebuild Shake-The-Box" on
2026-12-10 (route B of `2026-12-10-dense-route.md`). Before planning, three implementations were read in full: the
JHU Ni-lab code in its three generations. Their findings are summarised here with the points that decide the plan.

## Why now

The image calibration (`2026-12-08-image-correlation-self-calibration.md`) gives cameras that agree to 0.01-0.02 px at
every density up to 0.04 particles per pixel, without matching. Image-space reconstruction needs exactly that: a
particle shaken against the images of four cameras that disagree by half a pixel settles between them. Above 0.02
particles per pixel the blob-and-match chain is the limit (36-43 % ghosts at 0.02, about 80 % at 0.04, with exact
cameras), and that is where Shake-The-Box works (0.05-0.1 particles per pixel in the literature).

## What was read

| | ShakeTheBox-master (2019) | OpenLPT_Shake-The-Box (v1, Tan et al. 2020) | pyOpenLPT = OpenLPT_GUI + 2 build commits |
|---|---|---|---|
| Code | C++, Yale (Ouellette) tracker base | C++ + MATLAB, same base | C++ core (about 5k lines for tracers) + pybind + Python GUI and modules |
| Licence | none; Yale files "All rights reserved" | none; same | **MIT** (except MATLAB-Coder bubble code: academic only; not needed for tracers) |
| Cameras | 4 at most, Tsai pinhole, one radial term | same | any number; pinhole (OpenCV), polynomial, **pinhole + refracting plates** |
| Images | 8 bit | 8 bit | converted to 8 bit (16-bit data truncated) |
| Test data | none | SD00125: 4 cameras 1024², 50 frames, about 0.0095 ppp | `test/inputs/test_STB`: 4 cameras 1024², 100 frames, 12,500 particles (about 0.012 ppp), with truth and an e2e regression |

So: the two older codes are sources of **ideas only**; pyOpenLPT may be **ported or called**, and is the comparator.

## How they do it (common to all three, details from pyOpenLPT)

Per frame, once tracks exist (the "convergence phase"):
1. **Predict** every long track one frame ahead (a one-step "Wiener" filter of order up to 5; effectively a short
   linear extrapolation).
2. **Shake** the predictions against the images: for each particle, render its image (an elliptical Gaussian per
   camera, the "OTF"), and move it along x, then y, then z (three trial positions and a parabola, step halving each
   loop) to fit the image *plus its own projection minus all others* over a small window. Particles shake in
   parallel against one residual per loop.
3. **Ghosts out**: a brightness score per particle (ratio of measured to rendered light, the brightest camera left out);
   particles far below the mean are ghosts; two predictions that meet are merged.
4. **Residual images**: the shaken particles are subtracted.
5. **IPR on the residual** to find new particles: 2D peaks, triangulation (four-camera depth-first search, every other
   camera must confirm, each 2D peak used once by a greedy selection), shake, ghost removal, repeat (4 loops), then
   passes with one camera left out (2 loops) for particles hidden in one view; the 2D tolerance widens each loop.
6. **New tracks**: residual particles start short tracks, linked with a velocity borrowed from neighbouring long tracks;
   four points make a long track.
7. **Prune**: a track whose newest point leaves a straight-line fit of the last four by more than a fixed 0.05 world
   units is ended.

The first 4 frames ("initial phase") run IPR on the full images and link with a displacement histogram field.

## Their weak points, which the plan fixes rather than copies

- Residual = **min** (pyOpenLPT) or **max** (older) over particles, not the image minus the sum: overlapping particles
  are under-subtracted, the very case dense images are about.
- **No intensity per particle** in the rendered image (only a score); the OTF is **uniform per camera** in practice.
- **8-bit** images everywhere.
- Refraction: pyOpenLPT matches with a straight-line approximation of the curved epipolar line (marked TODO).
- Fixed constants in world units (0.05 for pruning; track length 7); no gap closing or re-linking in the forward pass
  (only the 2019 code's backward pass).
- Bugs noted by the readers in the older codes (data races in linking, wrong camera index in the residual, a
  truncated distance threshold); they do not affect pyOpenLPT's design but show the old codes cannot be trusted as
  references.

## What openptv2 brings

The multimedia camera model (`algorithms/`), blob detection and epipolar matching with the new band, the image
calibration and the candidate-histogram band (this branch), a measured per-camera particle image width from isolated
blobs (D0/D1 of the 2026-11-21 plan), `pixel_fit.py` (Gaussian fits of shared blobs at predicted positions), the
tracker (`two_phase`), the run store and the truth benches. Track joining stays in postptv
(decision of record), so gap closing is not built here.

## The plan

Built as a new tracking route that reads images and writes the same run store (targets, correspondences, linkage), so
the existing scoring, viewers and postptv work unchanged. Python + NumPy first, Cython for the two hot loops (render
and shake) once the numbers hold. Each step has a gate on truth data; a step that fails its gate is reported, not
pushed through.

**S0. Benches and the comparator (first; about 3 days).**
- Build pyOpenLPT from the local fork (MIT; tracer path) and run its `test_STB` case: its own numbers on our machine.
- Convert `test_STB` into an openptv2 case (pinhole cameras -> `.ori` with no refraction; images; truth), and run
  today's openptv2 chain on it.
- Extend our end-to-end bench (`bench/vsc_imagecorr_e2e.py`) to 0.06 and 0.1 particles per pixel, and add pyOpenLPT
  as a third contestant on it (camera files written in its format).
- **Gate:** all three cases scored by one scorer (ghosts, recall, clean trajectory points, track length, position,
  velocity and acceleration errors). This is the baseline every later step must beat.

**S1. The particle image model (about 3 days).**
- Rendering: world point -> pixel through openptv2's camera model (refraction included), an elliptical Gaussian per
  camera on a coarse volume grid, scaled by **the particle's own intensity per camera**; residual = image minus the
  **sum** of rendered particles.
- Fitted from data: isolated blobs of tracked particles (as pyOpenLPT's VSC does, and as D0 measured), per camera and
  volume region. 16-bit images kept as they are.
- **Gate:** on the rendered bench, the fitted model reproduces the true one (width within 5 %), and the residual of a
  frame rendered from the true particles is at the noise level.

**S2. IPR on single frames (about 1-2 weeks).**
- Candidates: openptv2's matching with the band from all candidates (four cameras), then three-camera passes; one
  use per blob as in pyOpenLPT's greedy selection (or `ghost_ilp.py`). Shake: position **and** intensity, the axis-wise
  three-point search with halving steps; ghosts out by intensity; peaks re-detected on the residual; 4 + 2 loops.
- **Gate:** at 0.02-0.1 particles per pixel, ghosts and recall of 3D points against the truth: better than today's
  chain from 0.02 up, no worse at 0.005, and at least as good as pyOpenLPT's IPR on both benches.

**S3. Shake-The-Box over time (about 2 weeks).**
- Initial frames: IPR + the existing tracker (`two_phase`) instead of the displacement-histogram field (or the field,
  if two_phase fails at density). Then per frame: predict (polynomial of the last 4-6 points), shake the predictions,
  ghosts out, residual, IPR on the residual, new short tracks, prune with a tolerance in pixels of reprojection, not
  fixed world units.
- **Gate:** clean trajectory points, track length, velocity and acceleration errors at 0.02-0.1: better than today's
  chain and at least equal to pyOpenLPT; speed within 3x of pyOpenLPT per frame (then Cython).

**S4. Real data and integration (about 1 week).**
- As a tracker choice in the YAML, writing the run store; a backward pass only if postptv joining does not cover it.
- wp2 (sparse, 0.006): must not be worse than today's chain (tracks of 50 frames or more, leave-one-camera-out error).
- A real dense recording is needed to claim anything at density; none is at hand (question below).

Order of cost: S0-S2 about three weeks give the answer to "does image-space reconstruction beat our matching at 0.02
and up?"; S3-S4 another three. Each gate is a point to stop.

## Choices for the user

1. **Reimplement in openptv2 (recommended) or wrap pyOpenLPT as a backend?** Wrapping is faster to a first result,
   but it truncates images to 8 bit, approximates refraction with straight epipolar lines, uses min-residuals and
   uniform OTFs, and needs camera-file conversion; openptv2's own calibration (including the image correction) would
   not be used in the loop. Reimplementing keeps one camera model and lets us fix those points; pyOpenLPT stays the
   comparator. Either way S0 is the same.
2. **Real dense data**: is there a recording at 0.02 particles per pixel or more (or could one be taken), and with how
   many cameras? Without it the claims stay synthetic.
3. **Branch**: build on `vsc/image-correlation` (needs the image calibration and the band; recommended) or first
   merge that branch into `feat/volume-self-calibration`?
