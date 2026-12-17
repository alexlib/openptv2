# Shake-The-Box in openptv2: the decision reopened, and a plan (2026-12-10)

**Approved 2026-12-10 with the choices below; built on branch `shake_openptv2` (from `vsc/image-correlation`).** The user reopened the 2026-11-21 decision "do not rebuild Shake-The-Box" on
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

## Decisions (user, 2026-12-10)

1. Reimplement in openptv2; pyOpenLPT is the comparator.
2. Test on our data (synthetic benches and pyOpenLPT's test_STB), then on real recordings: the aorta wp4/wp5.
3. Branch `shake_openptv2`, built on `vsc/image-correlation`.

## Choices that were put to the user

1. **Reimplement in openptv2 (recommended) or wrap pyOpenLPT as a backend?** Wrapping is faster to a first result,
   but it truncates images to 8 bit, approximates refraction with straight epipolar lines, uses min-residuals and
   uniform OTFs, and needs camera-file conversion; openptv2's own calibration (including the image correction) would
   not be used in the loop. Reimplementing keeps one camera model and lets us fix those points; pyOpenLPT stays the
   comparator. Either way S0 is the same.
2. **Real dense data**: is there a recording at 0.02 particles per pixel or more (or could one be taken), and with how
   many cameras? Without it the claims stay synthetic.
3. **Branch**: build on `vsc/image-correlation` (needs the image calibration and the band; recommended) or first
   merge that branch into `feat/volume-self-calibration`?

## S0, first part: pyOpenLPT's test_STB through openptv2 (2026-12-11)

The case is at `openptv_test_STB` (a local folder) (README there): cameras converted with
`make_cameras.py`, images hard-linked, `score.py` against the truth.

Conversion, three points that had to be found:
- **Mirror cameras.** pyOpenLPT's cameras have fy < 0 with a proper rotation: mirror images, which no turned camera is.
  Mirroring the world too (z -> -z) gives ordinary cameras for the same images.
- **Pixel centres.** pyOpenLPT puts a pixel's centre at its integer index, openptv2 at index + 0.5 (seen as +0.47 px in
  x and y between detected blobs and the truth, on every camera).
- **The depth axis.** The cameras stand in a ring and look horizontally; openptv2 bounds each epipolar line by the
  planes z = Zmin and z = Zmax, which along a horizontal ray lie metres away: the lines crossed whole images, camera
  pair 1-3 never matched and no point had four cameras. Turning the world so that z is a depth direction for all
  cameras (|cos| >= 0.41) fixed it. The converted cameras put every true particle on its true pixel within 1e-4 px.
  (openptv2 could clip the epipolar segment by the volume box instead, as pyOpenLPT does; not changed here.)

Scoring: a 3D point is right when a true particle lies within 30 um. The bench's blob-identity test calls many right
points wrong at this density (a blob shared by two particles is nearest to the other one): 18 % "ghosts" by blobs
against 5.7 % in 3D for the first run.

| openptv2 run (100 frames, 12,500 particles) | band px | ghosts | particles found per frame | clean trajectory points per frame | clean length, median frames | clean points in trajectories of 50+ frames | position / velocity / acceleration error, um, um/frame, um/frame² | time |
|---|---|---|---|---|---|---|---|---|
| two_phase | 1.0 | 5.7 % | 80 % | 6,606 | 11 | 9 % | 7.2 / 2.5 / 0.83 | 116 s |
| two_phase, band from all candidates | 0.41 | 2.8 % | 81 % | 8,061 | 12 | 11 % | 5.4 / 1.8 / 0.60 | 99 s |
| + shared-blob correction + 2 holistic rounds | 0.41 | 1.9 % | 88 % | 9,827 | 18 | 39 % | 2.5 / 0.8 / 0.28 | 243 s |

Reading: the points are good (2-3 um from the truth, few ghosts); what is lost is particles in overlapping images
(blobs: about 91 % of the particles in each camera; points: 80-88 % of the particles per frame), and with them the
length of the trajectories: every true trajectory is 100 frames long, openptv2's clean ones a median 11-18 frames.
pyOpenLPT reports 98 % track coverage on this case (its own metric; to be scored with ours). That gap is what S1-S3
are for.

## S0, second part: pyOpenLPT on the same case, same scorer (2026-12-11)

pyOpenLPT 2.2.5 from PyPI (prebuilt wheel, the same version as the local fork), run on test_STB with its own settings
(`tracerConfig.txt`: 2 IPR loops, 4 shake loops, 1 camera left out, 2 reduced loops), 100 frames. Its long tracks
(active, inactive, exited) are moved into openptv2's world and scored by the same `score.py`.

| | pyOpenLPT (STB) | openptv2, best run (band 0.41 px, shared-blob correction, 2 holistic rounds) |
|---|---|---|
| ghosts | 0.2 % | 1.9 % |
| true particles found per frame | 95.7 % | 87.7 % |
| positions in clean trajectories per frame (of 12,500) | 11,771 | 9,827 |
| clean trajectory length, median (true: 100) | 100 | 18 |
| clean points in trajectories of 50+ frames | 95 % | 39 % |
| position / velocity / acceleration error, um, um/frame, um/frame² | 1.65 / 0.54 / 0.18 | 2.45 / 0.81 / 0.28 |
| time, 100 frames | 26 s wall (184 s CPU, about 7 cores) | 243 s |

**A caveat about this case:** its images combine overlapping particles by the *maximum* brightness, not the sum
(`regenerate_test_stb.py:286`; every particle a Gaussian of peak 125, cut at 2 px). pyOpenLPT's min-residual matches
that renderer exactly. Cameras add light, and so does our end-to-end bench; the image model below makes the composition
a setting (sum by default), and S2-S3 are judged on both kinds of images.

S0 gate met: one scorer, both programs, the baseline to beat.

## S1: the particle image model (2026-12-11, `openptv2/stb/image_model.py`)

A Gaussian spot per camera through openptv2's camera model, a brightness per particle and camera, summed or the
brightest. The width is fitted from isolated blobs, keeping the fifth that one spot fits best (at 0.04 particles per
pixel half the "isolated" blobs are two merged particles and widened the plain median to 1.6 px for a true 1.0 px).
Gate met: width within 1.6 % at 0.005-0.04 particles per pixel on the bench; 0.877 px exact on test_STB, whose images
the model then reproduces to 0.54 grey levels rms (image: 52).

## S2: IPR on single frames (2026-12-11, `openptv2/stb/shake.py`, `ipr.py`, `peaks.py`)

Shaking alone (test_STB frame 0, true particles moved 18 um): back to 0.2 um median, 99 % within 5 um, in 1 s for
12,500 particles and 4 cameras.

IPR: openptv2's detector and matcher on the light left over, the band widening x1.5 per loop (blobs cut from partly
subtracted light have less certain centres), shake, ghosts out by brightness, 4 loops, a final joint shake.

**test_STB, frame 0** (max-composited images; tolerance 30 um):

| | particles found | ghosts | position error, median | time |
|---|---|---|---|---|
| openptv2 matching, standard blobs (today) | 80.2 % | 2.4 % | 1.51 um | 0.7 s |
| openptv2 matching, peaks | 89.6 % | 0.2 % | 0.14 um | 0.8 s |
| IPR, standard blobs | 91.4 % | 0.6 % | 0.24 um | 2.8 s |
| IPR, peaks | 92.5 % | 0.1 % | 0.21 um | 3.0 s |
| pyOpenLPT IPR (its frame 0 points that it linked, 11,643 of 11,831) | 91.9 % | 1.3 % | 1.28 um | 3.1 s |

**Cavity-rig bench, one frame** (summed light, noise, brightness drawn per camera, refraction; tolerance half a pixel,
51 um; found = of the particles seen by 3+ cameras):

| particles per pixel | matching, blobs | IPR, blobs | matching, peaks | IPR, peaks |
|---|---|---|---|---|
| 0.0075 | 61.7 % found, 12.0 % ghosts | 74.4 %, 22.1 % | 69.9 %, 13.7 % | 79.7 %, 17.1 % |
| 0.029 | 11.7 %, 56.6 % | 19.1 %, 76.2 % | 21.7 %, 47.8 % | 27.6 %, 67.4 % |
| 0.060 | 1.4 %, 88.4 % | 2.1 %, 96.8 % | 3.8 %, 81.0 % | 4.7 %, 93.7 % |

Reading:
- **test_STB: gate met.** IPR finds as many particles as pyOpenLPT's IPR, with a tenth of the ghosts and a sixth of
  the position error. What is still missing (7.5 %) is mostly hidden behind brighter particles in two or more
  cameras: only predictions from tracks can place those (S3).
- **Cavity-rig bench: gate not met on single frames.** IPR finds more particles than matching but keeps more ghosts,
  and above 0.03 particles per pixel single frames are mostly ghosts whatever the method: the four cameras sit close
  together (long, ambiguous epipolar lines), two see only part of the volume, and the bench draws each particle's
  brightness independently per camera, which takes away the cross-camera brightness agreement real particles have. A
  ghost there takes its light from pieces of real particles and is as bright as one (median brightness score 0.90 for
  ghosts, 0.98 for real particles). Tried and dropped: a limit on how badly one spot fits a particle's light (removed
  some ghosts at 0.0075, none at 0.03, and 60 % of the real particles on the noise-free test_STB). Ghosts in IPR are
  removed by time in Shake-The-Box: they do not continue as tracks. That is S3.

## Found on the way: improvements for openptv2 beyond Shake-The-Box (for discussion, not applied)

1. **Peak detection.** Local brightness maxima with a sub-pixel Gaussian fit (`stb/peaks.py`, returning openptv2
   targets) find touching particles that the standard detector merges into one blob. With openptv2's ordinary
   matcher: test_STB 80.2 -> 89.6 % of the particles found, ghosts 2.4 -> 0.2 %, position error 1.5 -> 0.14 um;
   cavity bench 61.7 -> 69.9 % at 0.0075 and 11.7 -> 21.7 % (ghosts 56.6 -> 47.8 %) at 0.03. Same speed. Needs a noise
   check on real images (the ``smooth`` option) before it can be a detection choice in the YAML.
2. **The epipolar segment bounded by the volume box.** openptv2 bounds every epipolar line by the planes z = Zmin and
   z = Zmax; for cameras that look across z (a ring of cameras, test_STB) these planes are metres away, the lines cross
   whole images and matching fails (pair 1-3 never matched until the world was turned). Clipping by the box, as
   pyOpenLPT does, would make the depth axis free to choose.
3. **The multi-peak detector** (`algorithms/segmentation.py`, `targ_rec(..., multipeak=True)`; documented in
   docs/tracking.md, not reachable from the YAML) crashes in compiled form (`prev = new_saddles.get(key)` gives None to
   a variable typed double, line 183) and relabels the whole image for every merge (quadratic in the number of
   basins: unusable at 10,000 particles). Peak detection (1) does the same job.

## S3: Shake-The-Box over time (2026-12-11, `openptv2/stb/tracking.py`, `bench/stb_run.py`, `bench/stb_vs_chain.py`)

First 4 frames: IPR, then a displacement field per neighbourhood (mean shift over all candidate displacements, the
idea of pyOpenLPT's predictive field) and linking. Every later frame: predict the long tracks (the extrapolation of
openptv2's corrective pass), shake the predictions, end the faded ones and the ones that moved more than 1.5 px from
the prediction, IPR on the leftover light with the tracked particles known, extend short tracks with the velocity of
the long tracks nearby, promote at 4 points.

**test_STB, all 100 frames** (`stb_run.py ... --max-disp 0.2 --compose max`, peaks, 3 IPR loops per frame):

| | openptv2 STB | pyOpenLPT STB | openptv2 chain (best) |
|---|---|---|---|
| ghosts | 0.04 % | 0.2 % | 1.9 % |
| particles found per frame | 95.5 % | 95.7 % | 87.7 % |
| positions in clean trajectories per frame | 11,853 | 11,771 | 9,827 |
| clean share of trajectories of 5+ frames | 99.3 % | 98.0 % | 95.2 % |
| clean length, median (true 100) | 100 | 100 | 18 |
| clean points in trajectories of 50+ frames | 95.2 % | 95.2 % | 39 % |
| position / velocity / acceleration error, um | 1.11 / 0.43 / 0.14 | 1.65 / 0.54 / 0.18 | 2.45 / 0.81 / 0.28 |
| time, 100 frames | 392 s, about 1 core (4 s per frame) | 26 s wall, 184 s CPU | 243 s |

Quality gate met: equal or better than pyOpenLPT on every measure. Speed is not met: about twice pyOpenLPT's CPU time,
fifteen times its wall time (single-threaded numpy; Cython and threads for the render and shake loops are the obvious
next step).

**Cavity-rig bench, 30 frames, exact cameras** (`stb_vs_chain.py`, tolerance half a pixel; seed 0):

| particles per pixel (camera 1) | method | ghosts | found | clean share | clean points per frame | clean length median | velocity / acceleration error, um |
|---|---|---|---|---|---|---|---|
| 0.010 | openptv2 chain | 5.2 % | 37 % | 85 % | 199 | 13.5 | 3.2 / 1.08 |
| | STB | 11.5 % | 47 % | 47 % | 209 | 30 (all) | 2.5 / 0.85 |
| 0.039 | openptv2 chain | 51 % | 7 % | 58 % | 62 | 8.5 | 5.0 / 1.66 |
| | STB | 58 % | 13 % | 2 % | 26 | 30 | 4.2 / 1.42 |
| 0.078 | openptv2 chain | 90 % | 0.8 % | 28 % | 4 | 7 | - |
| | STB | 79 % | 0.8 % | 0.4 % | 1 | 18 | - |

Reading: on this rig STB tracks the particles it finds for the whole sequence (median 30 of 30 frames) with smaller
velocity and acceleration errors, but ghosts form tracks of their own. A ghost is where rays of several real particles
meet; in a smooth flow those particles move together and the ghost moves smoothly with them. Nothing here breaks
that: the four cameras sit close together (long, ambiguous epipolar lines), and the bench draws every particle's
brightness independently in each camera, so a ghost cannot be told by brightness that disagrees between cameras.
On test_STB (cameras about 90 degrees apart, one brightness per particle) the ghosts do not survive.

Open for S3: (a) ghost tracks: compare the brightness a track shows in each camera over time (real particles keep
their ratios, ghosts borrow light that changes), and let ghost tracks lose their light to the real particles found
later; a bench variant with one brightness per particle and camera geometry like real rigs; (b) speed.

## S3, second round: what the cavity-rig "ghost tracks" were, a better shake, speed (2026-12-11)

**Brightness was not the cause.** `stb_vs_chain.py --light` now draws each particle's brightness anew per camera and
frame (`frame`, as before), once per particle and camera (`camera`), or once per particle (`particle`, as test_STB).
At 0.04 ppp STB's clean share was 2.7 / 3.5 / 2.3 %: the same. The explanation in S3 was wrong.

**Most of them were depth errors, not ghosts.** On this rig 0.1 mm in depth (z) moves the images 0.19 px (worst
camera, median), 0.1 mm sideways 1.05 px: depth is seen five times less sharply. Of STB's points called wrong at
0.04 ppp, most lie on their own true particle's image in all four cameras, off by 0.12 mm in z (median) and 0.015 mm
sideways. The 3D test (half a pixel sideways, 0.05 mm) asks for a depth a tenth of a pixel would show. The bench now
also scores **in the images**: a point is right when its images lie within half a pixel of one true particle's images
in every camera that sees that particle (a ghost, made of different particles' images, still fails). Both are reported.

**The shake could not fix a depth error.** It moved along x, y, z with one step in mm set by the sideways pixel size;
in 4 rounds of halving steps it reaches about 1 px sideways, 0.1 mm, which in depth is a fifth of a pixel of image
motion. Now it searches along each particle's own principal directions of image motion (eigenvectors of
sum_c J_c^T J_c over the cameras that see it, J_c the 2 x 3 pixel motion per mm), with steps that move the images
equally (`shake.search_directions`). With cameras far apart (test_STB) this is about x, y, z with equal steps. A
0.3 mm depth error on the cavity rig: the old shake leaves 0.21 mm, the new one 0.0016 mm (unit test added).

| cavity bench, scored in the images, light `frame` | ghosts | found | clean share | clean points per frame | clean length median | velocity error, um |
|---|---|---|---|---|---|---|
| 0.010 ppp, chain | 1.8 % | 38 % | 99 % | 236 | 14 | 3.8 |
| 0.010 ppp, STB, x/y/z shake | 3.8 % | 51 % | 78 % | 339 | 30 | 8.5 |
| 0.010 ppp, STB, principal directions | 2.2 % | 49 % | 85 % | 354 | 19 | 5.0 |
| 0.039 ppp, chain | 35 % | 9 % | 91 % | 99 | 8 | 6.4 |
| 0.039 ppp, STB, x/y/z shake | 28 % | 21 % | 19 % | 190 | 15 | 18.0 |
| 0.039 ppp, STB, principal directions | 14 % | 15 % | 55 % | 228 | 6 | 10.6 |
| 0.078 ppp, chain | 80 % | 1.6 % | 80 % | 13 | 7 | 11.8 |
| 0.078 ppp, STB, principal directions | 23 % | 1.1 % | 43 % | 23 | 6 | 12.7 |

(Light `particle` gives the same picture: at 0.039 ppp STB 15 % ghosts, 57 % clean share, 300 clean points per frame.
Scored in 3D, STB's ghosts at 0.010 ppp are 8 % against the chain's 5 %; the chain's triangulated depth is sharper than
the shake's on this rig, which shows in the velocity errors too.)

test_STB, 100 frames, with the principal directions: ghosts 0.02 % (was 0.04 %), found 95.4 %, clean points per frame
11,861 (11,853), median length 100, errors 1.11 / 0.43 / 0.14 um (the same).

**Tried and dropped: every distance test in image pixels.** A 3 x 3 metric W with |d W| = image motion of a move d
(averaged over the volume) for the "moved too far from the prediction" test, two particles on one spot, and linking.
At 0.039 ppp, light `particle`, scored in the images:

| distances in image pixels for | ghosts | found | clean share | clean points per frame | clean length median |
|---|---|---|---|---|---|
| none (kept) | 15 % | 17 % | 57 % | 300 | 7 |
| the move test | 20 % | 26 % | 26 % | 292 | 22 |
| the move test, one spot | 20 % | 26 % | 26 % | 289 | 22 |
| the move test, linking | 22 % | 29 % | 24 % | 317 | 26 |

Measured in image pixels the move test lets tracks run three times longer but onto their neighbours: on this rig two
particles 0.4 mm apart in depth have images under a pixel apart. The strict test (1.5 px sideways = 0.15 mm in any
direction) ends those tracks instead; fewer ghosts was the aim.

**Speed.** A spot is the product of a row and a column profile, so the misfit needs 2 x 9 exponentials per particle and
camera instead of 81: sum(a g) = gy^T a gx, sum(g^2) = |gy|^2 |gx|^2, sum(a^2) once per window. The rendering adds
spots with `bincount`. Same results to 1e-8 mm. test_STB, 100 frames: 392 s -> 177 s on one core, the same scores;
pyOpenLPT takes 184 s of CPU (26 s wall on 7 cores). Threads over chunks of particles
were tried and dropped: 1.35 s -> 1.1 s at best for 12,000 particles (the arrays are small; Python and the GIL
dominate). The next step is a compiled kernel for the misfit (Cython, as `algorithms/`).

**Left open:** on the cavity rig at 0.04 ppp STB's tracks are short (median 6-7 frames). Depth is noisy there, so the
prediction is noisy in depth, and the move test cannot tell a noisy prediction from a swap to a neighbour. A longer
prediction fit (quadratic least squares over 6 or 8 points instead of 4) was tried: no gain (median length 8, clean
share 53 % instead of 57 %), so the prediction noise is not what ends them. Not pursued further: real rigs (test_STB,
and the real data of S4) look from wider angles.

Also found: `openptv2/plugins/stb_4d_refinement.py` is an unused prototype shake (single pixel brightness along fixed
x, y, z steps); `openptv2.stb` replaces it.

## S4, first part: the aorta rig (2026-12-11, `bench/stb_score_truth.py`)

Which "wp4/wp5 from aorta": `CompleteTest` is the aorta experiment (the aortic-particle-pipeline reads
`CompleteTest/wp1`) and has wp1-wp4, no wp5; `LV` (the left ventricle) has wp4 and wp5. Asked; in the meantime the
aorta rig was tested on `CompleteTest-e2e-local/wp2` (real, no truth) and `Synthetic-CompleteTest` (the same rig and
calibration, rendered from the measured wp1 flow, with the real background and a rendering calibration 0.12-0.34 px
off, 1500 particles, 0.006 ppp, truth for 400 frames).

`stb_run.py` now reads frames as the pipeline does (splitter views, negative, masks, ROI; high-pass when
`ptv.hp_flag`). The width fit needed two fixes for real, undersampled spots (sigma about 0.5 px): its misfit is now
relative to the brightest pixel (relative to the fitted peak, a vanishing spot with a far higher peak fitted "best" and
all four cameras came out at the 0.3 px bound with peaks above 255), and fits at the lower bound (unresolved one- or
two-pixel spots, about one in eight) are left out. A pixel-integrated spot (erf profile) was tried and dropped: on
rendered images it fits no better than a point-sampled one of slightly larger width.

**The rig sees depth 6.4 times less sharply than sideways** (one camera behind a four-way splitter: small angles; 1 mm
moves the images 0.9 px in depth, 5.8 px sideways). Tracks end mostly at the 1.5 px move limit, by depth moves (median
0.38 mm, 0.36 px in the images).

**Real wp2, frames 1-100** (no truth; `scripts/realism_metrics.py` measures; STB as on test_STB): STB keeps more
points in tracks of 4+ frames (1,220 per frame against 996) with less jitter around an 11-frame fit (sideways 0.0066
against 0.0084 mm, depth 0.035 against 0.039) and a similar jump share (1.3 against 1.45 %), but its tracks are
short (median 5 against 12; 374 points per frame in tracks of 20+ against 718). Without truth these numbers depend on
which tracks survive, so the comparison was repeated on the synthetic twin:

**Synthetic aorta, frames 1-100, scored in the images (1 px, by particle id):**

| | ghosts | found | clean share | clean points per frame | clean length median | velocity error, um |
|---|---|---|---|---|---|---|
| openptv2 two_phase (the case's stored run) | 7.6 % | 72 % | 91 % | 1,007 | 18 | 20.7 |
| STB as on test_STB (4 + 3 IPR loops) | 23 % | 63 % | 57 % | 758 | 9 | 17.9 |
| STB, 1 IPR loop | 13 % | 64 % | 79 % | 805 | 8 | 18.6 |
| STB, 1 IPR loop, camera ratio <= 2.5 | 7.8 % | 61 % | 88 % | 796 | 9 | 18.9 |
| STB, 1 IPR loop, camera ratio <= 2 | 6.1 % | 59 % | 91 % | 782 | 9 | 19.0 |

On one frame IPR's later loops add almost only ghosts here (loop 1: 988 real, 72 ghosts; loop 2: +98 real, +207
ghosts; loops 3-4: +9 real, +303 ghosts): each loop widens the band 1.5 times and with small camera angles a wider
band matches unrelated particles. openptv2's matching alone gives 1,086 real, 83 ghosts. Brightness alone cannot
tell ghosts here (particle brightness spreads by a factor of about 3, log-sigma 1.1), but its spread over the cameras
can: brightest / dimmest camera median 1.4 for real particles, 3.3 for ghosts (`ratio`, new option, new particles only).

Tried and dropped: **the prediction as a prior in the shake** (one round without it measures how far predictions miss,
then a move costs its Mahalanobis distance times the image noise on top of the misfit): tracks longer, clean share
lower in every variant (79 -> 71 %, 57 -> 46 %); and **a looser move limit** (2.5-6 px): on real wp2 the jump share went
from 1.3 % to 5.5-16 %.

**Reading.** On the aorta rig STB now equals openptv2's chain on cleanliness (ghosts, clean share) and slightly on
velocity error, but finds fewer particles (59 against 72 %) and its tracks are half as long. Its strength on test_STB
(cameras about 90 degrees apart, one brightness per particle) does not carry over to small-angle splitter rigs as it
is. Open: where the 13 points of found particles go (the shake and keep step drops about 100 of the 1,086 real
matches per frame), and why tracks end early (depth moves at the move limit).

## S4, diagnosis on the aorta twin: where ghosts come from, where particles are lost, why tracks end (2026-12-11)

**Not refraction.** STB projects with openptv2's own camera model, the exact air-glass-water path
(`imgcoord.img_coord_batch`; the refraction lookup table is not built here and would differ by < 0.001 px). Projecting
the truth and triangulating it back with `point_positions` returns it within 0.06 um (median; 0.16 um max; 1e-4 px).
That remainder is the refraction iteration's stopping rule (`multimed_r_nlay_iterative`, stop when the ray misses by
< 1 um): run to machine precision the shift changes by 0.004-0.05 um per camera, and the triangulation enlarges it in
depth. A thousand times below blob-centre noise (0.1 px).

**The twin's cameras are shifted** against its images by a near-constant 0.12 / 0.24 / 0.24 / 0.34 px (the rendering
calibration was perturbed on purpose); blob centres agree with the true pixel positions to 0.1 px (no convention
offset).

**Ghosts come from leftover light.** With the true particles shaken into place and their model spots subtracted, the
detector still finds blobs in what is left (per camera, of 1,500 particles; cameras corrected):

| the model is fitted to | one width per camera | each particle its own width |
|---|---|---|
| high-pass images (openptv2's preprocessing) | ~715 | ~434 |
| images minus the static background (no high-pass) | ~450 | ~237 |

Spot cut at 2 px (the run's radius): ~900; cameras not corrected: ~960. Order of effect: the high-pass filter reshapes
spots (x1.6), particles differ in width (0.5-1.05 px, x1.7), the spot cut (x1.25), the camera offsets (x1.1, but they
move the positions 0.19 mm against 0.06). IPR's later loops and the tracking IPR reconstruct this light as particles.

**Where true particles are lost** (best run: 1 IPR loop, ratio <= 2; frames 10-56, 70,500 particle-frames): found 59.7 %;
a blob in fewer than 2 cameras 13.3 %; matched by openptv2's matching but dropped by IPR's shake/keep tests 12.3 %;
blobs in 2+ cameras but not matched 9.8 %; reconstructed but in no output track (short track died) 4.8 %. Blobs per
true particle: 4 cameras 58 %, 3 cameras 21 %, 2 cameras 8 %, fewer 14 %.

**Why tracks end** (3,539 ends, frames 5-60): 63 % are good tracks cut by the move limit (prediction and shaken point on
the same true particle; 70 % of the image motion along depth), 23 % predictions 1-3 px off their particle, 7 % pulled
onto nothing, 4 % ghost tracks, 0.1 % swaps to a neighbour.

The move limit counted in image pixels (`move_in_image`, option): tracks median 18-66 frames (was 9), clean points per
frame 823 (782), but velocity error 28-32 um (19; the chain 21) and clean share 66-74 % (91 %): the tracks now carry the
shake's depth noise, which the limit in mm used to cut off.

**Reading.** STB on this rig is held back by two things: (1) its particle model does not match these images (one width
per camera, high-pass-reshaped spots, calibration offsets), so the light it cannot explain becomes ghosts, and the
tests that remove them drop real particles; (2) one frame's images fix depth five to six times less sharply than
sideways, and the shake re-estimates depth from each frame alone, so a track's depth is noisy and the move limit must
choose between cutting good tracks and admitting noise. Neither is refraction.

## Summary of findings across cases

All findings, checked on nine cases (splitter, four separate cameras, the two-rig setup, allCam, case 352, test_STB),
with what they mean for STB-lite, dense seeding and a background creator: `docs/plans/2026-12-11-stb-insights.md`.
