# Image-based volume self-calibration: correlate the images, do not match particles (plan, 2026-12-08)

Branch `vsc/image-correlation` (from `feat/volume-self-calibration`).

## The idea in plain words

Every self-calibration we have tried so far first finds particles in each camera and decides which blobs belong
together (matching). At high seeding density matching becomes ambiguous: many wrong combinations (ghosts) fit inside the
epipolar band, and the corrections we compute from them are polluted.

The image-based method skips matching. Take camera A's image and camera B's image as camera A would see it if every
particle were on one depth plane (we already have this map: `rectify.mapped_image`). A particle that really is on that
plane lands on itself; a particle in front of or behind the plane lands shifted **along** the epipolar line, by an amount
that grows with its distance from the plane. If the calibration is right, it never lands shifted **across** the line.

Now cross-correlate a small window of camera A's image with the same window of the mapped camera B image. Each real
particle adds a peak somewhere on a line through the centre of the correlation map (the epipolar direction); each wrong
pairing adds a peak at a random place. Summed over many frames, the real pairs build a bright **band**, the wrong ones
a flat background. If the calibration is off, the band does not pass through the centre: its sideways offset is the
calibration error in that window, in camera A's pixels. No particle was ever matched.

Doing this in many windows and on a few depth planes gives a map of the error across the volume, the same quantity our
particle-based check measures (the signed distance of a blob from its partner's epipolar line), but from the raw images.

## Where the method comes from (what was checked)

- US patent 10943369 B2 (LaVision GmbH, inventor B. Wieneke; priority DE 2017-05-15, granted 2021), read in full:
  - images of all cameras rectified onto a common plane (z = 0), optionally after background subtraction;
  - divided into equal interrogation windows;
  - 2D cross-correlation of each camera pair, summed over many time points ("better statistics through more particles");
  - real pairs form "a longitudinally extended band", reduced to a line;
  - the line's perpendicular offset gives one correction vector per window and pair;
  - the mapping functions are shifted (two cameras: half each; three cameras: one reference and zero-sum constraints);
  - repeated on parallel planes for sub-volumes;
  - the window size limits the depth slab (64 x 64 px, |shift| < 32 px in the example);
  - band width about √2 × particle image size.
  - The patent gives no accuracy numbers and no density limits.
- Its predecessor for light sheets: Wieneke (2005), Stereo-PIV using self-calibration on particle images, Exp Fluids 39.
- Wieneke (2008), Volume self-calibration for 3D PIV, Exp Fluids 45:549-556. Correction: this paper is particle-based
  (triangulation with a wide band, disparity maps summed over recordings, peak picking), not image correlation as I said
  before. The image-based version is the patent's.

## What it can and cannot see

- **Can see:** the sideways (across-epipolar) error per window, per camera pair, per depth slab, at densities where
  matching fails, and without any detection threshold.
- **Cannot see:** an error along the epipolar lines: a wrong depth scale, a wrong glass thickness or water index, a
  common move of all cameras. All cameras then agree on the wrong place. Only the calibration target or a dumbbell sees
  that; the target stays the anchor of any correction (as in `vsc.run`).
- **Needs:** the particle images to be distinct enough to correlate (any density at which PIV works), and enough frames.
  It does not need the particles to move.

## How we adapt it

We work in camera A's pixels instead of a global plane (our map already does that): A's window against B mapped into A
through the plane z0. Then the result comes out in pixels, with the same sign convention as `rectify.epipolar_offsets`,
and can be compared directly with the particle-based offsets.

For each reference camera A, other camera B, plane z0 and window:
1. Preprocess every image: subtract the per-pixel minimum over the frames used (steady background, reflections), clip
   at zero. (Option: a local background removal for uneven lighting.)
2. Map B into A through z0. Pixels B does not see are masked.
3. Cross-correlate the window (FFT, zero-mean, normalised by the window energy), sum over frames.
4. The band direction comes from the geometry, not the data: the epipolar direction at the window centre (rays at two
   depths projected into A). Sum the correlation along that direction for every sideways offset: a 1D profile. Its peak
   (three-point Gaussian, sub-pixel) is the offset; its height over the background noise is the strength.
5. Only shifts along the band within a chosen length are summed (a depth slab around z0); the along-profile shows how
   the particles in that window are spread in depth.

Output per window: offset [px], strength, number of frames, band length used, depth slab.

## Steps, each judged before the next

1. **Measurement module and unit test.** `openptv2/vsc/imagecorr.py` (headless): preprocessing, the window
   correlation, the band profile and peak. Test on a synthetic two-camera rig with rendered particle images: a known
   shift of one camera is recovered to < 0.1 px; zero shift gives zero; the result does not depend on which plane is
   used as long as the slab holds particles.
2. **Truth test on case 352** (synthetic images, cameras at the noise floor). Unchanged cameras give offsets near zero.
   Then disturb one camera by known amounts (a shift and a rotation worth 0.3-2 px): the measured offsets must follow the
   offsets the disturbance predicts window by window. Note: the three cameras lie in one plane, so the epipolar lines
   are rows and only vertical errors are visible (an honest limit of that rig).
3. **Real data: agreement with the particle-based offsets** on wp2 (real, four views, many frames) and allCam (real,
   four cameras, 5 frames): per window, the image offset against the median signed offset of matched particles in the
   same window. They should agree where matching is easy.
4. **Density test (the reason to do this).** Render synthetic images of a known rig at increasing seeding (0.005 to 0.1
   particles per pixel) with a known camera error. Measure for each density: does particle-based VSC still find the
   error (consistent matches, band), and does the image method? The method is worth having if it holds at densities
   where matching breaks.
5. **Correction (only if 2-4 pass).** Turn the per-window offsets into corrected camera models: each window and plane
   gives a virtual correspondence (the window centre on plane z0 in A, and the point the measured offset moves it to in
   B), fitted with the existing joint fit (`vsc.correct.correct_jointly`), the target as anchor, so that the volume does
   not drift. Judged as before, not by disparity alone: consistent matches on frames not used, target points left out of
   the fit, and truth where we have it.
6. **A marimo viewer** (`gui/imagecorr_nb.py`): the summed correlation maps of all windows on one page, with the
   predicted band direction and the measured offset drawn on each. The band itself is a very direct picture of the
   calibration error, and of how sharp it is.

## Defaults (to change after step 2 if needed)

- Windows 32 x 32 px with 50 % overlap (case 352 images are 256 x 256 px; 64 px on 1-2 Mpx images).
- Planes: the middle of the measured volume, plus two more at a quarter from each end, for sub-volumes.
- Frames: all available, at least 20 for a stable band (to be measured in step 2: offset scatter against frames).
- Reference camera: each camera in turn; pairs combined as in the patent (zero-sum shifts) only in step 5.

## Not in this plan

Tomographic reconstruction and back-projection (the MART-based variants of other authors); lens-term fitting from
image correlation; time-dependent (per-frame) corrections.

## Results, steps 1-4 (2026-12-09)

Code: `openptv2/vsc/imagecorr.py` (`measure`, `correlate`, `band_offset`), test `tests/unit/test_vsc_imagecorr.py`. The
study scripts (case runs, density test, figures) are in the session scratch folder, not in the repo yet; a CLI comes
with step 5 or 6.

Three fixes were needed before the band could be read without bias:
- **Overlap correction.** The correlation of two windows overlaps less and less with the shift, which pulled every
  peak towards zero (1.17 px read as 1.08). Dividing by the overlap removed it.
- **High-pass filter.** The edge of the lit volume (a window half full of particles) draws a broad band of its own,
  along the image rows; where it runs along the epipolar direction it is read as the band (errors of 0.5 px).
  Subtracting a 4 px Gaussian blur from every image leaves only the particle images.
- **Peak fit.** A Gaussian through the top of the profile, over ±1 px, instead of three samples 0.25 px apart.

**Step 1, synthetic rig (cavity rig, 320 x 256 px, 30 frames).** Known errors of camera 2 (a 0.3 mm shift, 0.2 px; a
0.0002 rad turn, 1.17 px) are recovered: median error 0.01 px, 90 % of the windows with a clear band (strength >= 10)
within 0.25 px. Windows at the edge of the particle volume have a weak band and are rejected by the strength.

**Step 2, case 352 (rendered images, cameras at the noise floor, 100 frames, 32 px windows).**
- Unchanged cameras: image offsets agree with the matched particles' offsets to a median 0.005 px (cameras 1-2), 0.02-
  0.04 px for the other pairs; 90 % of windows within 0.12-0.30 px.
- Camera 2 turned by 0.0005 and 0.002 rad: measured 1.00 and 4.02 px where the matched particles say 1.02 and 4.02.
- Frames: 5 already give the right median (1.00 px); the window-to-window spread falls from 0.55 px (5 frames) to 0.17
  (40) and 0.13 (100).
- Cameras 1-3 (the widest pair) give fewer windows with a band (52 of 225): the depth range spreads the band over more
  than the window holds.

**Step 3, wp2 (real, four views of 512 x 512 px, 100 frames, 64 px windows).** For all six camera pairs the image
offsets agree with the matched particles: median difference 0.01-0.07 px, 90 % of windows within 0.08-0.24 px, and the
same pattern across the image (correlation 0.74-0.94 between the two maps; `docs/images/imagecorr_wp2_maps.png`).
Where the error is large the image method reads it 0-30 % larger (slope 0.96-1.29). Open: the matched particles may
under-report large offsets because matching cuts at the band edge; to check by rematching with a wide band.

**Step 4, density (synthetic, cavity rig, 4 cameras, camera 2 turned by 1.2 px, 20 frames, real detection and
openptv2 matching on rendered images).** `docs/images/imagecorr_density_test.png`.

| particles per pixel | blobs that are one particle | right matched pairs | image: 90 % of windows within | matched pairs, histogram peak: 90 % within |
|---|---|---|---|---|
| 0.002 | 93 % | 94 % | 0.16 px | 0.01 px |
| 0.005 | 87 % | 83 % | 0.17 px | 0.01 px |
| 0.01 | 76 % | 56 % | 0.16 px | 0.01 px |
| 0.02 | 58 % | 22 % | 0.15 px | 0.16 px |
| 0.05 | 27 % | 4 % | 0.15 px | 1.3 px (fails) |
| 0.1 | 6 % | 1 % | 0.26 px (30 windows) | 1.9 px (fails) |
| 0.2 | 1 % | 1 % | 0.73 px (3 windows, fails) | 2.2 px (fails) |

Plain reading:
- **Sparse images (below 0.01):** matching is better, about ten times more precise per window, because every particle
  gives an exact offset. The image method's 0.15 px spread per window does not depend on density; it is the statistics
  of 20 frames (it falls with more frames, step 2).
- **0.02:** the two are equal. The median of matched pairs already fails (0.8 px), because ghosts pull it towards the
  middle of the band; a histogram peak (as in Wieneke 2008) still finds the error.
- **0.05 and 0.1:** only the image method works. Matching finds 4 % and 1 % right pairs; the band is still there.
- **0.2:** the particle images overlap into a carpet; nothing works.

So the image method extends the density at which the calibration can be checked and corrected from about 0.02 to about
0.05-0.1 particles per pixel, and needs no detection settings. On sparse images it adds nothing to the particle method.

## Next, for discussion

- Step 5, the correction from the image offsets, needs a dense recording to be worth it; none of our real data is dense
  (wp2 0.006, case 352 0.004, allCam lower). Options: a dense synthetic case with truth, or a real dense recording if
  one exists.
- Step 6, the viewer of the summed correlation maps (the band per window) is cheap and useful on any data as a picture
  of the calibration error.
- The wp2 slope question (do matched particles under-report large offsets?).

## What a perfect calibration can buy, by density (2026-12-10)

Same synthetic scenes (cavity rig, 4 cameras, rendered images, real detection, openptv2 matching, 10 frames), matched
with exact cameras and with camera 2 off by 1.2 px, each with the band it needs. Truth-scored four-camera points.

| particles per pixel | cameras | band | right points per frame | ghosts | 3D error of right points |
|---|---|---|---|---|---|
| 0.002 | exact | 1 px | 142 | 12 % | 11 um |
| 0.002 | 1.2 px off | 2 px | 138 | 24 % | 77 um |
| 0.005 | exact | 1 px | 157 | 26 % | 24 um |
| 0.005 | 1.2 px off | 2 px | 147 | 48 % | 78 um |
| 0.01 | exact | 1 px | 100 | 51 % | 46 um |
| 0.01 | 1.2 px off | 2 px | 77 | 81 % | 83 um |
| 0.025 | exact | 1 px | 12 | 87 % | 69 um |
| 0.025 | 1.2 px off | 2 px | 9 | 98 % | 123 um |

Reading: up to about 0.01 particles per pixel a right calibration halves the ghosts, adds up to 30 % right points and
makes the 3D error 2-7 times smaller (the part that drives velocity and, much more, acceleration noise). There the
particle-based correction already works. From 0.02-0.025 on, where only the image method can measure the error, even
exact cameras leave frame-by-frame matching broken (12 right points of a few thousand particles, 87 % ghosts) and the
blobs themselves overlap (3D error 69 um with exact cameras). At those densities the calibration is necessary but not
sufficient: the reconstruction has to change (iterative particle reconstruction from the images, Shake-the-Box style
tracking that predicts each particle from its track), and those methods need the calibration to about 0.1-0.2 px,
which is what the image method gives. Caveats: one rig geometry, untuned detection, no tracking run yet.
