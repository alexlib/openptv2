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
