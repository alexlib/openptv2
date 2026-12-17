# Denser seeding on top of the image calibration: what to build next (plan, 2026-12-10)

Follows `2026-12-08-image-correlation-self-calibration.md` (the calibration from the images, the end-to-end truth test
and the band from all candidates) and continues the density ladder of `2026-11-21-detection-hypotheses-and-events.md`
(stages D2-D6). **For approval; nothing here is built yet.**

**Update 2026-12-10:** the user reopened the Shake-The-Box decision (route B). Its plan, after reading three
implementations, is `2026-12-10-shake-the-box.md`.

## Where we stand

On the end-to-end truth test (4 cameras, vortex, rendered images, 30 frames), with the cameras corrected from the
images and the band from all candidates:

| particles per pixel | ghosts | clean trajectory points per frame | exact cameras give |
|---|---|---|---|
| 0.005 | 2-3 % | 198-233 | the same |
| 0.01 | 7-9 % | 202-221 | the same |
| 0.02 | 36-43 % | 77-84 | the same |
| 0.04 | 76-79 % | 11 | the same |

So **the calibration is no longer the limit at any density**: exact cameras do no better. From 0.02 up, the limit is
how blobs are found and matched: overlapping particle images, faint particles, and many candidates along each line.
The real recordings are at 0.005-0.007 particles per pixel (wp2, lv-multi), where today's chain already does well.

## A decision on record that this plan keeps

The 2026-11-21 plan decided: *learn from image-space methods; do not rebuild Shake-The-Box*. No loop that re-renders
and shakes every particle in every frame; read the pixels once at detection, and later re-read small windows around
predictions only where the density ladder shows it is needed (stage D6). The holistic research program says the same.
Route A below stays inside that decision. Route B reverses it and is listed so the choice is explicit.

## Route A (recommended): the density ladder, from blob space out, with today's calibration as the base

Each step is measured on the end-to-end truth bench (`bench/vsc_imagecorr_e2e.py`, two seeds, 0.005-0.04) by ghosts,
clean trajectory points, trajectory length and velocity and acceleration errors, and on wp2 without truth (tracks of
50 frames or more, leave-one-camera-out error). A step that gains only by dropping true points is reverted.

**A0. Check the band on real data (small, first).** The band rule's factor for real images (one hump, no sharp part)
is reasoned, not measured. On wp2: match and track at 0.6, 0.8, 1.0, 1.2, 1.5 px; count long tracks, their
smoothness, and the leave-one-camera-out error. This is the step most likely to pay at the density the real data has.

**A1. Where the ghosts come from at 0.02.** Split the 36-43 % by kind: four-camera against three-camera matches;
merged blobs, faint (missing) blobs, or clean ones lined up by chance. The next step depends on which kind dominates.
Truth labels are available in the bench (each blob's nearest particle image).

**A2. What already exists, at density.** These were tuned at 0.005 and never run up the ladder with good cameras:
the holistic rounds (`holistic.py`), the corrective pass that claims blobs from track predictions
(`track_assisted.py`, already on in the bench), spatial uniqueness (`ghost_ilp.py`), brightness agreement between
views (`track.holistic_birth_bright`), and the split of merged blobs (`pixel_fit.py`, `merge_refine.py`). Run each on
the ladder; keep what helps.

**A3. Prediction first (Shake-The-Box's first idea, in blob space).** Today the tracks claim blobs *after* matching
(corrective pass). At 0.02 and up, let every particle with a track claim its blobs *before* matching, so the epipolar
search only sees what is left. Fewer candidates per line means fewer ghosts. This is D2 of the earlier plan with a
different order, not a new loop.

**A4. Small windows at predictions (stage D6), only if A1-A3 leave merged or faint blobs as the main loss.** Fit the
known particle image (`pixel_fit.py` already does it for shared blobs) in a small window around a prediction, or
detect there with a lower threshold.

**Stop rule:** when a step gains nothing at 0.02, stop climbing and record the density at which the chain breaks;
that is the seeding limit to recommend.

Size: A0-A2 are a few days of measuring with existing code; A3 is a change inside `two_phase`/`track_assisted`
(about a week with tests); A4 depends on A1.

## Route B (reverses the 2026-11-21 decision): a full image loop (IPR and Shake-The-Box)

Reconstruct particles from the images themselves: triangulate, render every particle into every camera with a
calibrated particle image shape, subtract, shake positions to fit the residual, find new particles in the residual
images, repeat; then predict along tracks and shake again every frame. This is what works at 0.05-0.1 particles per
pixel elsewhere. `plugins/stb_4d_refinement.py` is a prototype of the shaking only.

What it needs: a measured particle image shape per camera and volume region; a renderer and residual images for every
frame; a loop around it; most likely a GPU path for speed. Weeks to months. It pays only at seeding of about 0.04 and up,
and needs exactly the calibration that the image method now gives (a few hundredths of a pixel).

## Recommendation

Route A, starting with A0 and A1: the real recordings are sparse, A0 can help them now, and A1 tells us where the loss
at 0.02 is before anything is built. Route B only if experiments are planned at 0.04 particles per pixel or more.

## Questions for you

1. Route A as above, or reopen the Shake-The-Box decision (route B)?
2. What seeding do you plan in coming experiments? That sets how far up the ladder to go.
