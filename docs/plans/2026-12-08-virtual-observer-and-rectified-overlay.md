# A virtual observer camera and a rectified overlay: seeing what the calibration thinks (plan, for discussion)

> **Status 2026-12-17:** Part B built (rectified overlay, disparity viewer, #80). Open: part A, the virtual observer; see the [open-work plan](2026-12-17-open-work.md), section 3.

Date: 2026-12-08. Proposed by the user; nothing is built yet.

## The problem

With cameras that look from nearly the same direction (case 352: three cameras nearly in a line) every epipolar line
in an image is nearly parallel to every other, and a blob has many candidates along it. Whether a match is right, and
whether a wrong one comes from the detection or from the calibration, cannot be judged by eye in the real images. The
3D scatter plot shows where the points are, but it is cut off from the images, has no epipolar lines and no rays, and
cannot be clicked to see a particle in the cameras.

Two complementary tools: a camera that does not exist, placed where the real ones are not (A), and the real images
mapped onto each other so that agreement and disagreement become visible (B).

## A. The virtual observer camera

### What it is

A pinhole camera (no lens distortion, no refraction: it sits in the fluid, or the fluid is left out; straight rays)
placed by the user, by default **at a right angle to the rig**: looking across the real cameras' mean viewing
direction, so that depth, the direction the real cameras resolve worst, runs across its image. Built as an ordinary
openptv2 `Calibration` with a single-medium `ControlPar` (all indices 1), so that the existing `project_pixels` works
for it unchanged. An orthographic (telecentric) option draws depth without perspective, as a true side view.

### What it shows

1. **The world as the calibration sees it.** Every triangulated particle of a frame drawn into the virtual image, as a
   Gaussian spot rendered by the existing generator (`scripts/generate_synthetic_images_from_targets.py:render_image`):
   a picture from a side nobody photographed.
2. **How sure each point is.** The 3D uncertainty of each point (elongated along the real cameras' viewing axis, five
   to six times longer in depth) drawn as an ellipse: from the side the depth uncertainty is directly visible.
3. **Rays instead of epipolar lines.** A blob in a real camera is a ray through the water (`ray_tracing`, refraction
   included); the part in the fluid is a straight line, so in the virtual image it is a line. For a chosen blob in
   camera 1, its ray and the rays of all candidate blobs in cameras 2 and 3 (those within the band of its epipolar
   line): the right match is where three rays meet at one point; ghosts are where only some meet, elsewhere along the
   ray. With nearly parallel cameras the rays cross at small angles, and the length of the stretch where they all
   come close is the depth ambiguity, made visible.
4. **Interactivity.** Click a point in the virtual view: the blob in each real camera is highlighted in a crop of the
   real image, with its epipolar lines and its track. Click a blob in a real camera: its ray and the candidates' rays
   appear in the virtual view.
5. **What the model predicts for the real cameras.** The same renderer draws the triangulated particles into each
   real camera with the real camera model; overlaid on the real image, missed detections, extra blobs and merged
   blobs stand out (predicted spot without a blob, blob without a spot).

### Uses beyond looking

- the rays' miss distances (per camera, in 3D) as short segments in the side view: where the calibration disagrees,
  seen in the volume rather than in pixels (complements `vsc.leftover`);
- tracks drawn in the side view with their error bars from `trajectory_fit`: depth noise against real motion;
- the same view before and after `vsc.run`.

## B. The rectified overlay (a disparity check in the images)

### Plane overlay

For a pair of cameras (1, 2) and a chosen depth plane z0: for every pixel of camera 1, follow its ray (with refraction)
to the plane, project that point into camera 2, and take camera 2's image there (`scipy.ndimage.map_coordinates`).
Camera 2's image is thereby mapped onto camera 1's. Shown in two colours (camera 1 red, mapped camera 2 cyan):

- particles at depth z0 coincide (white);
- particles at other depths are displaced **along** the epipolar direction, by an amount proportional to their
  distance from z0 (a depth slider sweeps the plane: particles come into register at their depth);
- a displacement **across** the epipolar direction, at any depth, is a calibration (or detection) error: what the
  matcher's band has to absorb.

### Rectified pair

The standard stereo rectification: both images resampled so that epipolar lines become image rows (with refraction the
epipolar lines are curved, but within 0.09 px of straight over the volume on wp2, so a row-wise rectification is close).
Then every matched particle's vertical offset between the two images is its calibration error and its horizontal offset
its depth. Drawn as arrows (magnified) over the image, the vertical offsets show the pattern of the remaining error
across the image (lens distortion, the window, the 0.12 px place-tied error of wp2) and how it changes after `vsc.run`.

### All cameras on one plane

Averaging all cameras' images mapped onto the same plane (plane sweep, as in synthetic-aperture imaging): particles at
z0 add up, others blur. It shows how well the rig resolves depth at all; with nearly parallel cameras (case 352) the
blur along depth is long.

## How it would be built

1. `openptv2/virtual_observer.py` (headless, tested): build a virtual camera from a pose (position, look-at, up, focal
   length, image size) or "at a right angle to the rig"; project points, rays (as line segments clipped to the volume)
   and uncertainty ellipses; render Gaussian spots.
2. `openptv2/rectify.py` (headless, tested): plane mapping of one camera's image onto another's at depth z0; row-wise
   rectification of a pair; offsets of matched particles across and along the epipolar direction.
3. Static figures for case 352 and wp2 (side view with rays of one ambiguous blob; plane overlay at three depths;
   rectified pair with offset arrows), to judge whether the views help before making them interactive.
4. An interactive marimo notebook (`gui/virtual_observer_nb.py`, next to `visualize_calibration_nb.py`): frame and
   particle selection, depth slider, click a point to see it in all cameras.

Tests (synthetic rig, truth known): the virtual camera projects true points where a pinhole should; rays of a true
match meet within the noise and those of a ghost do not; the plane overlay registers synthetic particles at z0 to
0.1 px; a camera moved by 0.5 px shows a 0.5 px offset across the epipolar direction and none along it.

## Questions for the discussion

1. Start with the static figures for case 352 (step 3) to see whether the views help, before building the notebook?
2. The virtual camera: perspective or orthographic by default, and at a right angle to the rig or user-placed only?
3. The interactive tool: a marimo notebook (like the calibration viewer) or the TraitsUI GUI?
4. Should the rendered "predicted image" of the real cameras (A.5) be part of the first step? It is the most direct
   detection check.
5. Which pair for the rectified overlay by default: the pair with the widest angle, or all pairs?

## Part B tried on case 352 (2026-12-08)

`openptv2.rectify` (plane mapping, overlay, offsets along and across the epipolar line; tested on a synthetic rig).
Figures and an interactive depth slider: `outputs/case352_overlay/` (not in git).

- The three cameras sit in one plane (y = 0, at x = -100, 0, 100 mm) and the volume lies close to it: all epipolar
  lines run along image rows, and the lines of two cameras in the third nearly coincide. This is why a third camera
  resolves so little here; a camera out of that plane (part A) would.
- Across the epipolar lines (all 145 frames, ~30 000 matches per pair): median 0.025 px; camera 2 is 0.02 px off
  against cameras 1 and 3, with no pattern across the image. The calibration is at the noise floor, as found before.
- The long tail of the offsets (95 % within 0.22-0.27 px) is mostly real particles with larger blobs (median 24-25
  pixels against 17 in the core; 61 % within 20 um of a true particle against 87 %): overlapping images. This is why a
  band from the median (0.13 px) lost true particles.
- Each particle at its own depth (`rectify.predict`, `rectify.transfer`): the view one expects from "reproject camera 2
  onto camera 1". A pixel sees a whole line of points, so a whole image can only be moved through one assumed depth
  (the plane overlay); matched particles have their own depth, triangulated without the reference camera. On frame
  10072 the predicted camera 1 positions are a median 0.062 px from the blobs, 89 % within 0.3 px; red-only blobs are
  camera 1 particles the matching did not use.

## How the calibration code could use the disparity check (proposals, 2026-12-08)

The viewer's checks are cheap and need no truth. Ways to build them into the calibration, roughly by value:

1. **Numbering repair inside the calibration.** After `sortgrid`, run `rectify.crosscheck` and the known-coordinate check;
   a dot whose blob is not the nearest to where the other cameras put it is renumbered to the nearest blob of dot-like
   size and brightness (or dropped), and the camera is fitted again; repeat until nothing changes. Would have fixed dot
   23 of test_cavity, whose speck won by 0.9 px because the camera was 7.6 px off there.
2. **Blob appearance in `sortgrid`.** Among blobs within the radius, prefer the one whose size and brightness match the
   median dot (the speck had a twelfth of the dot's brightness).
3. **Drop dots that share a blob** (or whose blob is much larger than the median dot) before fitting: their centre
   averages dots at different depths (case 352, middle camera: 10 of 27 dots).
4. **A leave-one-camera-out score as the calibration's acceptance test**, beside the per-camera reprojection RMS: the
   median and largest cross-check miss per camera (the table's columns). A calibration can fit each camera's dots and
   still disagree between cameras; this shows it.
5. **The pattern of the across-epipolar offsets chooses the camera model.** A constant offset needs exterior and
   principal point only; a radial pattern lens terms; a depth-dependent one the window. This could pick the candidate
   models `vsc.select` cross-validates, instead of trying all.
6. **Matching quality per frame from the overlay**: the share of red-only (unmatched) and cyan-only (ghost) blobs, as a
   number to tune detection and the band on.
7. **Image-based refinement (longer term).** Correlate the reference image with the other camera mapped through depth
   planes in sub-volumes (summed over frames), as Wieneke's original volume self-calibration does: disparity without
   any matching, usable at seeding densities where matching is ambiguous.
