---
name: openptv-multiplane-calibrate
description: >-
  Calibrate an openptv2 multi-camera rig from a PLANAR plate (coded dots, black
  on white or white on black; a chessboard needs its own detector) held at many
  UNKNOWN positions and orientations — the OpenCV / Zhang free-pose style, as on
  a two-rig setup — producing .ori files that pass a real epipolar test, with
  no GUI, no manual orientation clicking, no sortgrid. NOT the regular openptv2
  multi-plane calibration (GUI multi_planes / Combine_Flag), where the plate is
  moved by KNOWN translations so every plane's points have known x,y,z and the
  planes are stacked into one virtual 3D target body; use the GUI for that.
  Use when a user has folders of calibration images of a hand-held or otherwise
  freely placed plate (one folder per camera, synchronised frame numbers), wants
  new .ori files, or has a
  calibration whose per-camera reprojection RMS looks fine but whose epipolar
  lines miss the corresponding points. Covers the parameters the user must
  supply, how the world origin is pinned to one physical dot, why focal length
  cannot be fitted from a single plane, why single-plane distortion is
  poisonous, and the two acceptance gates. Triggers: "multi-plane calibration",
  "calibrate from the dots plate", "epipolar lines do not cross", "OpenCV-style
  calibration for openptv2", "calibrate cameras 5-8", "my .ori looks fine but
  triangulation is wrong".
---

# Free-pose planar-plate calibration for openptv2

## Which "multi-plane" calibration this is

"Multi-plane" means two different things in openptv2. Settle which one the user
has before doing anything:

| | regular openptv2 multi-plane | **this skill: free-pose planar plate** |
|---|---|---|
| plate positions | moved by **known** translations (typically in z, on a traverse) | hand-held or placed freely: **unknown** position and orientation per frame |
| known 3D coordinates | every point of every plane: x, y from the plate, z from the traverse | only the in-plane grid (x, y on the plate); the plate pose is solved |
| how the planes are used | stacked into one virtual 3D target body, one `full_calibration` per camera | each frame is a separate plate pose, solved jointly with the cameras (OpenCV / Zhang style) |
| where in openptv2 | GUI calibration with `multi_planes` (`n_planes`, `plane_name`) and `examine.Combine_Flag`: per plane `<plane><cam>.tif.fix` (known) + `.tif.crd` (detected), combined in `gui/optimize_calibration.py` | `openptv2.plate_multiplane`, `openptv2.plate_bundle`, `scripts/plate_rigs/` |
| target | any target with known 3D points | planar: coded dot plate (black on white or white on black, `dark_dots`); a chessboard works in the solver but needs its own corner detector (e.g. OpenCV `findChessboardCorners`) feeding `(id, pixel)` per view — not in openptv2 |

If the plate positions are known (a traverse, a micrometer stage, spacers), use
the regular GUI multi-plane path: it is simpler and needs none of the depth
reasoning below. Use this skill only when the positions are unknown.

Worked reference implementation: `docs/plate-calibration-worked-example.md` and
`scripts/plate_rigs/`. That is a real dataset (a two-rig setup, 4 cameras, 6×7
coded plate, 48 hand-held frames) calibrated to 0.11–0.30 px median epipolar
error. Read it for the numbers; this file is the procedure.

The dataset-independent steps are library functions in
`openptv2.plate_multiplane` (plate model, detection + labelling, the shared-`cc`
fit, the pinhole refit, the bundle's view gates, and every check), with the
solver in `openptv2.plate_bundle`. The `scripts/plate_rigs/` files are thin drivers
around them: copy one and change its configuration for a new rig rather than
re-deriving the steps.

## When this applies

- One image folder per camera, frames synchronised by filename prefix.
- A rigid plate with a regular dot grid, held at **many unknown depths**.
- Three coded dots forming an L, so every dot's identity is recoverable from the
  image alone. Without the code you need the uncoded path (adjacency BFS +
  RANSAC affine, `plate_labeler.label_uncoded_grid`) and an origin hint.

Because the L code gives point identity for free, **the two GUI steps are not
needed**: no manual-orientation clicking (PnP is direct) and no `sortgrid`
(identities are already known — `_refine_and_select(presorted=True)`).

## What the user MUST provide

Ask for all of these before starting. Missing any one of them makes the result
silently wrong rather than obviously wrong.

**Sensor**

| parameter | why it matters |
|---|---|
| `imx`, `imy` [px] | image size |
| `pix_x`, `pix_y` [mm/px] | sets the scale of `cc`; `cc = fx · pix_x` |
| nominal focal length [mm] | **only a bracket for the sweep**, not the answer. Sweep ±25 % around it. |

**Plate**

| parameter | why it matters |
|---|---|
| `nx`, `ny` | grid size. If both are even, or the grid is square, a 180° relabelling maps it onto itself — check for that failure explicitly. |
| `pitch_x`, `pitch_y` [mm] | absolute scale of the whole reconstruction. Measure it; do not trust the drawing. |
| L-code geometry | which coded dot is the corner, which partner is at 1·pitch (+Y) and which at 2·pitch (+X) |
| **datum grid index** `(ix, iy)` of the L corner | the world origin. See below. |

**Frame convention** — state all three axes and the handedness explicitly, and
draw it before fitting anything (`scripts/plate_rigs/draw_rig_global.py`). Getting
this wrong is not detectable from residuals. For the two-rig setup: `+X` left→right,
`+Y` bottom→top, `+Z` object→camera, right-handed.

**Lab-frame offset** — where the datum dot sits in the user's lab/rig frame, so
results can be related to the facility (`barrel_from_plate(P) = P + offset`).

**Observation volume** `X_lay`, `Zmin_lay`, `Zmax_lay` — see the epipolar
section; this is a *display and search* parameter, not a calibration one, but it
is the single most common cause of "the epipolar lines are wrong".

**Detection thresholds** — `gvthres`, `sumg_min`, `nnmin/nnmax` for the plate
dots (separate from the tracer `targ_rec` block — plate dots are much larger),
plus `coded_thr` for the bright-centre test. Tune on one frame with
`--save-debug` before running all of them.

**Rig seed** — approximate camera positions and look-at directions. Note this is
**not** needed by the fit; PnP converges from nothing. It is needed to *check*
the answer: compare the fitted positions against the nominal mounts and against
pairwise camera distances, which are frame-invariant.

## Procedure

### 1. Pin the origin to a physical dot

Do not use the plate centre. Use the **coded L-corner dot on the reference
frame** — a specific piece of plastic the user can point at. Everything (other
planes, other camera groups, the lab frame) is then related to a thing that
exists.

The labeller places the L corner at its own grid origin; shift the reference
coordinates by the datum index so that dot becomes `(0,0,0)`:

```python
ref_pts[:, 0] -= DATUM_IX * pitch_x
ref_pts[:, 1] -= DATUM_IY * pitch_y
```

Verify the datum index from the data, do not assume it. Print the grid indices
of the three coded dots and overlay them on the image. Point id convention:
`id = iy·nx + ix + 1`, written to `cal/calibration_block.txt`.

### 2. Cache detections for every frame

Detect + label once, store `(ids, pixels)` per camera per frame. Everything
downstream is then seconds instead of minutes, which matters because you will
sweep `cc`. → `detect_coded_plate` + `label_plate_view`, cached with
`save_plate_views` (driver: `detect_plate_frames.py`)

**Refine the centroids before anything else uses them.** The plate detector
high-passes the inverted image with a kernel about one dot wide; next to the
plate border the dark scene beyond it is bright in that image, so edge dots are
pulled toward the plate centre (two-rig setup: 2.6 mm / 1.85 mm on the plate, up to
8 px in close views — identical in every camera, independent of image position).
The bundle cannot absorb that except by stretching the plate interior, so the
calibrated world comes out ~0.45 % too large.
`plate_multiplane.refine_dot_centroids` re-measures each labelled dot in the raw
image (local threshold, blob confined to 1.25 dot radii, darkness-weighted,
coded dots as filled rings); `detect_plate_frames.py` does it by default. On
Two-rig setup: every dot within 0.2 mm of the 120 mm grid, bundle RMS 0.44 → 0.14 px,
held-out ray miss 0.30 → 0.15 mm. The check that exposes the bias: express the
bundle residuals on the plate (mm) and average per dot id — a plate-fixed
pattern is detection, an image-fixed one is the camera model.

### 3. Fit ONE shared focal length from multi-plane consistency

**This is the step that makes or breaks the calibration.**

`cc` is *exactly degenerate* on a single plane: re-fit the pose at a different
`cc` and you get a self-similar reconstruction with identical residuals and
identical recovered pitch. Any "fit" of `cc` from one plane is fitting noise.

The observable that does determine it: fit each camera's pose on the reference
frame, then for every other frame ask each camera **separately** where the plate
is. Right `cc` → the four answers coincide. Wrong `cc` → each camera's world
frame sits at the wrong distance and the answers spread apart, worse the further
the plate is from the reference plane. Minimise the median spread.
→ `fit_shared_cc` (driver: `fit_plate_cc.py`)

Use **one shared `cc`** when the cameras have the same lens — it is far better
conditioned than four independent ones. Expect a clean single minimum; a flat
curve means the frames do not span enough depth.

### 4. Write the .ori as a pure pinhole

Zero distortion, principal point at the sensor centre, the fitted `cc`, pose
from the reference frame via `solvePnP` + `solvePnPRefineLM`, converted with
`calibration_import.calibration_from_opencv`. → `pnp_pose` + `pinhole_calibration`
(driver: `refit_plate_pinhole.py`)

**Do not fit distortion from a single plane.** `k1,k2,k3` trade against pose
there, and the solver returns a polynomial that fits those points and diverges
elsewhere. The diagnostic signature is unmistakable: **the projection of a
straight 3D ray doubles back inside the sensor**, which is geometrically
impossible for a pinhole. On the two-rig setup this made cameras 2 and 4 miss by up to
13 px while their own reprojection RMS sat at 0.5 px.

Before adding any distortion term, prove it is needed:

1. Decompose the residuals into radial and tangential. Distortion is purely
   radial and grows with radius. If the radial component is no larger than the
   tangential and is flat in radius, there is nothing to fit.
2. Check whether `k1` reduces the step-3 spread. On the two-rig setup the optimum was
   `k1 = −0.02` for a 4 % improvement, within noise, while making reprojection
   RMS worse — so no distortion term was used.
3. Note the radius the plate actually covers. On the two-rig setup it never exceeded
   r ≈ 1000 px of a 1638 px half-diagonal, so the sensor corners were untested.
   If particles will be imaged there, capture plate frames that reach the
   corners rather than extrapolating a polynomial into them.

### 5. Gate on two checks — never on reprojection RMS

Per-camera reprojection RMS is **blind** to the errors that matter here. It
stayed at 0.5 px through every wrong intermediate result.

**Gate A — triangulate the plate** (`triangulate_plate` + `plate_frame_metrics`;
driver `check_plate_triangulation.py`). Expect:
plane normal along the plate normal, planarity residual RMS well under 1 mm,
recovered pitch within a few tenths of a percent, and — the strong one —
**absolute** positions against the known block coordinates with **no alignment
applied**. Two-rig setup: normal `(0,0,1)`, planarity 0.31 mm, pitch +0.68 % X /
+0.10 % Y, absolute error 1.09 mm median.

**Gate B — epipolar geometry** (`epipolar_curve_misses`; driver `check_epipolar.py`).
For every *ordered* pair,
trace each dot's ray from A, project it densely into B, and measure the closest
approach to the same dot as B detected it. Sample densely and keep only samples
landing on the sensor — do **not** approximate the curve by the chord between
two far endpoints, which is what produced a spurious 289 px reading during the
two-rig setup work. Also assert the projected ray is monotone (straight) inside the
sensor. Two-rig setup final: 0.11–0.30 px median, 0.93 px worst, straight for all
points of all 12 pairs.

**Gate C — the whole dataset, and the thing planarity hides**
(`plate_frame_metrics` per frame; driver `plot_frame_triangulation.py`). Apply the
finished model to every frame,
fitting nothing, and read three numbers per frame:

| number | measures | a bad value means |
|---|---|---|
| deviation from the rigid grid (Kabsch-fit the ideal pattern onto the triangulated dots) | did the pattern come back as the pattern | the **labeller** mis-assigned dots |
| ray-convergence miss (RCM) — closest approach of the sight lines of one dot | do the rays actually meet | uses **no** plate model, so the grid cannot fool it: a bad RCM with a good grid is a **calibration** error |
| planarity RMS | is the plate flat | little — a systematic model error distorts a plane consistently and still looks flat |

**Planarity alone will mislead you.** On the two-rig setup, frame `00000030` has a
textbook grid (1.7 mm median deviation), 0.90 mm planarity and the right pitch —
and a 10.6 mm RCM at 2131 mm from the anchor plane. Nothing is mislabelled; the
rays genuinely do not meet.

Because the extrinsics are solved on one reference frame, the model is exact on
that plane by construction and the error grows linearly away from it. Two-rig setup
measured **RCM ≈ 0.58 % of the distance from the anchor plane**, consistent
across 19 clean frames. Expect the same shape on any rig calibrated this way,
and quote it as the accuracy floor of the volume.

If that floor is too high, the first fix is **not** distortion and **not** `cc`
(both were swept against RCM on the *anchored* fit and neither collapses it;
refitting per-camera intrinsics there even improved reprojection RMS while
making RCM worse). The first fix is to stop anchoring to one plane — then, inside
the joint bundle, the interior is worth fitting (next section).

### The joint bundle — `openptv2.plate_bundle`

`bundle_plate_poses` solves every camera pose together with one rigid plate pose
per frame. Keep `cc` and the distortion fixed (they are not what is wrong), and
**hold the reference frame's plate pose at identity**. That last point is the
gauge, and it matters twice: the world stays pinned to the physical dot that
defines it, so the calibration block, the datum record and any manual check of
that frame stay valid; and with the gauge fixed there is no free similarity, so
scale cannot drift even though `cc` is not being fitted.

Gate the views *before* the bundle, not during it. A robust loss plus residual
trimming still lets a bad view drag the early iterations — that is what sinks
naive attempts. Three gates, each seeing what the previous cannot:

1. per-camera PnP residual — uses no cross-camera information, so it is a pure
   labelling test for one view;
2. a known plate orientation, if you have one — a grossly mislabelled view
   yields a plate pose tens of degrees off while still fitting its own points.
   A plate held vertical is also never upside down, so the gate rejects a pose
   whose plate +Y points down. That is how it catches a grid numbered from the
   wrong corner (a 180° relabelling), which fits perfectly and is still exactly
   vertical;
3. per-dot cross-camera agreement (`plate_bundle.agreeing_views`) — **per dot,
   not per plate centre**: a scramble can leave the centroid roughly in place
   while the pattern around it is wrong. This is what catches a one-pitch
   shift, which fits perfectly per view and leaves the plate upright.

`plate_multiplane.prepare_bundle` runs the three gates and builds the
observations and the initial poses.

Then trim on the bundle's own residuals. Resist tightening the gates to chase
reprojection RMS: on the two-rig setup every tightening improved RMS while making
planarity worse, because it starved the fit.

Two-rig setup result: RCM went from 0.58 % of distance to **0.126 %** — 18 mm down to
under 5 mm at 3-5 m — planarity at 3-5 m from 3.19 to 1.50 mm, recovered pitch
from +0.75 % to +0.13 %. The price is the reference frame, whose epipolar error
rises from 0.11-0.30 px to 0.7-1.9 px. **That trade is the point:** the anchored
fit was not more accurate, it was concentrating all of its accuracy on one plane.

### Fitting the camera interior inside the bundle

Once the bundle couples all plate poses, the interior is determined:
`bundle_plate_poses(..., sensor=Sensor(imx, imy, pix), free_intrinsics=(...))`
fits per-camera `cc`, principal point and Brown distortion **in openptv's own
model**, so the result writes to `.ori`/`.addpar` exactly
(`plate_multiplane.calibration_from_intrinsics`; driver flag
`bundle_plate_poses.py --intrinsics cc,xh,yh,k1,k2,p1,p2`).

The signal that it is needed: single plate views fit their own PnP pose far
better than the rig fits all of them (two-rig setup: 0.40 px vs 1.0 px with 12-19 % of
dots trimmed), and the bundle residual has a radial pattern with image radius.

Judge it **only on plates the fit never saw** (k-fold by frame, plus the most
outlying plates held out). Two-rig setup, ray miss on held-out plates, rig 1-4 / 5-8:

| interior | CV | outlying plates |
|---|---|---|
| pinhole, shared `cc` fixed | 4.3 / 3.0 mm | 7.5 / 5.0 mm |
| + `cc, xh, yh, k1, k2` | 0.50 / 0.27 | 1.35 / 0.30 |
| + `p1, p2` | **0.33 / 0.29** | **0.47 / 0.45** |

The bundle residual then reaches the single-view noise floor (0.43-0.45 px), 99 %
of dots are kept, every plate comes back at nominal size within 0.07 % (the
pinhole let it wander by ~0.9 %), and all 48-49 frames pass the RCM < 1 mm gate
instead of 1-3. The shared `cc` from the multi-plane spread fit was ~2 % low
(8.59 vs 8.71-8.80 mm per camera): that fit could only move `cc`.

Bubble tracers are a weak judge here: their ray miss (5-7 mm) is dominated by
bubble size and wrong matches. Re-matched with each calibration, V4 found 2-4 %
more 4-camera bubbles than the delivered (bubble-self-calibrated) one with a
similar median miss. Never compare calibrations on matches found with one of
them — that test always favours the one that found the matches.

### Using a known plate orientation

If the plate is held vertical (or any known orientation), measure the departure
before imposing anything — on the two-rig setup the normal was within 0.83° of horizontal
and the plate's up within 1.23° of world +Y, with the yaw spanning ±30°. Then
use it as a **soft** penalty on the off-yaw rotation components, never a hard
constraint: a hand-held plate really is a degree off, and forcing that to zero
biases a 720 mm plate's corners by ~15 mm.

Be honest about what it buys. On the two-rig setup the penalty changed nothing measurable
(RCM 2.67 vs 2.71 mm without it) because 44 frames already pinned the poses. Its
real value was elsewhere: as the *outlier gate* above, and as the thing that let
the detector fix its own labelling (see the failure modes below). Keep it for a
sparse dataset, and say plainly that it is inert on a rich one.

## The observation volume and the epipolar display

`algorithms/epi.py:epi_mm` does not compute a line. It computes two *endpoints*,
walking the ray to `Z = Zmin_lay` and `Z = Zmax_lay`, interpolated in X across
`X_lay`. Therefore:

- Changing the box makes the drawn segment appear to move. It has not — you are
  seeing a different piece of the same, unchanged line.
- **`Zmax` must stay well below the nearest camera.** Past the camera plane the
  endpoint projects to absurd coordinates and throws the segment across the
  image. The two-rig setup's cameras sit at Z ≈ 3000; a `±4000` box was broken, `±2500`
  gave a 49 911 px segment, `±1500` was correct.
- If lines look "too short", widen `Zmin/Zmax` — but never past the cameras.
- Keep both layer values of each bound equal so the X interpolation is constant.

Three distinct effects hide behind "the box moved my epipolar line", and only
one is a bug:

1. **Truncation** — the segment covers only the Z range you asked for. Expected.
2. **Chord error** — the GUI draws the straight chord between the two endpoints,
   which equals the true curve only for a pinhole. A non-zero `.addpar` bends
   the curve, worst in the *middle* of a long segment because the endpoints get
   dragged to the image periphery. **This is why shrinking the box can appear to
   fix a calibration** — it hides bad distortion instead of fixing it. With zero
   `.addpar` the miss is box-independent to numerical precision (two-rig setup: 0.08
   px at every box from ±500 to ±3000 mm).
3. **Horizon flip** — past the plane through the second camera's projection
   centre the depth changes sign, the endpoint lands on the far side of the
   sensor and the chord is thrown across the image. Solve for it in closed form
   (depth along the ray is affine in Z) rather than guessing: the two-rig setup's binding
   pair horizons at Z = 3479 mm, so Zmax ≤ ~2780 mm with a 20 % margin, and the
   ±4000 box that started the whole investigation was past it for six of twelve
   pairs. → `epipolar_horizon_z` (driver: `check_epipolar_volume.py`)

Note this is a *configuration* limit, not a library bug: `epi_mm` reproduces the
C original, whose parity tests deliberately place cameras inside the volume.
Clamping inside `epi_mm` was tried on openptv2 and backed out for that reason.

## Failure modes, and how to tell them apart

**Labelling error vs calibration error.** Fit the rigid plate to each camera's
own labelled points with PnP. That uses no cross-camera information, so a bad
fit means bad labelling. Admit a frame to the fit only when all cameras clear
the gate.

That test is necessary but not sufficient: the labelling failures that matter
are **wrong yet internally self-consistent**, and those fit their own points to
a sub-pixel residual. Three of them cost the two-rig setup run half its data, and all
three are avoidable by construction:

1. **Never let the labeller anchor the grid on what it happened to detect.** If
   it shifts indices so the smallest detected one becomes 0, any view missing
   the first column or row relabels the entire plate one step off. Pass the
   coded corner's grid index (`corner_index=` in `label_coded_6x7`) — you have
   to record the datum anyway.
2. **Settle the coded L with the calibration, not the geometry.** Three dots at
   a 1:2 right angle have a second, spurious solution — taking the `1·pitch` dot
   as the corner gives a near-1:2 ratio and a near-right angle too — and
   perspective lets it win, rotating the whole grid 90°. If the plate's
   orientation is known (held vertical, say), project that axis into the image
   with `plate_labeler.image_up_direction` and pass it as `up_hint`. Require
   real agreement, not just the same half-plane: a 90° error sits exactly on
   that boundary.
3. **Never fall back from the coded labeller to the uncoded one.** The uncoded
   path has no origin and no orientation anchor, so it returns a confidently
   labelled grid that can be rotated and offset arbitrarily. If the coded
   detection does not find exactly the expected number of coded dots, that is a
   detection failure — raise. And rather than fixing one `coded_thr`, search for
   the threshold that finds the right number; the count is known a priori.

Together these took the two-rig setup from 20/48 to 48/48 frames reconstructing
correctly. The general rule: **any labelling decision the image alone cannot
settle must be settled from outside the image — the recorded datum, or the
calibration — and where neither can, fail loudly.**

**180° relabelling.** A grid that maps onto itself under 180° (`id → nx·ny+1−id`
for the row-major convention) lets one camera label the plate the opposite way
round while still fitting its own points perfectly. Detect by computing the
plate pose implied by each camera separately and checking they agree; try both
labellings and keep the consistent one. Checked for on the two-rig setup — it did not
occur there, but it is invisible to every per-camera metric.

**Wrong handedness in a plot.** Mapping world `(X,Y,Z)` onto matplotlib
`(x,z,y)` swaps two axes and renders a left-handed frame. Reverse one axis limit
(`xlim=(R,-R)`) to fix the view without touching data or ticks.

## Second camera group (e.g. cameras 5–8 opposite)

Cameras on the far side see the **back** face of the plate, so the grid is
mirrored: `+X` of the printed pattern runs right→left in those images. Flip the
axis in the labeller or remap `ix → nx−1−ix`, and **confirm the L code resolves
to the same physical dot** as the first group's datum — otherwise the two halves
do not share a world.

If any frame is seen by all cameras of both groups, use it as the common
reference and everything lands in one frame directly. Otherwise calibrate each
group in its own frame and tie them with a Kabsch fit on shared plate points
(`calibration_import.similarity_from_correspondences`), rotating cameras, never
points: `dm_new = A·dm_old`, `C_new = A·C_old + b`.
