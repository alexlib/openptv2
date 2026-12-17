# What Shake-The-Box taught us, checked on nine cases (2026-12-11)

Status: **findings + proposals, for discussion.** Nothing here changes openptv2's main pipeline yet. The measurements
come from the reimplementation on branch `shake_openptv2` (`src/openptv2/stb/`, plan
`docs/plans/2026-12-10-shake-the-box.md`, which holds every table in full) and from `bench/rig_survey.py`, which measures
the same quantities on any openptv2 case without truth. The STB-lite plan, `docs/plans/2026-12-11-stb-lite-plan.md`, now combines the separate STB-lite draft with these
findings (marked [measured] there); section 8 below says what they mean for it.

## 1. The short answer

Shake-The-Box (STB) works by **explaining every bit of light in every camera** with particles: each particle is drawn
as a model spot, all spots are subtracted, and whatever light is left is searched for new particles. That is its
strength (a particle needs no detected blob; touching particles separate; positions come from all pixels) and its
weakness: **light the model cannot explain does not disappear, it becomes new "particles"** - ghosts - and the tests
that remove those ghosts also remove real particles.

On pyOpenLPT's test case (test_STB) the images are drawn exactly the way the model draws, the cameras are exact and look
at each other from about 90 degrees: our STB is better than pyOpenLPT and far better than openptv2's chain (0.02 %
ghosts, 95 % of particles found, trajectories as long as the sequence). On a synthetic twin of our aorta experiment
(real rig, real background, realistic spots, cameras off by 0.1-0.3 px) the same code found fewer particles than
openptv2's chain and its trajectories were half as long. Nothing in STB is wrong for sparse data; what differs is how
well the model explains the light, and how sharply the rig sees depth.

## 2. The cases (`bench/rig_survey.py`, one frame each)

| case | kind | cameras | depth seen worse than sideways | spot width, median (p10-p90), px | peak / detection threshold | projection - blob, median (p90), px |
|---|---|---|---|---|---|---|
| test_STB (pyOpenLPT) | synthetic, exact | 4, ~90 deg apart | 1.4x | 0.88 (0.88-0.89) | 4 | 0.03 (0.17) |
| case 352 | synthetic, exact | 3, 30-60 deg | 3.3x | 0.97 (0.6-1.45) | 70 | 0.02-0.04 (0.15-0.22) |
| aorta twin (Synthetic-CompleteTest) | synthetic, real rig, cameras off 0.12-0.34 px | splitter, 17-25 deg | 6.3x | 0.70 (0.5-1.1) | 21-23 | 0.07-0.25 (0.26-0.35) |
| aorta wp2 | real | splitter | 6.3x | 0.58-0.65 (0.4-0.9) | 21-32 | 0.20-0.23 (0.40-0.48) |
| LV wp4 | real | splitter | 6.0x | 0.57-0.64 (0.4-0.9) | 25-30 | 0.20-0.27 (0.43-0.50) |
| test_cavity | real | 4, two per side (21 deg; opposite sides 155-172 deg) | 6.0x | 0.73-1.08 (0.5-4.0) | 10-23 | 0.66-0.83 (2.6-3.0) |
| allCam (Si Chen 2018) | real | 4, 29-60 deg | 2.6x | 1.38-1.61 (1.2-2.4) | 21-26 | 0.38-0.97 (0.8-2.3) |
| two-rig setup cameras 1-4 | real | 4, 25-47 deg | 2.7x | 0.95-1.29 (0.7-4.0) | 3-4 | 2.6-3.0 (5.3-5.7) |
| two-rig setup cameras 5-8 | real | 4, 32-57 deg | 2.4x | 0.94-1.02 (0.5-4.0) | 7-10 | 2.0-2.6 (8.4-9.1) |

Read: "depth seen worse" is how many times less the images move for 1 mm along the weakest direction than along the
sharpest (medians at the matched points). "Projection - blob" is how far openptv2's triangulated point projects from the
blobs it was matched from: camera consistency plus centroid noise plus wrong matches.

Assumptions this corrected:
- **Weak depth is not a splitter property.** test_cavity (four separate cameras, two on each side) sees depth six times
  worse, like the splitter rigs: its opposite cameras (155-172 degrees) add no depth. two-rig setup and allCam (25-60
  degrees) are moderate, 2.4-2.7x; only test_STB's ring is nearly even.
- **Spot widths vary in every real case**, and most real cases have very wide blobs too (p90 of 2-4 px in high-passed
  test_cavity and two-rig setup images: reflections and background structure, gone after background subtraction).
- **the two-rig setup's matched points disagree with their blobs by 2-3 px** (90th percentile 5-9 px). With matching bands of
  0.05-0.5 mm in its YAMLs this is either a calibration that far off or many wrong matches; either way nothing that
  fits light can work there before it is resolved (section 6).

## 3. Where the leftover light comes from

Take the true particles, shake them into place, subtract their model spots, run the detector on what remains. On the
aorta twin it still finds about 900 blobs per camera (for 1,500 particles). Each fault leaves its own pattern:

- a real spot **wider** than the model leaves a ring; **narrower** leaves a bright core;
- a camera that is **off by a fraction of a pixel** puts the subtracted spot beside the real one: a bright crescent on
  one side, a dark one on the other;
- **background structure** (stent edges, reflections) the high-pass filter turns into blob-like features;
- spots **cut off** too close (the model's radius) leave their tails;
- **undersampled spots** (width about 0.6 px) change shape with their sub-pixel position more than any one Gaussian
  follows.

Measured on the twin (blobs found in what remains, per camera, cameras corrected unless said):

| images fitted | one width per camera | each particle its own width |
|---|---|---|
| high-pass (openptv2 today) | ~715 | ~434 |
| raw minus the static background | ~450 | ~237 |

Spot cut at 2 px instead of 3: ~900. Cameras not corrected: ~960. So: high-pass reshaping x1.6, one width for all
x1.7, the cut x1.25, the camera offsets x1.1 (but they move positions three times more: 0.19 against 0.06 mm).

## 4. Can the leftover be searched for new particles? (truth)

The experiment that decides residual re-detection (the core of STB, and of the STB-lite draft's Phase 2): subtract 80 %
of the true particles (as if they were tracked), keep 20 % hidden, detect in what remains, and count detections on a
hidden particle against false ones. The detection threshold is raised by alpha times the subtracted light, since
leftover from imperfect subtraction grows with the light subtracted.

| case | images | alpha | detections on hidden particles | false: next to a subtracted particle | false: elsewhere | hidden particle images found |
|---|---|---|---|---|---|---|
| test_STB | as given | 0.3 | 9,096 | 367 (all) | | 97.5 % |
| aorta twin | high-pass | 0 | 911 | 2,303 | 832 | 82 % |
| aorta twin | high-pass | 0.3 | 907 | 1,673 | 835 | 82 % |
| aorta twin | background subtracted | 0.3 | 967 | 1,502 | 21 | 87 % |
| aorta twin | + cameras corrected | 0.3 | 970 | 977 | 23 | 88 % |
| aorta twin | + cameras corrected | 1.0 | 935 | 432 | 60 | 85 % |

Where the model matches (test_STB), residual re-detection is nearly perfect. On the twin each fix removes its own share:
**background subtraction removes the false detections away from particles** (835 to 21); the camera correction and the
light-scaled threshold remove those next to particles; what remains (432) is the spot shape and width mismatch.

Across the nine cases (`rig_survey`, leftover blobs within 2 px of a subtracted matched particle, per 100 subtracted,
high-pass -> background subtracted, then alpha 0.3):

| case | high-pass | background subtracted | + alpha 0.3 |
|---|---|---|---|
| test_STB | 4 | 4 | 3 |
| two-rig setup 1-4 / 5-8 | 4-15 / 4-10 | 3-6 / 3-6 | 1-4 / 2-4 (but see section 2: spots 2-3 px off fall outside the 2 px count) |
| allCam | 9-15 | 7-12 | **0.4-3** |
| test_cavity | 24-37 | 10-15 | 8-13 |
| case 352 | 36-42 | (no background) | **9-14** |
| splitter (twin, wp2, LV) | 56-90 | 46-90 | 34-78 |

The light-scaled threshold works wherever spots are well sampled (allCam, case 352); background subtraction is the big
step for test_cavity and two-rig setup; the splitter rigs, with spots of about 0.6 px, stay hard.

## 5. Depth, and why tracks end early on weak-depth rigs

STB re-measures each particle's 3D position from one frame's images. Where the rig sees depth six times worse (splitter
rigs, test_cavity), the depth of a single frame is noisy (on wp2 the shake moves a particle a median 0.085 mm in depth
against 0.015 mm sideways from its prediction). With the truth of the aorta twin: of 3,539 track ends, **63 % were good
tracks** cut by the "moved too far from the prediction" limit (1.5 px measured in mm, the move mostly in depth), 23 %
were predictions 1-3 px off their particle, 0.1 % were swaps to a neighbour.

What was tried:
- **search along each particle's own directions with steps sized by image motion** (kept): fixes a 0.3 mm depth error
  to 0.002 mm where the fixed x/y/z search left 0.21 mm; halved ghosts on the dense cavity bench;
- the limit measured in image pixels (option `move_in_image`): tracks 2-7 times longer, but they carry the depth noise
  (velocity error 28-32 um against 19, openptv2's chain 21);
- the prediction as a prior in the shake, a longer prediction fit, a looser limit in mm, all distances in image pixels:
  each worse on some measure; dropped.

Open: the right answer is probably to estimate depth from the trajectory rather than from each frame (fit the track to
the image points over several frames, as `vsc.trajfit` does for calibration), not to loosen the limit.

## 6. What this means for STB under imperfect calibration and difficult light

A rough rule from the numbers: subtracting a particle leaves a leftover of about `0.6 x (offset / spot width)` of its
brightness per camera, for a camera offset; with peaks 20-30 times the detection threshold (splitter rigs, allCam) an
offset of 0.05 of the spot width already leaves detectable light. So full STB needs:

1. **cameras consistent to a small fraction of the spot width** - for 0.6 px spots that is a few hundredths of a pixel
   (this is why commercial STB always runs volume self-calibration first, to about 0.1 px, and calibrates the spot shape
   over the volume);
2. **a spot model that matches the real spots**: per-particle (or per-region) width, the sensor's sampling, no
   preprocessing that reshapes spots (high-pass), a clean background;
3. **a threshold for the leftover that scales with the light subtracted**, because no model is perfect;
4. **depth from more than one frame** on rigs that see depth weakly.

Where these hold (test_STB) STB is the best tool we have measured. Where they do not, every subtraction step needs a
guard, and a step that only claims existing blobs near predictions (no light model at all) is the robust part of STB to
take.

`bench/rig_survey.py` answers, for a new case, which of these hold: depth sharpness (A), spot widths (B), leftover after
subtraction with and without background and light-scaled threshold (C), camera consistency (D).

## 7. Refraction is not involved

STB projects with openptv2's own camera model (`algorithms/imgcoord.img_coord_batch`, the exact air-glass-water path by
`multimed.multimed_r_nlay_iterative`); matching and triangulation use the same model. Projecting a point and
triangulating its projections back returns it within 0.06 um (median; 0.16 um max; 1e-4 px). That remainder is the
refraction iteration's stopping rule (stop when the ray misses by less than 1 um): run to machine precision the radial
shift changes by 0.004-0.05 um per camera, and the triangulation enlarges it in depth. The lookup-table variant
(`mmlut`, not built in these runs) agrees with the exact path within 0.001 px. All a thousand times below blob-centre
noise (0.1 px).

## 8. What openptv2 should take (not a full STB)

Ordered by how much they help and how little they assume:

1. **A background creator** (section 9). The largest single fix for residual work, and for ordinary detection on
   test_cavity, two-rig setup and the aorta twin (removes the false detections away from particles; blob-width p90 of 2-4 px
   back to 1.2-2).
2. **Track-guided claim of existing blobs** (the STB-lite draft's tier A): predict, take the free blob near the
   projection in each camera, triangulate. No light model, so camera offsets and spot shape do not matter; it is where
   most of STB's gain on sparse data comes from (trajectories through frames where matching failed).
3. **A camera-consistency gate before any light-based step**: `rig_survey` D (or LOCO). two-rig setup (2-3 px) needs its
   calibration or matching band sorted out first; volume self-calibration on clean tracks is the tool
   (`openptv2.vsc`).
4. **Residual re-detection only with** background subtraction, a light-scaled threshold (alpha 0.3-1), and spot widths
   per particle where spots are subtracted; or masking instead of subtracting where the survey shows large leftover
   (splitter rigs). Births from residual must still link to a track to survive.
5. **Peak detection** as a detector option (from S2: on test_STB matching found 90 % instead of 80 %, ghosts 0.2 %
   instead of 2.4 %; to be checked on real noise), **the epipolar search bounded by the volume box** (ring rigs), and the
   **multipeak detector fix** (crash and quadratic cost).
6. **Depth from trajectories** on weak-depth rigs, rather than per frame.

For the STB-lite draft (`2026-12-11-stb-lite-plan.md`) specifically:
- its Phase 0 benchmark should include the aorta twin (`Synthetic-CompleteTest`, truth, real background and rig) and
  `rig_survey` on every case, not only rendered Gaussian scenes - rendered scenes are where everything works;
- Phase 2 (residual) as written subtracts Gaussian spots and runs the standard detection: on the twin that produces
  three false detections per real one. It needs background subtraction, the light-scaled threshold, and should default
  to `mask` where the survey's leftover is high;
- its open decision 3 (measured per-camera spot width vs global) - measured here: widths differ per particle by a
  factor of two (p10-p90) in every real case; one width per camera doubles the leftover.

**Dense seeding.** The gain of STB at density comes from the feedback (tracked particles removed, the rest matched on a
sparser problem), and that gain depends entirely on clean subtraction: on our cavity bench at 0.04 particles per pixel
STB found twice the clean points of the chain once depth was handled. "One more iteration" (STB-lite: track, claim,
subtract/mask, match the residual, relink) is the right shape; its yield on real data will be set by items 1, 3 and 4
above, so they come first.

## 9. Proposal: a background creator (for approval)

openptv2 never removes background; it high-passes each image and can subtract one user-supplied image per camera
(`masking.mask_flag`, `mask_base_name`). The aorta twin's own background is the per-pixel median of 101 real frames;
subtracting it instead of high-passing cut the false detections away from particles from 835 to 21 per frame and the
leftover near particles by a third.

Now written up as its own plan: [Background creator](archive/2026-12-11-background-creator.md). Original sketch:
- per camera (per split view for splitter recordings): per-pixel median (or a low percentile) over N frames spread
  through the run, from the raw images after the splitter and negative steps;
- a running/windowed version for slow lighting changes (choose window by a test of how the background drifts);
- written as images the existing `mask_base_name` subtraction reads, plus a YAML setting to build it;
- a marimo viewer to inspect it (image, median, residual);
- checked on: aorta twin (truth), wp2, test_cavity, two-rig setup (both rigs), allCam - detection counts, blob widths,
  matched points, ghosts with truth, and openptv2's normal tracking, not only STB.

### 9.1 Learned on two-rig setup, both rigs (`bench/background_study.py`, 50 frames of 1901-2400 for the background, 3 test frames)

| | cameras 1-4 | cameras 5-8 |
|---|---|---|
| files | 12-bit data in 16-bit TIFF (values x16); openptv2 reads them as 8-bit (`img_as_ubyte`, / 256): background at grey 19-22 | same |
| frame-to-frame brightness flicker | 0-0.1 % | 0-0.16 % |
| background drift, first vs second half of the run (8-bit grey) | 0.1-0.2 median, 0.6-0.7 p99 | same |
| background structure (8-bit grey p1 / p50 / p99) | 12 / 20 / 49-74 (wire, fittings, gradient) | 11 / 19-22 / 49-68 (cable, power strip, reflections) |
| detection threshold in the YAML | 15 | **3** (blobs up to 5,000 px; band 0.1 mm = 20 px) |
| blobs per camera: high-pass -> median subtracted | 1,040-2,190 -> 580-1,500 (-26 to -45 %) | 3,650-4,790 -> 2,340-3,580 (-30 %) |
| blobs over 50 px: high-pass -> median subtracted | 2-5 % -> 0 | 7-9 % -> 0-0.3 % |
| spot width p90, px | 2.2-3.5 -> 1.4-1.8 | 3.1-4.0 -> 1.8-2.6 |
| matched points (YAML band), four-camera | 196 -> 185 | 2,335 -> 1,751 |
| matched point vs its blobs, median (p90), px | 2.7 (5.0) -> 2.7 (4.9) | 1.9 (8.2) -> 1.4 (5.4) |
| four-camera matches with a tight 2 px band | 10-18 | ~400 |

What this says:
- **The background is static over these 500 frames**: one per-pixel median per camera is enough; no running window
  needed here (check drift again on longer runs).
- **Median subtraction removes what the high-pass keeps**: wires, cables, fittings, reflections become "particles"
  after a high-pass; after subtraction they are gone (crops in `bench/background_study.py --out`).
- **Subtracting in 16 bits instead of 8 changes nothing measurable**; keeping 4x finer grey levels finds 5-17 % more
  faint blobs on cameras 1-4 (threshold 15), and only adds noise on cameras 5-8 (threshold 3).
- **What remains after subtraction is noise over bright background** (camera noise grows with brightness) and faint
  edges. So the background creator should also produce a **per-pixel noise map** (temporal spread), and detection
  should threshold at a multiple of the local noise rather than one grey level.
- **the two-rig setup's camera disagreement is not the background**: with a tight band almost no particle matches in all four
  cameras on cameras 1-4 (10-18 per frame), and a fifth of them on cameras 5-8. The cameras disagree by more than
  2 px; the calibration needs redoing or self-calibration before any light-based step, and the wide YAML bands
  (10-20 px) are hiding it.
- **the two-rig setup's spots are not round Gaussians**: elongated (up to ~7 px), lumpy with two or three lobes, rings
  (out of focus), the brightest saturated at the 12-bit maximum. A one-Gaussian spot model would fit them badly;
  lobed spots can split into two blobs.

Follow-up plan for rigs and calibration (rig planner, routine calibration report, self-calibration, depth from
trajectories, background): `docs/plans/2026-12-11-rig-design-and-calibration.md`.

## 10. Earlier findings kept here for reference (details in the Shake-The-Box plan)

- Of the three Shake-The-Box codes, only pyOpenLPT is MIT; ShakeTheBox-master and OpenLPT_Shake-The-Box are ideas-only.
- pyOpenLPT's cameras are mirror images (fy < 0); test_STB needed a turned world because openptv2 bounds the epipolar
  search by two depth planes, which fails for ring rigs.
- test_STB's images take the brightest spot where particles overlap (pyOpenLPT's model assumes that); real cameras add.
- A spot is the product of a row and a column profile, so fitting needs 2 x 9 exponentials instead of 81: test_STB
  392 s -> 177 s on one core, equal to pyOpenLPT's CPU time; threads over small numpy arrays gave nothing, a compiled
  kernel would.
- IPR's later loops (wider band each time) add almost only ghosts on small-angle rigs (twin: loop 1 988 real / 72
  ghosts; loops 2-4 +107 real / +510 ghosts); a real particle's brightness agrees across cameras (brightest/dimmest 1.4)
  where a ghost's does not (3.3).
- The width fit must measure misfit against the brightest pixel and leave out fits at the width bound, or undersampled
  spots fit "best" as vanishing spikes.
- A pixel-integrated (erf) spot fits rendered images no better than a point-sampled one of slightly larger width.
