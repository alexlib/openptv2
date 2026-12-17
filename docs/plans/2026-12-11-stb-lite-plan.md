# Track-guided improvements (STB-lite): what to build now, what to build later (plan)

Status (2026-12-12): **approved; step 1 built.**
- **Step 1, background:** on branch `feat/background` (pushed, no PR yet): `masking.median_background`, optional,
  default off. Results in that branch's `docs/plans/2026-12-11-background-creator.md` §10–12. Aorta twin: ghosts 7.5
  -> 1.2 %. two-rig setup: the background removes scene, not bubbles; with it the threshold can drop (rig 1–4: 15 -> 4),
  and moving points on long tracks go 38 -> 671 per frame.
- **Steps 2–4:** not started; each gets its own branch from `main`.

Sources:
- The STB-lite draft (untracked in the main checkout).
- The full Shake-The-Box reimplementation on this branch:
  - [the Shake-The-Box plan](2026-12-10-shake-the-box.md);
  - [STB insights](2026-12-11-stb-insights.md), with nine cases.

Related plans:
- [Background creator](archive/2026-12-11-background-creator.md);
- [Better rigs and calibration](2026-12-11-rig-design-and-calibration.md);
- [Parallel stereo matching](2026-12-11-matching-parallelism.md).

## 1. Decision in one paragraph

Shake-The-Box (STB) uses tracks to help find particles. It guesses where each tracked particle is in the next frame,
fits the guess to the pixels, erases known particles from the images, and searches what is left for new ones. On
clean data it is the best tracker we have measured. On realistic data it loses, because light it cannot explain
becomes ghosts.

Everything that helped on our data needs no second pass over the images:
- a clean background;
- cameras that agree;
- search zones that know depth is weaker;
- repairing tracks from the spots already detected.

So we build those four now. They help ordinary openptv2 on every case. The image-based half of STB-lite (fitting
pixels, erasing and searching the residual) waits behind a test it must pass on a real dense case (§4). Full STB stays
on its branch as a research tool (§5).

## 2. The three approaches compared

| | openptv2 today | STB-lite | full STB (branch `shake_openptv2`) |
|---|---|---|---|
| How a frame is solved | from scratch, every frame | as today, then repair rounds that use the tracks | from the tracks' guesses, every frame |
| Images read | once | now: once; later (image half): twice | once, worked on many times |
| Cameras must agree | loosely (wide matching zone) | now: loosely; image half: tightly | tightly |
| Spot shape must be known | no | now: no; image half: yes | yes |
| Clean synthetic test (test_STB) | 1.9 % ghosts, 9,827 clean points/frame, tracks 18 frames | not built | 0.02 % ghosts, 11,861 clean points/frame, tracks 100 frames |
| Realistic aorta twin | found 72 % | not built | found 59 %, tracks half as long |

What carried the measured gains:

| fix | second pass over the images? | measured |
|---|---|---|
| background subtraction instead of high-pass | no | twin: ghosts 7.4 % → 0.7 %, found 70.6 % → 77.4 % |
| cameras calibrated on the particles | no | twin, narrow matching zone (0.25 px): found 41 % → 63 %, ghosts < 0.5 % |
| search limits that know depth is weaker | no | twin: 63 % of track ends were good tracks cut by a limit that was the same in every direction |
| repair from detected spots (tier A) | no | not measured; it is today's corrective pass and unused gap filler, joined and improved |
| erase and search the residual | yes | test_STB: 97.5 % of hidden particles found. Twin: about 3 false per real with today's images; with background and camera fixes, still 34–78 false per 100 erased particles on splitter rigs |
| pixel fitting | yes | works only where the cameras and the spot model are right |

## 3. Now: four steps

The four steps are independent. Each is measured on the same cases with openptv2's ordinary tracking as the
baseline:

| case | what it is |
|---|---|
| aorta twin `Synthetic-CompleteTest` | truth; `bench/stb_score_truth.py` |
| test_STB | truth |
| case 352 | truth |
| wp2 | real, splitter |
| test_cavity | real, opposite cameras, weak depth |
| two-rig setup | real, both rigs |
| allCam | real, legacy reference |

Real cases are scored with `scripts/realism_metrics.py` and track lengths. Every step is opt-in until its
measurements justify a default.

### Step 1. Background creator

Its own plan: [background creator](archive/2026-12-11-background-creator.md).
- **What:** a per-pixel median background per camera, plus a noise map.
- **Also:** it fixes today's broken mask subtraction (dark pixels wrap around to bright).
- **Expected:** the biggest single gain. Ghosts on the twin 7.4 % → 0.7 %; on two-rig setup, the wires, cable and
  reflections are no longer detected as particles.

### Step 2. Calibration on the particles, with a before/after report

Details in the [rig plan](2026-12-11-rig-design-and-calibration.md), Paths 2–3.

**2a. The report: do the cameras agree?** Mostly existing pieces, put into one function and one printout:
- **Per camera:** how far a matched point projects from its own spot (median, p90). This is `bench/rig_survey.py`
  part D.
- **Ray miss distance** (`cross_camera_rcm`).
- **How many particles match in all cameras** at the YAML's matching zone and at a tight zone (2 px). This is
  `bench/background_study.py`.
- **Depth ratio and camera angles.** This is `rig_survey` part A.

**2b. The correction.** Run the existing self-calibration on clean tracks (`vsc`, `trajfit`, `selfcal`), then print
the report again.

The guards we already know:
- a minimum gain and a maximum camera move;
- anchors or known points to hold scale;
- held-out points to check;
- never adopt a correction on its report alone. Self-calibration helped wp1/wp2, hurt lv_multi and can bend the
  volume.

The cost-saving ideas from the STB-lite draft are in the rig plan, Path 3.4.

**Expected:**
- **two-rig setup:** camera agreement goes from 1.4–2.7 px to well under 1 px, and many more particles match at a tight
  zone (today 10–18 per frame on cameras 1–4).
- **The twin:** a narrow zone becomes usable (0.25 px: found 41 % → 63 %).

Narrower zones mean fewer ghosts, and that matters most at dense seeding.

### Step 3. Search limits sized per direction

openptv2's tracker has two limits:
- **a velocity box per world axis** (`dvxmin..dvzmax`), usually set the same on all three axes;
- **one acceleration limit** (`dacc`) on how far a particle may land from its predicted position, the same in every
  direction.

On a rig that sees depth 6× worse than sideways, depth errors look like large jumps, and good tracks are cut.

**3a. Measure first, on today's tracker** (twin, with truth). Why does each true track end early?
- `dacc` exceeded mostly along the viewing direction?
- the velocity box?
- no candidate?

The same breakdown done for full STB found 63 % of ends caused by the uniform limit. We don't know yet whether
openptv2's tracker behaves the same.

**3b. If it does,** make the limits follow the rig. Compute each point's uncertainty along the viewing direction and
across it, from the camera geometry. This is what `stb.shake.search_directions` already computes: how many pixels the
images move per mm in each direction. Then scale `dacc` (and the box) per direction. A simpler first version: one
depth axis for the whole rig, from the readiness report's depth ratio.

**Expected:** longer tracks on splitter rigs and test_cavity.

**The known risk:** loosening depth lets noise in. Full STB's velocity error rose from 19 to 28–32 µm when depth
moves were allowed freely. So measure the velocity and acceleration errors split into sideways and depth, and pair
this step with depth from the trajectory (rig plan, Path 4) if it needs it.

### Step 4. Tier A: repair tracks from spots already detected (no images)

After the normal tracking, one or two rounds of the following. A new module, `src/openptv2/stb_lite.py`, works on the
run store only.

1. **Anchors:** tracks at least 8 frames long, smooth, without a kink.
2. **Guess the missing points:** inside gaps (up to 3 frames) and beyond the ends (up to 3 frames), with an
   uncertainty that is larger in depth.
   - One function joins the two existing guessers: the local polynomial of `blob_model` and the gap filler of
     `merge_post.fill_gaps`, which is unused today.
   - The uncertainty grows with distance from the last known point, and has a floor from the frame's camera
     disagreement.
3. **Claim spots:** in each camera, take the nearest unused detected spot inside the guess's uncertainty (projected
   into that camera). Accept with 3 cameras, or with 2 if the ray miss and the distance from the guess are both within the guess's uncertainty. Triangulate.
   - This generalises today's corrective pass (`track_assisted`) from end-by-end sweeps to all frames at once.
4. **Write the points**, linked to their track, with a note of where they came from (gap fill, end extension).
5. **Relink** with the configured tracker, and join broken pieces (`reconnect_pieces`, `trajectory_stitch`).

The guess is only a place to look, never a measurement: a track must not confirm itself.

Settings (`track:`):
- `stb_lite_rounds` (0 = off, identical to today);
- `stb_lite_anchor_min_len` 8;
- `stb_lite_max_gap` 3;
- `stb_lite_extend_max` 3;
- `stb_lite_min_cams` 2 (decided; 2-camera points need the extra checks).

**Tests:**
- gap and end recovery on `test_tracking_synthetic_dense`;
- the same result serial and parallel;
- the existing `test_track_assisted*` stay green;
- nothing changes with rounds = 0.

**Expected:** fewer broken tracks and filled gaps, at no extra image cost.

**Order:** 1 → 2 → 3 → 4. The background makes the detections cleaner for everything after it. Calibration makes the
spots agree. Step 3 then measures the tracker on clean input. Tier A uses all of it.

## 4. Later: the image half, only behind a test

What it would add:
- **Pixel fitting:** recover a guessed particle with no detected spot, or one merged with a neighbour.
- **Residual search:** erase every known particle from the images, then detect and match what is left.

These are the steps that need the images a second time.

**The test that must pass before any of it is built:**
1. **A real case with dense seeding passes the readiness report** (Step 2a):
   - after Step 2, its cameras agree to about a tenth of a spot width;
   - and the light left after erasing matched particles is low (`rig_survey` part C).

   None of our real cases passes today.
2. **On that case, measure with the branch's existing code** (`stb.ipr` for the residual search, `stb.shake` for
   pixel fitting) on top of Steps 1–4. This needs no new product code.
3. **Build only if it beats Steps 1–4 by a clear margin.** Decided (user, 2026-12-11):
   - at least 5 more of every 100 particles found on the twin (truth), or 20 % more clean points per frame on the real case (points on tracks of reasonable length);
   - at equal or fewer ghosts;
   - on that case and on the twin.

**What we already know it will need,** so the measurements are not repeated:
- **Background-subtracted images.** On high-passed ones, the residual search mostly finds the scene: 835 false blobs
  per frame on the twin, against 21.
- **A residual threshold raised in proportion to the light erased.** Imperfect erasing leaves light next to each
  particle.
- **Each particle's own spot width,** or a shape per part of the volume. One width per camera doubled the leftover
  light. Measured widths differ about 2× between particles. Irregular spots (two-rig setup) need a measured shape, not a
  Gaussian.
- **One matching pass with the normal zone, not widening loops.** On the twin, loops 2–4 added 107 real particles and
  510 ghosts.
- **A new particle must be about equally bright in all its cameras.** Brightest/dimmest is at most 2: real particles
  have a median of 1.4, ghosts 3.3.
- **Erasing by masking instead of subtracting** where leftover light stays high.
- **Fit pixels only where centroids fail:** overlapping spots, missing spots, cameras that disagree. For a clean
  isolated particle, the centroid gives the same answer.
- **The guess is never a measurement.** Using it as a prior in the fit did not help.

The design details for this half (window fitting with a frozen spot shape, the 3D shake, the pixel-locking check) are
in this file's history: commit `c3f4d69a`, §5.4–5.7.

## 5. Full STB: stays on its branch

`src/openptv2/stb/` on `shake_openptv2` is not merged.

**What it is for:**
- a reference for what is possible on clean data (test_STB);
- a research tool: the truth scorer, the rig survey, the background study;
- the source of the code the image half would reuse, if §4's test is ever passed.

**Pieces that may go to main on their own** (decide each separately):
- `rig_survey` as the readiness report (Step 2a);
- the peak detector as a detection option (test_STB matching: found 80 % → 90 %, ghosts 2.4 % → 0.2 %);
- the epipolar search bounded by the volume box;
- the multipeak detector fix.

## 6. Decisions

Decided (user, 2026-12-11):
1. **Order:** Step 1 → 2 → 3 → 4.
2. **Two cameras are allowed** for tier A. A 2-camera point must pass the extra checks: the ray miss and the distance
   from the guess, both within the guess's uncertainty. `stb_lite_min_cams` defaults to 2.
3. **Each step is built on its own branch from `main`.**
4. **A clear margin for §4:** at least 5 more of every 100 particles found on the twin, or 20 % more clean points per frame on the real case, with no more ghosts.


## 7. What changed from the earlier versions

- **The draft and the merged plan** (commit `c3f4d69a`) built the whole of STB-lite, with the image steps in Phases
  2–3.
- **This version builds only what needs no second image pass,** and gates the rest behind a test on a real dense case.
  The reason: every gain measured on our data came from the four steps above, while the image steps made ghosts on
  realistic data.
- **Step 3 is new** as a separate step. The draft hid it inside the predictor; the measurements show it matters for
  ordinary tracking too.
- **Stays as before:**
  - the parallel-matching study (its own plan);
  - the self-calibration cost ideas (rig plan, Path 3.4).
