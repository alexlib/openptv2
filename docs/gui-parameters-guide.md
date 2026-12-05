# Choosing the parameters in the GUI

Most fields can stay as they are. This page says which ones you must set, which method to pick,
and which extra options are worth switching on for your data. Rest the mouse on any field in
the GUI to see what it does, its default and its YAML key; every field is also listed in the
[GUI parameter reference](gui-parameter-reference.md) with the same text.

The numbers quoted here come from the benchmark and the real recordings in
[Particle trackers](trackers.md) and the [tracking parameters guide](tracking_parameters_guide.md).

## The order of work

1. **Main parameters → General**: number of cameras, calibration files, refractive indices.
   Splitter cameras: tick *Split images into 4?* (see [Splitter cameras](#splitter-cameras)).
2. **Main parameters → Particle recognition**: grey thresholds and particle size, checked on the
   images (*Detection* shows what is found). This decides more than any tracking option.
3. **Main parameters → Observation Volume and Criteria**: the depth range of the lit volume and
   the epipolar band.
4. **Main parameters → Sequence**: the method (usually *Standard*) and a short frame range first.
   Run *Sequence*.
5. **Tracking parameters → Suggest from my data**: it measures the points of step 4 and picks the
   tracker and the overlapping-particle options for you, with the reasons.
6. Set the **search box** (how far a particle moves per frame), run *Tracking*, look at the
   trajectories, then process the whole recording.

## Main parameters

![Main parameters, General](images/gui/main_general.png)

![Main parameters, Particle recognition](images/gui/main_particle_recognition.png)

Set the grey threshold of each camera just above the background noise, and the smallest and
largest particle size so that noise specks and reflections are dropped. *High pass filter* is on
for most images; *Negative images* for dark particles on a bright background.

![Main parameters, Observation Volume](images/gui/main_volume.png)

The volume is where matching looks for particles along each epipolar line: cover the lit volume
with a small margin. Too large: more ghost points and slower; too small: particles near the edges
are lost.

![Main parameters, Criteria for correspondences](images/gui/main_criteria.png)

The epipolar band (*eps0*) is the one to check here: a few times the calibration's reprojection
error. The size and brightness ratios near 0 accept any candidate; raise them only if particle
images are alike in all cameras and you see ghosts. *Shared-blob second pass* and *Light check*
are for overlapping particles (see [below](#overlapping-particles-merged-blobs)).

## The sequence method

![Main parameters, Sequence, Standard](images/gui/main_sequence_standard.png)

| Your images | Method |
|---|---|
| Tracer particles, bright on dark (most experiments), including splitter cameras | **Standard** |
| Faint bubbles or glare points (helium-filled soap bubbles at large distance) | **Bubbles** |
| A moving object or wall you want masked out | **Contour mask**, or **Remove background (rembg)** (needs `openptv2[rembg]`) |

A method with options of its own shows them under the description. Bubbles:

![Main parameters, Sequence, Bubbles](images/gui/main_sequence_bubble.png)

## The tracker

| Your data | Tracker | Why (measured) |
|---|---|---|
| Real or noisy data, any density | **Two-phase** (default) | the most accurate (velocity error 1.3 to 7 times lower than the others) and the fastest |
| Exact data: a simulation, no noise, no overlapping particles | **Fast 3D** | keeps every point (yield 0.995); two-phase's ghost rules drop 3 to 6 % of them |
| You must reproduce a result of the old OpenPTV | **Trackcorr** | the legacy algorithm; slower and less accurate on noisy data |

*Suggest from my data* makes this choice from your points (it tells exact from noisy data by the
noise of the tracks against their step):

![Tracking parameters after Suggest from my data](images/gui/tracking_suggest.png)

### What else to set for each tracker

The search box is shared, but the trackers use different parts of it. The dialog says which,
under the box.

| | Two-phase | Fast 3D | Trackcorr |
|---|---|---|---|
| x/y/z min and max | only the largest one, as the search radius | yes | yes |
| Largest turn, largest velocity change | not used | only with *Limit by largest turn and velocity change* | yes |
| Direction | *Forward + backward* (better tracks) | either | either |
| Its own options | defaults are right for most data; see below for overlapping particles | *Post-process* on; *Corrective passes* 1 for longer tracks | *Post-process* on; *Corrective passes* 1 for longer tracks |

**The search box.** About 3 times the typical step of a particle per frame, or the largest real
step (*Suggest from my data* prints the typical step). Too small loses fast particles; too large
gives more candidates and, in dense data, more wrong links.

**Two-phase**:

![Tracking parameters, Two-phase, Linking](images/gui/tracking_two_phase.png)

- *Image cost weight*: keep 1 with a good calibration, lower it (0 to 0.5) with a poor one.
- *Largest gap*: 2 bridges one missing frame; 3 when particles often drop out for a frame or two.

**Fast 3D**:

![Tracking parameters, Fast 3D](images/gui/tracking_fast_3d.png)

- *Limit by largest turn and velocity change*: off by default. If you switch it on, take the
  velocity change loose, from a first run: a tight one loses true links (link recall 0.887 at
  0.4 mm/frame on the benchmark, 0.999 at 6).
- *Epipolar penalty*: its measured effect is tiny; keep 0.

![Tracking parameters, Fast 3D, Corrective pass](images/gui/tracking_fast_3d_corrective.png)

- *Corrective passes* (Fast 3D and Trackcorr): after tracking, each track end is predicted into
  the next frame and unused detections there are matched again. Longer tracks; 1 pass is usually
  enough.

**Trackcorr**:

![Tracking parameters, Trackcorr](images/gui/tracking_trackcorr.png)

Set the largest turn and velocity change too; it uses all eight limits.

## Overlapping particles (merged blobs)

When two particles overlap in a camera image, the detector sees one blob. Matching uses every
blob once, so one of the two particles loses that camera and is often not found at all, and the
one that keeps it gets a shifted position. This happens with dense seeding, large particles or
long exposure.

**Do I need to deal with it?** Press *Suggest from my data* after a sequence run. It reports the
**shared-blob flag**: the share of points with one camera view much brighter than their other
views, the sign of a blob holding two particles.

| Shared-blob flag | What to do | What it brings | What it costs |
|---|---|---|---|
| below 8 % | nothing | the extras change nothing on clean data | – |
| 8 to 10 % | optional | a few percent lower velocity error | 3-4 times the tracking time |
| 10 % or more | Two-phase + *Correct points in shared blobs*; add the *Shared-blob second pass* (Main parameters → Criteria) | velocity error -13 to -40 % on the benchmark; on real recordings with 15 %, twice the tracks of 200+ frames and 15 % smoother | correction: 3-4 times the tracking time; pass: +10-30 % matching time |

![Tracking parameters, Two-phase, Overlapping particles](images/gui/tracking_two_phase_overlapping.png)

- *Correct points in shared blobs* (Two-phase): re-estimates the points that touch a shared blob
  from their tracks and links again. The option that matters most.
- *Shared-blob second pass* (Main parameters → Criteria): matches the shared blobs once more, so
  the hidden particle is found too: more points and longer tracks. Its new points are noisier, so
  use it together with the correction, and on its own only for sparse seeding.
- *Light check* (Main parameters → Criteria): drops points seen by all cameras but one when the
  missing camera shows no light there (a ghost). Meant to go with the second pass; it removes 8 to
  10 % of the points on real recordings, some of them real.
- *Merged-blob rounds* (Two-phase): the full merged-blob loop, slower. The correction gives most of
  its gain; try 1 or 2 rounds only for crowded data after the correction.

Fast 3D and Trackcorr have no merged-blob options: the loop was tried with Fast 3D and made the
velocity error worse (0.167 to 0.199).

## The neighbours' motion (spatial consensus, Two-phase)

![Tracking parameters, Two-phase, Spatial consensus](images/gui/tracking_two_phase_consensus.png)

Off for most data. For smooth flows with many particles where tracks still jump between
particles, set *Use the neighbours' motion* to *After linking*: a link is dropped when it does not
move like its neighbours. Add *Before linking* with a gate of 6 to 8 times the noise of the 3D
positions; a gate near the noise drops the right candidates too. Details:
[spatial consensus](two-phase-spatial-consensus.md).

## Splitter cameras

One sensor with four views (an image splitter):

- Main parameters → General: tick *Split images into 4?* and set the view order (top-left,
  top-right, bottom-left, bottom-right). Only the image names of camera 1 are used.
- Calibration parameters: tick *Split calibration image into 4?* (also in the calibration window).
  Calibration uses the same view order.
- The sequence method stays *Standard*. Try it on `test_data/test_splitter`.

## Regenerating this page's pictures and the reference

```bash
uv run python scripts/gui_screenshots.py   # docs/images/gui/*.png, off-screen
uv run python scripts/gui_reference.py     # docs/gui-parameter-reference.md
```
