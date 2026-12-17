# Walls, wires and reflections detected as particles: the median background

**You have:** a recording in which parts of the scene that do not move (a vessel wall, a stent, wires, fittings, a
cable, reflections) are bright enough to be detected as particles, or leave wide blobs next to them.
**You want:** only the particles detected.
**Time:** 5 minutes. **Needs:** a recording of at least 20 frames (a run may process fewer).

Read [course page 4](../course/04-detect.md) (detection) first.

## 1. The idea, in plain words

The scene behind the particles stays the same during a run; the particles move. At each pixel, the middle value
(the median) over frames spread through the recording is therefore the scene without the particles: a particle sits on a
given pixel in only a few of those frames. Subtracting this *background* from every frame leaves the particles and
the camera noise.

Without it, openptv2 removes slow brightness changes with a high-pass filter. That keeps anything sharper than the
filter box (25 px): edges, wires, struts, reflections. They are detected as particles, match with each other or with
real particles, and become ghosts.

Measured (`docs/plans/archive/2026-12-11-background-creator.md`):

| case | high-pass (today's default) | median background |
|---|---|---|
| aorta synthetic twin (truth known): ghosts / particles found | 7.8 % / 68.8 % | 1.3 % / 75.7 % |
| two-rig setup, cameras 5–8: blobs per camera / how far cameras disagree (median, px) | 4,250 / 1.9 | 2,995 / 1.4 |
| synthetic images with no scene (test_STB, case 352) | no change | no change |

## 2. Turn it on

In the GUI: *Main parameters*, tick **Median background**. In the YAML:

```yaml
masking:
  median_background: true
  background_frames: 60          # frames spread through the whole recording (20 are usually enough)
  background_percentile: 50      # 50 = median; 20 can be slightly better where particles crowd one place
  background_allow_few_frames: false
```

The next run builds the background before detection (a few seconds) from the **whole recording**: every frame
whose images are on disk, whatever `sequence.first`..`last` the run processes. So a short test run over a few
frames uses the same background as the full run. It is written to `background/bg_cam1.tif`, `bg_cam2.tif`, ...
next to the YAML, with `background/background.json` (what it was built from), and subtracted from every frame. It is
rebuilt only when those settings, the recording or the way images are read change.
**The high-pass is skipped** when a background is subtracted: after the background it only removed particles.

To check the detections by hand in the GUI: tick **Median background** (and lower the grey threshold, section 3),
save, then *Start → Init / Reload*, *Preprocess → High pass filter / background* (it builds the background the first
time, subtracts it and skips the high-pass) and *Image coord*: the crosses are the particles detected after the
background. Untick it and repeat the three steps to compare with the high-pass.

A batch run (`openptv2-batch parameters_Run1.yaml --mode both`, or *Sequence* in the GUI) builds and subtracts it the
same way.

To build it without running anything else:

```bash
openptv2-background parameters_Run1.yaml
```

## 3. Lower the detection threshold

The grey threshold (`targ_rec.gvthres`) was usually chosen high enough to hide what the high-pass leaves of the
scene. After the background, only camera noise remains (often 0.5–1 grey), so a much lower threshold finds the
faint particles too. On a two-rig setup, cameras 1–4, going from 15 to 4 after the background gave 18 times more particles on
moving tracks of 10+ frames, and the cameras agreed better (1.5 instead of 2.6 px), which noise would not do.
Lower it step by step and watch the number of particles matched in all cameras and on long tracks. When the
background is built, openptv2 prints each camera's noise after the subtraction and a suggested threshold (3 x
the noise, at least 3; also in `background/background.json`), next to the YAML's thresholds, for example:

```text
camera noise after the background: 0.83, 0.79, 0.77, 0.80 grey; detection threshold targ_rec.gvthres
[15, 15, 15, 15]; suggested with the background: [3, 3, 3, 3] (3 x noise, at least 3)
```

The threshold is not changed for you.

## 4. Relax the size and grey-sum limits

The smallest blob (`targ_rec.nnmin`, `nxmin`, `nymin`) and the smallest sum of grey values (`targ_rec.sumg_min`) were
also chosen for the images before the background. After it, a far particle can be 1–3 px with a peak of 5 grey: a
grey sum of about 20. Limits such as `nnmin` 3 and `sumg_min` 50 then throw real particles away.

On a two-rig setup with soap bubbles (frames 1901–2100), `nnmin` 1, `nxmin`/`nymin` 1 and `sumg_min` 10 instead of
`nnmin` 3–5 and `sumg_min` 50 gave:

| | points on tracks of 10+ frames, per frame | jitter (step change / step) |
|---|---|---|
| cameras 1–4 | 809 → 1,768 | 0.12 → 0.11 |
| cameras 5–8 | 855 → 1,533 | 0.11 → 0.11 |

The tracks were as smooth as before, 76–87 % of the old long tracks were still found, and no track stood still (a
static spot would). Matching takes longer with more particles. Check the dropped blobs by eye first:
`notebooks/two_rig_setup_bubble_review.py` circles in orange what the limits remove.

## 5. Faint spots cut in two: the `soap_bubble` detector

After the background, a far particle is a faint spot a few grey levels above the noise. Where the middle of the spot
sits right at the threshold, the standard detector (which grows a blob only over pixels *above* the threshold) finds
two blobs 1–3 px apart for one particle. Both are matched and tracked, and the track switches between them.

The `soap_bubble` detection plugin runs the standard detector and joins blobs closer than `group_radius` into one
target:

```yaml
plugins:
  selected_detection: soap_bubble
soap_bubble:
  group_radius: 3      # px; 0 = the standard detector
  centre: weighted     # weighted | midpoint | brightest | box
```

On the two-rig setup (frames 1901–2100, the limits of §4):

| | points on tracks of 10+ frames, per frame | jitter | run time |
|---|---|---|---|
| cameras 1–4, standard → `soap_bubble` | 1,768 → 1,790 | 0.119 → 0.107 | 141 → 121 s |
| cameras 5–8, standard → `soap_bubble` | 1,533 → 1,548 | 0.116 → 0.094 | 737 → 524 s |

Keep `group_radius` small: 5 px joined different bubbles and lost up to 38 % of the long tracks. On dense, round
tracer particles (the aorta twin), 3 px already merged real neighbours (75.7 → 68.8 % found); use 2 px or less there,
or the standard detector.

## 6. Look at it first

```bash
uv run --extra viz marimo edit src/openptv2/gui/background_nb.py -- --yaml parameters_Run1.yaml
```

Build the background with the sliders, pick a camera and a frame, and compare the particles detected after today's
high-pass with those detected after the background (red circles). **Save** writes `background/` and switches the
YAML to it.

## 7. When it does not work

- **A recording of fewer than 20 frames.** A median of a few frames still contains particles, and subtracting it
  removes them (`test_data/test_cavity` has 4 frames: half of its matches were lost). The run stops with a message.
  Record more frames; `background_allow_few_frames: true` builds it anyway.
- **Particles that hardly move, or crowd one region in most frames.** The median there keeps some particle light.
  Try `background_percentile: 20`.
- **The light changes during the run** (lamp drift, a moving shadow). One background per run cannot follow it; check
  the subtracted images in the viewer at the start and at the end of the run.
- **Your own background images.** `masking.mask_flag: true` with `masking.mask_base_name` (`%d` = camera 1..n) still
  works; the median background wins when both are on.
