# Soap-bubble detector: a detection plugin that gives one target per bubble

Status: Phase 0 measured (§2a), Phase 1 built (`soap_bubble`), Phase 2 documented. §1 was the starting
idea; §2a shows the close pairs are split spots, not glints. Context: the [median background](2026-12-11-background-creator.md) (merged, PR #82),
measured on a two-rig setup (helium-filled soap bubbles, two rigs of four cameras). Viewer:
`notebooks/two_rig_setup_bubble_review.py`.

## 1. The problem, as first seen (corrected in §2a)

After the background is subtracted, a soap bubble shows as **two or three small glints**, 2–4 px apart (some 6–10 px),
not as one spot. They are the light reflected at the front and back of the soap film; the bubble itself is dark.

Measured on two frames at threshold 3, comparing each blob's nearest-neighbour distance with the same number of blobs
placed at random:
- every camera has far more neighbours at 2–4 px than chance gives (one camera: 1,362 against 224);
- 14–16 % of all blobs have another blob within 5 px.

The standard detector counts each glint as a particle, so one bubble can become two or three targets, and the matching
has more wrong partners to choose from.

## 2. What was measured first (2026-12-12)

**The detection limits mattered more than the detector.** With the background subtracted, a far bubble is 1–3 px with a
peak of about 5 grey. The setup's `targ_rec` limits, chosen for the raw images (`nnmin` 3 and 5, `sumg_min` 50),
dropped about 40 % of the blobs, and these were plainly bubbles in the images. Relaxing them (`nnmin` 1, `nxmin`/`nymin`
1, `sumg_min` 10) is now the baseline.

**Frames 1901–2100, background on.** Jitter = a track's typical change of step from frame to frame divided by its
typical step; lower is smoother.

| | points on tracks of 10+ frames, per frame | jitter |
|---|---|---|
| rig 1–4, standard, old limits | 809 | 0.12 |
| **rig 1–4, standard, relaxed limits** | **1,768** | **0.11** |
| rig 1–4, `bubble` plugin, z 5, merge 1 | 1,636 | 0.24 |
| rig 5–8, standard, old limits | 855 | 0.11 |
| **rig 5–8, standard, relaxed limits** | 1,533 | **0.11** |
| rig 5–8, `bubble` plugin, z 5, merge 1 | **1,771** | 0.23 |

None of these runs has a motionless track (a static spot would give one). The `bubble` plugin's defaults (z 7, merge 4)
are the weakest: on 20 frames, about half the long tracks of the relaxed standard detector.

**Why the existing `bubble` plugin falls short.**
- **Dense areas.** It measures contrast against the *local* spread of the image, which the bubbles themselves raise:
  3.4 grey in a dense corner, 0.6 in an empty area. z 7 then asks for about 24 grey where bubbles are dense and 4
  elsewhere. In the densest 128 px of one frame it found 47 bubbles at z 5 and 6 at z 7; the standard detector found
  about 200.
- **Jitter.** Its tracks are twice as jerky. It places a bubble at the brightness-weighted centre of its pixels.
  Merged (merge 4), that follows whichever glint is brighter in that camera and frame. Unmerged (merge 1), it is one
  glint, and the matching may pick a different glint in the next frame.
- **Speed.** 4–6 times slower than the standard detector.

## 2a. Phase 0 result (2026-12-12): the close pairs are split spots, not glints

**One pixel is 2–3.5 mm in this volume** (rig 1–4, from the calibration, 2.7–5.8 m from the cameras), more than a soap
bubble's diameter. A bubble's front and back reflections therefore fall in one pixel; two blobs 2–4 px apart cannot
be the two glints of one bubble.

**What the pairs are.** Frame 2137, rig 1–4, all four cameras: the lowest grey value on the line between two blobs
(background subtracted; threshold 4, noise about 0.8):

| blob distance | pairs per camera | lowest grey between them (median) | share with at least 1 grey between |
|---|---|---|---|
| under 3 px | 196–637 | 3.5–4 | 97–98 % |
| 3–5 px | 213–636 | 1–3 | 67–86 % |
| 5–7 px | 217–515 | 0–1 | 22–59 % (a random pixel: 23 %) |

Under 3 px, the two blobs are one faint spot whose middle sits exactly at the threshold: the detector grows a blob
only over pixels *above* the threshold, so it sees two. From 5 px on there is only noise between them: they are two
bubbles. This is not the peak splitting (`disco` is 20 here).

**Joining the split spots** (`bench/bubble_join.py`, frames 2128–2147, background on, relaxed limits):

| | long tracks (10+ frames) | jitter | ray miss p90, all cameras (mm) | run s |
|---|---|---|---|---|
| rig 1–4, standard (every blob) | 1,769 | 0.100 | 8.08 | 10 |
| rig 1–4, joined under 3 px, weighted / midpoint | 1,789 / 1,790 | **0.094** / 0.095 | 7.87 | 10 |
| rig 1–4, joined under 5 px | 1,548–1,560 | 0.104–0.132 | 8.05 | 9 |
| rig 1–4, joined under 7 px | 1,118–1,157 | 0.109–0.206 | 8.5 | 8 |
| rig 5–8, standard (every blob) | 1,781 | 0.112 | 11.27 | 93 |
| rig 5–8, joined under 3 px, weighted / midpoint | 1,788 / 1,785 | **0.095** / 0.096 | 9.34 | 72 |
| rig 5–8, joined under 5 px | 1,558–1,568 | 0.102–0.112 | 9.7 | 55 |
| rig 5–8, joined under 7 px | 1,107–1,171 | 0.114–0.152 | 11.9 | 41 |

- **Under 3 px: as many long tracks, smoother** (jitter −6 % and −15 %), fewer wrong matches (the worst ray misses
  shrink) and a faster run (fewer targets to match). The centre rule hardly matters; `brightest` is the least smooth.
- **5 px and more join different bubbles:** up to 38 % of the long tracks lost.
- **Run times** are rough: several runs shared the machine.

## 3. Built: the `soap_bubble` detection plugin

A detection plugin, chosen like every other detection method with `plugins.selected_detection: soap_bubble`: in the
GUI (plugin dialog, its settings generated from the declared `Params`) and in batch runs. The standard detector and
the `bubble` plugin stay as they are.

```
soap_bubble detection, per camera image (background already subtracted by masking.median_background)
  -> openptv2's standard target recognition (targ_rec: threshold and the relaxed limits)
  -> join blobs: blobs closer than group_radius (directly or through a chain) form one spot
  -> one target per spot: position by `centre`; n and sumg added up, nx / ny the largest
```

Settings, in its own `soap_bubble:` YAML section (`SoapBubbleParams`):

| setting | meaning | default |
|---|---|---|
| `group_radius` | blobs closer than this, in px, are one spot; 0 = the standard detector | 3 |
| `centre` | `weighted` (brightness-weighted, what one blob would give), `midpoint`, `brightest`, `box` | `weighted` |

Files: `src/openptv2/plugins/soap_bubble_detection.py` (`join_blobs`, `bubble_centres`, `group_targets`, the plugin),
`tests/unit/test_soap_bubble_detection.py`, `bench/bubble_join.py`, `bench/bubble_residuals.py` (the
[recalibration diagnosis](../2026-12-12-two-rig-setup-recalibration.md) §3a).

Not done: drawing the joined spots in the review notebook. The bubble diameter from the glint separation (§1) is
dropped: at 2–3.5 mm per pixel the glints are not resolved.

## 4. Success criteria and results

Against the relaxed standard detector, frames 1901–2100, both rigs:

| | criterion | rig 1–4: standard → joined 3 px | rig 5–8: standard → joined 3 px |
|---|---|---|---|
| points on tracks of 10+ frames, per frame | more | 1,768 → **1,790** | 1,533 → **1,548** |
| jitter | at most 0.11 | 0.119 → **0.107** | 0.116 → **0.094** |
| motionless tracks of 10+ frames | none new | 1 → 1 (the same static spot, 77 frames, both runs) | 0 → 1 (a slow bubble: 23 mm in 13 frames) |
| run time | at most +10 % | 141 → **121 s** | 737 → **524 s** |
| ray miss p90, points seen by every camera (mm) | | 8.47 → 8.30 | 11.72 → 9.71 |
| targets per camera per frame | | 5,094 → 4,677 | 4,201 → 3,734 |

`weighted` and `midpoint` give the same within 0.002 jitter. The jitter here is the median over tracks of each track's
ratio, so it differs slightly from §2 (ratio of medians); both columns use the same measure. All criteria are met.

On the aorta twin (synthetic, dense round tracers, truth known; frames 102, 201, 301, background subtracted,
threshold 10), joining must not merge real neighbours:

| join radius | particles found | ghosts |
|---|---|---|
| 0 (standard) | 75.7 % | 1.2 % |
| 2 px | 75.6 % | 1.3 % |
| 3 px | 68.8 % | 3.1 % |
| 5 px | 28.3 % | 16.3 % |

3 px fails there: tracers 2–3 px apart are real neighbours. 2 px is harmless but too small for the bubbles (on the
two-rig setup's 20 frames it changes 1 % of the targets and the jitter by 0.001–0.006). So the default stays 3 px for
soap bubbles, and the setting's help says to use 2 px or less on dense tracer images.

## 5. Decisions

Taken (2026-12-12): the name `soap_bubble`; measure first (Phase 0), then build.

Open: a noise floor for the existing `bubble` plugin's contrast measure (so dense areas are not judged against the
bubbles themselves). Not built: the `bubble` plugin also jitters twice as much as the standard detector (§2), which a
floor does not change, and `soap_bubble` already gives the dense areas back.
