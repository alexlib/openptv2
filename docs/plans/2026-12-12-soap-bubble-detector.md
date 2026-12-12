# Soap-bubble detector: a detection plugin that gives one target per bubble (plan, for approval)

Status: plan, nothing built. Context: the [median background](2026-12-11-background-creator.md) (merged, PR #82),
measured on a two-rig setup (helium-filled soap bubbles, two rigs of four cameras). Viewer:
`notebooks/two_rig_setup_bubble_review.py`.

## 1. The problem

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

## 3. Proposal: a `soap_bubble` detection plugin

A new detection plugin, chosen like every other detection method with `plugins.selected_detection: soap_bubble`. That
works in the GUI (plugin dialog, with its settings generated from the plugin's declared `Params`) and in batch runs. The
standard detector and the `bubble` plugin stay as they are.

```
soap_bubble detection, per camera image (background already subtracted by masking.median_background)
  -> openptv2's standard target recognition (targ_rec: threshold and the relaxed limits)
  -> group glints: targets closer than group_radius form one bubble
  -> one target per group: position = the centre estimate; n / sumg = sums over the glints
```

Settings (its own `soap_bubble:` YAML section, declared as `Params` like `BubbleParams`):

| setting | meaning | start value |
|---|---|---|
| `group_radius` | glints closer than this, in px, are one bubble | 5 (where the nearest-neighbour excess over random ends) |
| `centre` | how a group's position is set (below) | chosen in Phase 0 |

Centre estimates compared in Phase 0:

| name | position of the bubble |
|---|---|
| `glints` | no grouping, every glint is a target (the relaxed standard detector) |
| `weighted` | brightness-weighted centroid of the group (what the `bubble` plugin does) |
| `midpoint` | unweighted mean of the glint centroids |
| `brightest` | the brightest glint only |
| `box` | middle of the group's bounding box |

The bubble's centre is the one point that is the same for all cameras. For two glints it lies close to the unweighted
midpoint between them, so `midpoint` is the favourite.

The glint separation grows with bubble size and could later give each bubble's diameter. Not in this plan.

## 4. Phases

**Phase 0: measure (bench only).** `bench/bubble_glints.py`:
- for each centre estimate and `group_radius` 3–7 px, on both rigs: blobs per camera, matches in all four cameras,
  camera agreement (median / p90);
- the whole pipeline over 1901–2100: points on tracks of 10+ frames, jitter, motionless tracks;
- crops of grouped bubbles in the review notebook, to check the groups by eye.

**Phase 1: build the plugin**, if a centre estimate beats `glints`.
- `plugins/soap_bubble_detection.py`, with declared `Params`;
- the grouping as one small, tested function;
- tests: grouping, centre estimates, and a pipeline run with the plugin selected;
- the review notebook draws the groups.

**Phase 2: documentation.** A recipe section on soap bubbles: background, threshold, relaxed limits, the plugin.

## 5. Success criteria

On both rigs, against the relaxed standard detector (1,768 and 1,533 points on long tracks per frame over 1901–2100):
- more points on tracks of 10+ frames;
- jitter no higher than 0.11;
- no motionless tracks;
- no more than 10 % extra run time.

On the aorta twin (round tracer spots, no glints), a small `group_radius` must not merge real neighbours: measure the
found share against truth.

## 6. Decisions for the user

1. The plugin name `soap_bubble`?
2. Measure first (Phase 0), then decide on building?
3. Separately: give the existing `bubble` plugin a floor for its contrast measure (the camera noise, so dense areas are
   not judged against the bubbles themselves)? It would be off by default and measured in the same Phase 0.
