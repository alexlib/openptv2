# Two-rig setup: why the cameras disagree on bubbles, and how to recalibrate (plan, for approval)

> **Status 2026-12-17:** Phases 0 and 1 done (#86, #87). Open: phase 3 (narrower matching zone) and the rig-to-rig map refit; see the [open-work plan](2026-12-17-open-work.md), section 2.

Status: Phase 0 done (§3a); Phase 1 done (§3b), new cameras written beside `cal/`, not yet adopted. Context: the setup's own notes on how the plate calibration was
made, the [median background](archive/2026-12-11-background-creator.md), and the
[soap-bubble detector plan](archive/2026-12-12-soap-bubble-detector.md).

## 1. The state

**On the plate, rig 1–4 is well calibrated.**
- **The model:** pinhole, no distortion, one focal length (8.586 mm) fitted from many plate positions.
- **On the reference frame:** the epipolar curves pass the right dot within 0.11–0.30 px (0.93 px at worst), and
  triangulated dots sit 1.09 mm from their known positions.
- **Away from that plane it gets worse:** 0.36 mm within 1 m, 0.87 mm at 1–2 m, 2.2 mm at 2–3 m and 3.9 mm at 3–5 m
  (planarity RMS).
- **Half the plate frames (24 of 48) are mislabelled,** so they could not be used.

Rig 5–8 followed the same recipe.

**On bubbles, the cameras disagree.** With the background at threshold 3, a point matched in all four cameras
projects 1.4–1.5 px (median) from its blobs, with a p90 of 4.2 px on rig 1–4 and 5.5 px on rig 5–8.

The YAML matching zones are wide (`eps0` 0.05 and 0.1 mm) to make up for it. On rig 5–8 that gives about 90
candidate matches per particle, where 0.5 is normal: matching is slow and ghosts are likely.

These agreement numbers were measured with the setup's old detection limits (`nnmin` 3–5, `sumg_min` 50), which dropped
many faint bubbles ([soap-bubble plan](archive/2026-12-12-soap-bubble-detector.md) §2). Phase 0 measures them again with the
relaxed limits.

## 2. Two possible causes, which must be separated first

1. **Calibration.** Errors grow away from the reference plane, and the bubbles fill the whole volume. A calibration
   error is a *smooth field*: it depends on where the bubble is in the image and how deep it is, and it is the same
   for every bubble at that place.
2. **Glints, not centres.** Each camera sees a bubble's glints at a different place on the sphere
   ([bubble plan](archive/2026-12-12-soap-bubble-detector.md) §2). This shift depends on the light and viewing directions and
   on bubble size. It is not a calibration error, and recalibrating cannot remove it.

## 3. Phases

**Phase 0: diagnose (bench only).** For bubbles matched in all four cameras, collect each camera's residual (the
projection minus its blob) together with the position in the image and the 3D position:
- **Map the residuals** over the image and over depth (distance from the plate's reference plane). A smooth field
  that grows with depth means calibration.
- **Compare with the bubble's apparent size.** A residual that grows with the glint separation means glints.
- **Repeat with the bubble centre estimate** from the bubble plan's Phase 0, to see what is left.
- **Turn the plate's errors into pixels** for frames at several depths. This tells how much of the 1.4 px the plate
  calibration already explains.

**Phase 1: self-calibration on bubble tracks** (step 2 of the STB-lite plan). This applies only if Phase 0 finds a
calibration field.
- **What:** openptv2's self-calibration (`vsc`, `trajfit`, `selfcal`) on long, clean bubble tracks spread through the
  volume, with the plate's reference-frame dots held fixed so the scale and the frame stay put.
- **The known guards:**
  - a minimum gain;
  - a maximum camera movement;
  - held-out points to check the result;
  - never adopt a correction on its report alone, since self-calibration helped wp1/wp2 and hurt lv_multi.
- **Distortion:** may be fitted (k1 first) once the tracks cover enough depth.
- **Before and after:** the calibration report (camera agreement, ray miss distance, matches in all cameras at a tight
  zone).

**Phase 2: only if Phase 1 cannot remove a depth trend.** Calibrate again from the plate with many planes and
distortion (the `openptv-multiplane-calibrate` skill). First fix the labeller for the 24 mislabelled frames, so that
plate positions at every depth count.

**Phase 3: narrow the matching zone.** Set `eps0` from the new agreement, about 3× its p90, then measure matches,
speed and long tracks against today.

## 3a. Phase 0 result (2026-12-12): the disagreement is mostly calibration

`bench/bubble_residuals.py` on the 200-frame runs (1901–2100, background on, relaxed limits, standard detector). For
every point matched in all four cameras, each camera's residual is the point's projection minus its blob. A smooth
field (a polynomial of degree 3 in the 3D position, fitted per camera on the even frames) is tested on the odd frames.

Points on tracks of 10+ frames (real bubbles):

| | residual p50 / p90 (px) | share a smooth field explains | left after the field, p50 / p90 (px) |
|---|---|---|---|
| rig 1–4, cameras 1–4 | 0.84–1.02 / 2.7–3.1 | 79–83 % | 0.19–0.20 / 0.68–0.71 |
| rig 5–8, cameras 5–8 | 0.66–1.22 / 1.9–2.9 | 55–73 % | 0.19–0.23 / 0.71–0.83 |

All matched points (short tracks included): p50 1.0–1.7 px, p90 4.1–6.5 px, and a smooth field explains only 6–29 %.
The large misses are wrong matches, which rarely last 10 frames.

- **Calibration: yes.** On real bubbles, a smooth field explains most of the disagreement; what is left (0.2 px
  median) is what the detector can give. On rig 1–4, cameras 3 and 4, the residual grows with distance from the camera
  (1.1 → 2.3 and 1.1 → 1.9 px on all points). Each camera also has a constant offset of 0.2–0.9 px.
- **Glints: no.** One pixel is 2–3.5 mm in this volume, more than a soap bubble's diameter, so a bubble's
  reflections fall in one pixel. Blobs with a neighbour within 5 px miss no more than lone blobs (rig 1–4: 0.73–1.04
  against 0.89–1.15 px). The close blob pairs are something else ([bubble plan](archive/2026-12-12-soap-bubble-detector.md)
  §2a).
- **So the way bubbles are detected does not change the calibration to fit.** The camera geometry is the same for every
  detector. A detector only changes which image point each camera reports. Here that is the spot centre for any of the
  detectors tried, so self-calibration on the standard detector's bubbles measures the camera geometry, not the
  detector.

Next (needs a go): Phase 1, self-calibration on long bubble tracks. The result is written to a new folder in the
setup's working folder (beside `cal/`), never over `cal/`, and the YAML is switched only once accepted. Target:
the left-over 0.2 px median, i.e. the smooth field removed.

## 3b. Phase 1 result (2026-12-13): the plate calibration lacked lens terms

`bench/bubble_selfcal.py` on the 200-frame standard runs (1901–2100): points seen by all four cameras on tracks of 10+
frames, 15,000 fitted on the odd frames, tested on the even frames. Anchor: the plate's reference frame (its known dots
in the fit, then one rotation and shift of all cameras that puts them back on their known positions; the scale is the
fit's own, because scaling onto the dots made the pitch worse at every depth).

- **Cameras out of sync: no.** With a smooth field of the position in the model, the blob's velocity explains nothing
  more (about 0.001 frame per px/frame).
- **Camera position and principal point alone** cut the median miss by 15–35 %; the plate frames the fit never saw got
  worse. **With k1, k2 and decentering p1, p2** (the plate calibration was a pure pinhole) the miss halves and the
  unseen plate frames improve too. The prior on the lens terms (1 or 4 px at the sensor corner) makes no difference.

| | rig 1–4 old → new | rig 5–8 old → new |
|---|---|---|
| bubbles, held out: median / p90 miss per camera (px) | 0.85–1.02 / 2.7–3.1 → 0.34–0.47 / 1.0–1.2 | 0.66–1.22 / 1.9–2.9 → 0.37–0.51 / 1.0–1.3 |
| unseen plate frames: reprojection p90 (px) | 4.2–5.3 → 1.5–2.3 | 1.8–2.9 → 1.4–1.6 |
| reference dots from known positions (mm) | 0.59 → 0.57 | 1.44 → 0.72 |
| plate pitch error 2–3 m from the reference plane (mm) | 0.44 → 0.66 | 0.61 → 0.73 |
| tracking on frames 2101–2300 (not fitted): ray miss p50 / p90 (mm) | 3.54 / 8.06 → 1.56 / 4.51 | 2.89 / 10.98 → 1.40 / 8.10 |
| points on 10+ frame tracks per frame | 1,710 → 2,360 | 1,739 → 2,039 |
| jitter | 0.107 → 0.098 | 0.108 → 0.099 |

The bubble criterion of §4 is met on both rigs.

**Phase 3 (2026-12-13), new cameras, frames 2101–2300, standard detector.** `eps0` 0.03 gives the most points on
tracks of 10+ frames on both rigs (rig 1–4: 2,360 at 0.05 → 2,492; rig 5–8: 2,039 at 0.1 → 2,496), ray miss p90 4.5 → 3.5
and 8.1 → 2.5 mm, about 70 s per 200 frames instead of hours on rig 5–8 (220 candidates per target at 0.1). 0.02 is
close behind; 0.05 on rig 5–8 gives 2,379.

**Joining the rigs (`bench/rig_join.py`).** The current calibrations are related by no turn (the merge's stored map
says 180°: it was measured with earlier cameras). A free small turn (0.2–0.3°) helps. The two rigs' copies of a bubble
are 3.3 mm apart (p50) with the old cameras and 3.9 mm with the new ones; a quadratic field of the position removes all
but 0.9–1.0 mm in both cases. So the rigs bend against each other, by more with the new cameras (2.9 → 3.6 mm), while
the random part shrinks (z rms 1.35 → 1.04 mm). Fitting each rig alone cannot see this bend.

**Both rigs together (`bench/two_rig_selfcal.py`, 2026-12-13).** All eight cameras in one fit, a bubble both rigs see
(mutual nearest, < 10 mm) is one point with eight observations; start: each rig's own fit, rig 5–8 moved by the rigid
join; anchor: rig 1–4's reference plate; rig 5–8's plates stay out of the fit and check it. Fitted: exterior, principal
point, focal length, k1 k2 p1 p2 (`--free-cc --edge-px 5 --ext-sigma-scale 10`; looser priors give the same).
Held-out frames, start → fit:

| | rig 1–4 | rig 5–8 |
|---|---|---|
| bubbles p90 per camera (px) | 0.97–1.23 → 0.78–1.12 | 0.96–1.34 → 0.92–1.25 |
| plates not in the fit: pitch error by depth (mm) | (rig 1–4's reference frame is the anchor) 0.44 / 0.57 / 0.66 / 1.11 → 0.17 / 0.48 / 0.79 / 0.89 | 0.33 / 0.53 / 0.73 / 0.80 → 0.28 / 0.27 / 0.41 / 0.49 |
| shared bubbles, the rigs' copies apart p50 / p90 (mm) | 3.78 / 6.98 → 2.16 / 4.44 | |

Focal lengths move by 0.01–0.4 % (8.586 → 8.594–8.617, 8.631 → 8.632–8.659 mm). Tracking frames 2101–2300 at `eps0`
0.03: ray miss p50 / p90 1.47 / 3.47 → 1.18 / 2.90 mm (rig 1–4) and 1.25 / 2.45 → 1.00 / 1.97 mm (rig 5–8), points on
10+ frame tracks per frame 2,492 → 2,533 and 2,496 → 2,541. Rig 5–8's cameras are written in rig 1–4's world: the
measured join is then a turn of 0.005° and a shift under 1 mm, and 21 % more bubbles are matched between the rigs.
About 2 mm of smooth bend stays, the same with any prior: not a camera parameter. A 3–4 ms delay between the rigs is
measured (0.03–0.04 frame) but moves a bubble only 0.5 mm; a bright spot seen from opposite sides of a bubble a few mm
across would fit, not tested. Left: Phase 3 (narrow `eps0`), and the transform that joins the two
rigs was fitted with the old cameras. Phase 2 (plate again) is not needed for a depth trend.

## 4. Success criteria

- **The plate:** epipolar error stays at most 0.3 px median on the reference frame, and the triangulated pitch stays
  within 0.5 %.
- **The bubbles** (with the bubble plan's centre estimate if it is adopted): camera agreement under 0.5 px median and
  1.5 px p90 on both rigs.
- **Matching:** with the narrower zone, candidates per particle drop below 5 on rig 5–8, with no fewer moving points
  on long tracks than the 1,768 / 1,533 per frame measured over 1901–2100 with the relaxed limits.

## 5. Decisions

Taken (2026-12-12):
- Phase 0 first: done, §3a.
- The bubble Phase 0 before this one: done ([bubble plan](archive/2026-12-12-soap-bubble-detector.md) §2a).
- New calibration files go to the setup's working folder, beside `cal/`, never over it.

- Phase 1: done, §3b (2026-12-13).

Open: adopt `cal_selfcal_8cam/` with `eps0` 0.03 (switch the YAMLs), then rebuild the merged dataset of both rigs.
