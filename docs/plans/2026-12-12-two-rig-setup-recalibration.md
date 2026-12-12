# Two-rig setup: why the cameras disagree on bubbles, and how to recalibrate (plan, for approval)

Status: plan, nothing built. Context: the setup's own notes on how the plate calibration was
made, the [median background](2026-12-11-background-creator.md), and the
[soap-bubble detector plan](2026-12-12-soap-bubble-detector.md).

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
many faint bubbles ([soap-bubble plan](2026-12-12-soap-bubble-detector.md) §2). Phase 0 measures them again with the
relaxed limits.

## 2. Two possible causes, which must be separated first

1. **Calibration.** Errors grow away from the reference plane, and the bubbles fill the whole volume. A calibration
   error is a *smooth field*: it depends on where the bubble is in the image and how deep it is, and it is the same
   for every bubble at that place.
2. **Glints, not centres.** Each camera sees a bubble's glints at a different place on the sphere
   ([bubble plan](2026-12-12-soap-bubble-detector.md) §2). This shift depends on the light and viewing directions and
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

## 4. Success criteria

- **The plate:** epipolar error stays at most 0.3 px median on the reference frame, and the triangulated pitch stays
  within 0.5 %.
- **The bubbles** (with the bubble plan's centre estimate if it is adopted): camera agreement under 0.5 px median and
  1.5 px p90 on both rigs.
- **Matching:** with the narrower zone, candidates per particle drop below 5 on rig 5–8, with no fewer moving points
  on long tracks than the 1,768 / 1,533 per frame measured over 1901–2100 with the relaxed limits.

## 5. Decisions for the user

1. Phase 0 first (diagnosis), then decide on Phase 1 and 2?
2. May the self-calibration rewrite the `.ori` / `.addpar` files in the two rigs' `cal` folders?
   Recommended: write to a new folder (`cal_selfcal/`) and switch the YAML only once accepted.
3. Do the bubble Phase 0 before this one? It decides what a bubble's position means, and therefore what the
   residuals measure. Recommended: yes.
