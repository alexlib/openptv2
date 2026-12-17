# Two-rig setup: long, correct, smooth trajectories

> **Status 2026-12-17:** Mostly done (#87, postptv#69). Open: the rebuilt final data after the despike fix, one fused position per bubble, safe joining merged in postptv; see the [open-work plan](2026-12-17-open-work.md), section 2.

Goal: the best trajectories openptv2 can give on the two-rig bubble recording, to stand next to a Shake-the-Box
result. Long tracks are wanted, but only correct and smooth ones: no jumps, no accelerations that are really a
switch to another bubble or one badly placed point.

## How a trajectory is judged (no ground truth)

- **Cross-rig check** (`bench/cross_rig_links.py`). Where both rigs see a bubble, each rig has its own copy of it.
  A link of rig 1–4 from frame t to t+1 must land near rig 5–8's copy of the same bubble at t+1. Landing more than
  15 mm away means one rig switched to another bubble (a "switch"; the next bubble is 27 mm away at the 1st
  percentile, 116 mm at the median). Against a fixed rig 5–8 run, fewer switches means fewer wrong links, more
  agreeing links means more right links kept.
- **Smoothness** (`bench/track_quality.py`): the second difference |x[i+1] − 2x[i] + x[i−1]| at every point. Real
  bubble accelerations are small (median 0.5, 99th percentile 2.1 mm/frame² from 11-frame fits), so a second
  difference above 10 mm is a jump. Reported: jumps per 1000 points, share of points on a track with a jump,
  points on jump-free tracks of 50+ frames.

## Findings (frames 2101–2300, cameras `cal_selfcal_8cam`, eps0 0.03)

1. **Wrong links are rare, bad points are not.** Of the jumps on the tracker's tracks, most are links the other
   rig confirms (the same bubble) with one point placed a few mm off. Switches: 0.4 per 1000 links.
2. **Two-hop confirmation was off.** two_phase switches it on by default only for small search boxes; here
   (25.5 mm/frame) it was off. `track.confirm_tol: 12` plus `direction: both` removes 95 % of the switches (118 → 6
   against rig 5–8 run the same way) and keeps more right links than the old setting (285.6k vs 282.3k agreeing).
   Limits of 6–12 mm remove the same switches; tighter limits cut more right links. `shared_correction` doubles the
   jumps here (the shared-blob flag is high for bubbles, but it measures their uneven brightness).
3. **The cleaning chain's stitching did not add switches** (5 after cleaning vs 6 before), but its gap test is a
   straight-line extrapolation that misses by up to 44 mm (99th pct.) at a 4-frame gap, about the bubble spacing.
   A cubic through both pieces fits true joins within 6 mm (99th pct.) at any gap up to 12: a safer test.
4. **Badly placed points** (`bench/despike.py`): a point farther than max(6 σ, 5 mm) from the cubic through its
   4 + 4 neighbours is put back on it (4.5 per 1000 points; σ 0.64 mm). Where rig 5–8 sees the bubble, the moved
   point lands closer to rig 5–8's copy in 64 % of cases.

| frames 2101–2300, rig 1–4 | now | confirm 12 + both | + cleaning (now) | confirm 12 + both + cleaning |
|---|---|---|---|---|
| switches (vs rig 5–8 confirm 12 + both) | 118 | 6 | 67 | 5 |
| jumps per 1000 points | 8.5 | 5.3 | 1.43 | 0.49 |
| share of points on a track with a jump | 31 % | 25 % | 7.3 % | 3.2 % |
| points on jump-free tracks of 50+ frames | 247k | 267k | 457k | 481k |
| median track length (10+ frames) | 38 | 37 | 97 | 101 |

With despike before cleaning (confirm 12 + both + despike 6 + cleaning), rig 1–4 / rig 5–8: switches 5 / –,
jumps per 1000 points 0.34 / 0.30 (cleaning alone 0.49 / 0.45, now 1.43 / 1.06), share of points on a track with a
jump 2.0 % / 2.4 % (now 7.3 % / 6.4 %), points on jump-free tracks of 50+ frames 488k / 491k (now 457k / 467k).

The cleaning takes 15 minutes per 200 frames, nearly all in the smoothing spline (19 ms per track with GCV, five
passes); a speed-up belongs in postptv (Savitzky–Golay for the inner passes, spline only at the end).

## Whole recording (rig 1–4: 1901–2400, rig 5–8: 1901–2332)

| | before | confirm 12 + both + despike 6 |
|---|---|---|
| switches, rig 1–4 / rig 5–8 (cross-rig check, each against the other rig of the same pipeline) | 275 / 279 | 11 / 13 |
| right links (agreeing), rig 1–4 | 699k | 712k |
| jumps per 1000 points, merged | 2.17 | 0.57 |
| share of points on a track with a jump, merged | 15.5 % | 6.0 % |
| points on jump-free tracks of 50+ frames, merged | 1.54 M | 1.73 M |
| median track length, merged (10+ frames) | 107 | 115 |

## Plan

1. Despike before cleaning: done, `build_postptv_clean.py --despike 6` (bench/despike.py).
2. Stage-2 YAMLs: `track.confirm_tol: 12`, `track.direction: both`; despike in the cleaning.
3. Done: rebuild the whole recording (`run_selfcal8_c12*.zarr`, `merged_selfcal8_c12*.zarr`) (tracking only: the matched points do not change), clean, merge; report against
   the current merged dataset with the two checks above.
4. Safer stitch test (cubic through both pieces) in postptv/flowtracks, where joining lives.
5. One position per bubble from both rigs (stage 2, step 4 of the user's workflow). openptv2's matching handles
   2–4 cameras only (sets of four and three only when there are four cameras), so a true 8-camera run is new
   code. The cheap route, fusion (`bench/fuse_rigs.py`): pair the two rigs' matched copies of a bubble (mutual
   nearest < 6 mm) and triangulate once with all their rays. Frames 2101–2300: 59 % of rig 1–4's track points
   have a rig 5–8 copy, 80 % of them get 8 rays; on stretches fused three frames in a row the second difference
   drops 16 % at the median and 28–30 % at the 90th/99th percentile (fewer badly placed points). Where a track
   enters or leaves the overlap, the position steps between one rig's copy and the fused point (1–2 mm, the bend
   left between the rigs), which adds kinks: the fused product needs a smooth hand-over (or the bend removed)
   before it is better everywhere.

## Safer joining (postptv branch `feat/safe-stitch`, all settings off by default)

The joint cubic alone is not a safe join test. On the cleaned tracks, a cubic through 5 + 5 points fits true joins
within 5–6 mm (99.5th pct.), but at gaps of 4 frames or more it also fits 70–99 % of wrong candidates (another
bubble near the extrapolated position with a similar velocity): bubbles move alike, and over 1 s a path is not
predictable to better than the bubble spacing. So a join needs three things: the old extrapolation test, one cubic
through both pieces within `stitch_fit_mm`, and no second candidate at either end (`stitch_unique`). At the end of
the chain, points whose second difference is still above `jump_mm` are dropped and the track cut there; pieces that
fit one cubic are joined again (a single bad point heals, a switch does not), and a last cut removes any jump left.

Frames 2101–2300, rig 1–4 (confirm 12 + both + despike 6), cross-rig check against rig 5–8 at steps of 1, 4 and 12
frames (a wrong join across a gap shows up at the longer steps):

| cleaning | median length | jumps > 10 mm | jumps > 5 mm per 1000 pts | points on jump-free 50+ tracks | switches lag 1 / 4 / 12 |
|---|---|---|---|---|---|
| today's chain | 101 | 176 | 7.1 | 488k | 5 / 55 / 105 |
| + jump removal only | 100 | 0 | 6.5 | 496k | 5 / 50 / 91 |
| + fit 5 mm, unique, jump removal | 93 | 0 | 6.0 | 491k | 5 / 41 / 76 |
| same, gaps ≤ 3 frames | 78 | 0 | 5.9 | 476k | 5 / 34 / 74 |

Chosen: fit 5 mm + unique + jump removal 10 mm (gaps as before), for the whole recording.

## Final whole-recording result (confirm 12 + both + despike 6 + safe joining)

| merged | before | confirm 12 + both + despike | + safe joining (final) |
|---|---|---|---|
| jumps > 10 mm | 4082 | 1084 | 0 |
| second difference p99 / p99.9 [mm] | 5.7 / 13.6 | 5.0 / 8.8 | 4.8 / 7.4 |
| points on jump-free tracks of 50+ frames | 1.54 M | 1.73 M | 1.82 M |
| trajectories of 50+ frames | 9420 | 9366 | 9687 |
| median length (10+) | 107 | 115 | 98 |
| switches (rig 1–4 vs rig 5–8), lag 1 / 4 / 12 | – | 11 / 340 / 1037 | 2 / 181 / 597 |

Viewer: `bench/trajectory_web_viewer.py STORE OUT --cylinder 3575 3580` (one HTML file with the data inside).
