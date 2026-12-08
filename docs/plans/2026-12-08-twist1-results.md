# Twist 1, match 2D tracks instead of blobs: results (2026-12-08)

> The code of this study (`vsc.trackmatch`) is not merged; it stays on branch `vsc/twist1-track-matching`.

Tool: `uv run python -m openptv2.vsc.trackmatch --experiment <yaml> --box -12 60 -11 65 -20 20 --radius 3`
(wp2 rig, 1500 particles moving 0.3 mm per frame, 10 frames, 0.15 px noise, detection probability 0.88).

2D tracks made without calibration are 97 % right per link (median step 1.2 px) with gap closing.

| calibration | method (band) | recall | ghost share |
|---|---|---|---|
| exact | openptv2 matcher (1 px) | 99.1 % | 1.38 % |
| exact | per frame, best first (1 px) | 99.0 % | 1.16 % |
| exact | same four tracks in 2+ frames (1 px) | 86.9 % | 2.06 % |
| exact | support only as a ranking (1 px) | 98.6 % | 1.48 % |
| drift 0.5 px | openptv2 matcher (2 px) | 90.2 % | 10.25 % |
| drift 0.5 px | same tracks in 2+ frames, disparity drift <= 0.6 px (2 px) | 75.9 % | 3.73 % |
| drift 1 px | openptv2 matcher (4 px) | 61.6 % | 39.4 % |
| drift 1 px | same four tracks in 2+ frames (4 px) | 77.8 % | 17.7 % |

**Verdict: no gain for a calibrated rig.** As a hard filter it trades recall for ghosts (2D tracks fragment); as a
ranking it does nothing. It helps only when the cameras are ~1 px wrong. The band columns of the two matchers are
not the same criterion under a camera error (openptv2 tests pairs along epipolar lines, `vsc.disparity.candidates`
tests the reprojection of the four-ray point), so compare recall and ghost share, not bands.

## What the remaining ghosts are (the more useful finding)

openptv2 matcher, exact cameras, 1 px band: 124 ghosts against 8853 right matches.

| | exact, 1 px | drift 0.5 px, 2 px |
|---|---|---|
| ghosts | 124 | 921 |
| of them: 3 of 4 blobs from one particle | 118 | 807 |
| of those: the right 4th blob was not detected | 57 | 197 |
| 3D error of right matches, median / 90 % | 57 / 134 um | 133 / 238 um |
| 3D error of 3-of-4 ghosts to that particle, median / 90 % | 110 / 264 um | 213 / 492 um |

At this seeding density the "ghost" problem of a calibrated rig is not phantom particles (0.04 %) but real
particles with one wrong blob, about twice as noisy as a right match. Time cannot separate them, because the wrong
blob is a neighbour that moves with the particle. What can is a per-ray statistical test that drops the odd camera
(twist 2).

Not tested: higher seeding density (phantoms grow fast with it), and real data (no ghost truth).
