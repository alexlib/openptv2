# Twist 3, fit trajectories to the image points: results (2026-12-08)

Tool: `uv run python -m openptv2.vsc.trajfit --experiment <yaml> --box -12 60 -11 65 -20 20` (wp2 rig, 3000 paths of
9 frames in a smooth flow, 0.5 mm per frame, 0.15 px noise, cubic in time). RMS error at the middle frame,
across / along the viewing axis:

| blobs | fit | position um | velocity um/frame | acceleration um/frame^2 |
|---|---|---|---|---|
| all seen | 3D points = image points | 6.9 / 40 | 4.7 / 28 | 1.6 / 9.0 |
| 12 % missed | 3D points | 7.9 / 46 | 5.3 / 31 | 1.8 / 10.6 |
| 12 % missed | image points | 7.5 / 43 | 5.1 / 30 | 1.8 / 10.0 |
| 30 % missed | 3D points | 10.0 / 59 | 6.8 / 41 | 2.8 / 16.4 |
| 30 % missed | image points | 8.8 / 51 | 5.9 / 35 | 2.2 / 13.0 |
| 12 % missed, 10 % wrong blobs | 3D points | 14.8 / 87 | 9.9 / 58 | 3.4 / 19.7 |
| 12 % missed, 10 % wrong blobs | image points, robust (Huber 2 sigma) | 9.2 / 53 | 6.3 / 37 | 2.3 / 13.6 |

- With the same cameras in every frame the two fits are the same estimate (as expected from least squares).
- The gain comes from missing cameras (5-20 %) and wrong blobs (up to 35-40 % with 10 % wrong).
- Using only four-camera frames of a track is very bad (acceleration error about 7x with 12 % missed): keep the
  three- and two-camera points.
- **Depth error is 5-6 times the lateral error** for position, velocity and acceleration alike.

## Real wp2

18 083 tracks of 9 frames (76 % of points seen by four cameras, 24 % by three). One frame is left out of the fit and
its blobs are compared with the prediction (px, median / 95 %):

| fit | middle frame left out | third frame left out |
|---|---|---|
| 3D points | 0.212 / 0.501 | 0.214 / 0.498 |
| image points | 0.212 / 0.501 | 0.214 / 0.497 |
| image points, robust | 0.208 / 0.516 | 0.209 / 0.511 |

**Verdict: a small gain on this data, not a breakthrough.** The robust fit improves the median by 2 % and worsens the
95th percentile by 3 %. This check is blunt: the distance is dominated by the left-out blobs' own noise. The case for
it is recordings with many missed detections or wrong blobs (denser seeding, weak cameras).

Not tested: other window lengths and orders; correlated (calibration) errors, which no fit in time can average out.
