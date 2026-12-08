# test_cavity recalibrated on clean dots and particles (2026-12-08)

The calibration in `test_data/test_cavity/cal/` came from `scripts/particle_bundle_adjust.py` (2026-10-24), whose dots
were the nearest blobs of `cal/cam*.tif_targets`: 855-2166 detections per camera made with the particle settings,
among them specks. The disparity viewer showed dot 23 of camera 1 given a speck beside the dot.

New fit (`vsc.correct.correct_jointly`, model exterior + interior + lens, block weight 0.05, three rounds of
re-matching): dots detected with `detect_plate`, numbered by `sortgrid`, and kept only when each camera's blob is the one
nearest to where the other cameras put the dot and is not shared; 4-camera particles of frames 10001-10004 re-matched with
each round's cameras. Script and scoring: in the session's scratch folder (`cavity/improve.py`, `evaluate.py`).

| | before | after |
|---|---|---|
| dots: distance from the known position, median | 1.79 px | 0.93 px |
| dots: leave-one-camera-out miss, median / 90 % | 3.25 / 5.48 px | 2.90 / 5.13 px |
| 4-camera matches per frame (eps0 0.04) | 440 | 455 |
| particle reprojection, median | 0.78 px | 0.74 px |
| measured band | 8.7 px | 4.7 px |
| smooth tracks over the 4 frames | 190 | 192 |
| full pipeline: track links | 1112 | 1095 |

Held out (fitted on 10001-10003, scored on 10004): 4-camera matches 427 -> 448, consistent matches at a 1 px band
82 -> 110, at 2 px 172 -> 193.

Tried and not taken: block weight 0.2 (dots closer, 0.77 px, but band 8.6 px and 178 tracks); the window distance and the
focal length free (no gain; with the focal length the dots got worse, 1.15 px). The particle error stays at 0.73-0.74 px
whatever is freed: the detection noise of these small blobs.

The glass distances stay as they were (-205, -204, +256, +138 mm): two cameras behind one wall should share one, which
these do not; nothing in this data constrains them well enough to fix that.

Tests that use test_cavity (108 files): 733 passed, 10 skipped before and after.
Slow tests (`-m slow`, same files): 10 failed, 124 passed, the same 10 before and after (they fail for reasons unrelated
to the calibration, e.g. `test_track.py`: a ValueError from `write_path_frame`).

## Are dots misidentified? No; the target's depths disagree with the cameras

Every numbered dot is the blob nearest to where the other cameras put it (a wrong number is a dot spacing, 24-32 px,
off). But the dots that miss by 3-5 px are whole rows: the target is a staircase (rows y = +-25 at z = +8, y = +-15 at
z = 0, y = 0 at z = -8), and triangulated from the cameras the outer steps come out closer to the middle than the file
says (dots seen by three cameras or more, triangulated minus file, mm):

| row y | step z | old calibration dz | new calibration dz |
|---|---|---|---|
| 0 | -8 | +0.67 | +0.33 |
| +15 | 0 | -0.18 | -0.05 |
| +25 | +8 | -1.15 | -0.66 |

The 16 mm of depth the file spans are measured as about 14.2 mm (old) and 15.0 mm (new). Either the steps are not 8 mm,
or the fluid's index or the window position is off: these data cannot tell which. Cameras 1 and 2 see only the rows
y >= 0, so the target is half seen by them.
