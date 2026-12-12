# Twist 5, the epipolar band from the measured consistency: results (2026-12-08)

Tool: `uv run python -m openptv2.vsc.autoband --experiment <yaml> --box -12 60 -11 65 -20 20`. Rule: match with a
3 px band, take the median distance of a blob from the epipolar line of another over the four-camera matches,
band = 4.7 x median (all six pairs must pass; 4.7 keeps 99 % of the true matches of Gaussian errors).

Truth benchmark (wp2 rig, 1500 particles, centroid noise 0.15 px), recall / ghost share:

| cameras | fixed 1 px (today) | measured band | corrected from the tracers, then measured band |
|---|---|---|---|
| exact | 99.4 % / 1.03 % | 0.70 px: 98.5 % / 0.87 % | 98.5 % / 0.82 % |
| drift 0.25 px | 97.3 % / 2.00 % | 1.37 px: 98.2 % / 2.77 % | 0.70 px: 98.5 % / 0.82 % |
| drift 0.5 px | 53.5 % / 7.03 % | 2.79 px: 91.5 % / 11.8 % | 0.70 px: 98.5 % / 0.82 % |
| drift 1 px | 0 % | 5.76 px: 63.3 % / 43.3 % | 0.78 px: 98.7 % / 0.76 % |
| smooth distortion 0.5 px | 38.7 % / 8.45 % | 1.98 px: 91.1 % / 8.55 % | 1.10 px: 95.0 % / 2.38 % |

At 0.3 px noise the rule widens the band to 1.38 px and recall on exact cameras rises from 86.8 % to 95.8 %.

Real data (12 frames to measure and correct, 6 other frames to count four-camera matches per frame):

| cameras, band | wp2 | wp1 |
|---|---|---|
| current, 1 px (parameter file) | 700 | 708 |
| current, measured 1.23 / 1.21 px | 767 | 774 |
| corrected, 1 px | 745 | 801 |
| corrected, measured 0.85 / 0.87 px | 700 | 763 |

**Verdict: works, cheap, worth putting into the standard command.** Correction and a measured band together give
the ghost reduction one expects of volume self-calibration: a correction alone, with the band left at 1 px, does not.
On real data the corrected cameras give as many (wp2) or 8 % more (wp1) matches in a 15 % narrower band; that this
means fewer ghosts there rests on the benchmark.

Not tested: bands per camera pair or per image region; dense seeding.
