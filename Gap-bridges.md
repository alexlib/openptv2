# Stage 27 | Can a weak observation repair an interruption?

Experimental offline audit. No default change. The algorithm consumes compact detections and existing segments. The audit reloads images to reproduce those detections. No timing claim.

## Method

Use contiguous segments of at least five positions. For gaps of one through five missing frames, estimate each endpoint velocity over two intervals. Predict each endpoint from the other, divide the larger 3D error by the elapsed frame count, and require a unique mutual best partner. The initial search limits are 0.06 mm/frame on test_STB and 0.15 on the jets. The tight gate uses one quarter of these limits, chosen during development. All candidate pair sets were unchanged under time reversal.

Freeze partners before reading gap evidence. Interpolate linearly. Reserve the nearest peak within 1.5 pixels for existing positions first and assign remaining peaks exclusively by nearest distance per camera. Compare requiring zero, two or three camera hits at every missing position. Weak includes low contrast or low peak height, down to the detector's contrast floor of seven. Peak ownership is reconstructed from coordinates, so original detector IDs are preferable for integration.

Save jet repairs only for the two-camera gate. The six columns are segment ID, frame, x, y, z, interpolated flag. Treat the inserted coordinates as predictions. Never count them as measured positions for velocity or acceleration statistics.

## Labeled data

Use one-to-one 0.03 mm matching against the manifest, protecting original matches first. Score only added adjacent links including the two boundaries. OpenPTV3 uses six disjoint 13-frame Stage 24 windows. The final two windows were checked after choosing the gate here, though these data have been used previously in development.

| Source | Motion only correct / added | Two cameras | Three cameras |
|---|---:|---:|---:|
| OpenPTV3 starts 0, 13, 26, 39 | 941/941 | 180/180 | 52/52 |
| OpenPTV3 starts 59, 78 | 482/482 | 87/87 | 29/29 |
| OpenPTV2 holistic, 100 frames | 51,719/51,739 | 49,613/49,633 | 33,211/33,227 |

The holistic replay had one adjacent identity switch even with three cameras. Motion alone worked well on these short synthetic gaps. The OpenPTV3 gain is small relative to the roughly 850,000 starting links. Missing peaks can reflect occlusion, detection failure or an existing claim. The data do not justify treating an interpolated point as measured.

## Real jets

Retrack 53–73 and 77–97 separately at 90. Exactly 904 tight mutual pairs span 73 to 77. All have two free peaks at each of the three excluded frames, 893 have three or more, and zero have two throughout after an eight-pixel horizontal shift. These are selected surviving pairs. The test says nothing about missed partners and is conditional on shared calibration.

Natural gaps on the uninterrupted Stage 26 runs are a separate analysis. The tracker saw these frames. Counts include interpolation.

| Peak floor | Tight pairs | Two cameras strong only | Two including weak | Added links | Links in segments of 20+ frames before / after |
|---|---:|---:|---:|---:|---:|
| 90 | 585 | 406 | 530 | 1,784 | 43,088 / 48,931 |
| 55 | 1,179 | 819 | 1,096 | 3,718 | 144,108 / 156,170 |

At 90 the three-camera count rises from 42 to 465 with weak evidence. Compare repaired endpoints and interiors one-to-one at 0.1 mm. Of 530 two-camera repairs, the floor-55 run covers both ends of 519, agrees on identity for 500 and matches every position for 499. The 19 differing reference segment pairs never overlap in time. OpenLPT 90 covers both ends of 115 and follows 114 through the entire interval. At floor 55 OpenLPT covers just 25 of 1,096, matching all 25. Coverage is highly selective.

The one OpenLPT disagreement is sequence 6, frames 79–81. At frame 80 the predicted point (24.29792, 0.81143, 10.94484) mm has nearest peak distances 0.824, 9.901, 0.882 and 0.386 pixels. The two OpenLPT segments overlap there and have one and zero peaks within 1.5 pixels respectively. This detector favors the prediction. Neither method supplies ground truth.

## Next test

Keep observed coordinates, candidate identity connections and interpolated coordinates distinct. Challenge the motion gate on near-crossings and accelerating tracks using labeled hidden intervals. Test whether endpoint uncertainty predicts wrong joins better than a fixed camera count.

## Reproduction

Use the Stage 26 setup with sibling rank24 caches and the stored run_band_holistic.zarr. The split option regenerates the four half-window runs.

```sh
mkdir ../bridge27
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.bridge27 ../bridge27 split
python -m scripts.holistic.bridge_compare ../bridge27
python -m pytest -q tests/unit/test_bridge27.py
```
