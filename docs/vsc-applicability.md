# Camera correction, measured band, trajectory fit: where each applies

Tested on synthetic rigs with known truth (`tests/unit/test_vsc_applicability.py`, `test_trajectory_fit.py`,
`python -m openptv2.vsc.anchorshare`) and on wp1/wp2.

## Camera correction (`vsc.run`)

| Situation | What happens |
|---|---|
| cameras moved after the block was photographed, by up to about 1 px | corrected; the old block images then fit a little worse, which the report says |
| camera files inaccurate, block images current | corrected |
| tilted window, slightly wrong fluid index | corrected (the camera parameters absorb it) |
| no block | corrected for consistency only; the volume stays where the old calibration put it |
| block flat, or its depth under about a tenth of its width | block not used, said in the report |
| fewer than 40 block points | used, with a warning |
| 10 % of block dots wrongly centred by 3 px | harmless (robust fit) |
| curved window, lens distortion the model lacks | matches may improve, 3D keeps a patterned error; warned when it exceeds 0.07 px |
| cameras so far off that fewer than 200 particles match | refused: calibrate again |
| correction finds fewer matches on unused frames | not written |
| **block coordinates wrong (a plane's depth, the z scale)** | **not detectable by anything here** |

**Block weight** (`--anchor-share`, default 5 %). True 3D error is nearly the same from 1 % to 50 %. What differs is
how well the cameras agree: after a 1 px movement 0.08 px of disagreement at 5 %, 0.17 at 20 %, 0.52 at 90 %.
0 is refused: the volume floats away by millimetres. With a realistic block (plane depth 0.1 mm, lighting bias
0.25 px), 6 random cases each: error 236 um at 5 % against 308 um without the block; with a good block 134 against
257. The block cannot make the result better than the block itself is.

## Measured band

| Situation | What happens |
|---|---|
| any particle density tried (100 to 6000 per frame) | works |
| noisier detection | the band widens with it |
| answer above 2 px (cameras disagree) | no value offered: correct the cameras first (6 px band: 30 % ghosts) |
| two cameras | refused |
| band without a camera correction | right only if the cameras are already good |

## Trajectory fit

| Situation | What happens |
|---|---|
| same cameras in every frame, no wrong blobs | identical to the usual fit to 3D points |
| missed detections, wrong blobs | better than the usual fit (20 % and more in simulation) |
| track shorter than 5 frames | position kept, no velocity |
| jump to another particle of 0.3 mm or more | flagged (85 % at 0.3 mm, all at 0.5 mm); smaller jumps are not seen |
| motion too fast for the window | warned: from the residuals when positions suffer, from a second window length when only the accelerations do |
| linkage and correspondences of different runs, or other cameras | refused |
| particles stuck on a wall or fixed bright spots (15+ frames, no sideways motion) | flagged `STILL`, kept; left out of the noise estimate. On wp2 14.7 %, mostly on the pipe and the front and back walls |

## What the real recordings showed

On wp1 and wp2 a blob's error is **84 % the same one frame later** (moving particles only; 95 % for stuck ones)
and about 70 % after 16 frames, while a particle moves 8 px; particles moving more than 1 px per frame keep 82 %. Most of what looks like centroid noise is an error fixed to the place in the image (camera model, optics or
lighting). Consequences:

- a fit in time cannot remove it: positions are about twice as uncertain as independent noise would suggest,
  velocities and accelerations about three times less;
- the camera correction removes part of it (0.24 to 0.17 px), and 0.12 px of it is still shared by neighbouring
  particles. That remainder is the largest known error left in these recordings.
