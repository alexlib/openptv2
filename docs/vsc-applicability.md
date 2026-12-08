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

## Case 352: a recording where VSC should do nothing

Synthetic (piv.jp), three cameras nearly in a line, 27-point cube inside the volume, ground truth known. Every camera
model gains under 1 % consistent matches and is refused (it would move the cameras off the block); no correction is
written, as the earlier benchmark found (calibration at the noise floor). The measured band was refused for its long
tail, and the ground truth agrees.

## Measured band

| Situation | What happens |
|---|---|
| any particle density tried (100 to 6000 per frame) | works |
| noisier detection | the band widens with it |
| answer above 2 px (cameras disagree) | no value offered: correct the cameras first (6 px band: 30 % ghosts) |
| two cameras | refused |
| band without a camera correction | right only if the cameras are already good |
| distances with a long tail (95th percentile over 4.5 times the median; normal spread 2.9) | no value offered; the band in use is kept. Case 352: the median rule gave 0.13 px, which lost 2 % of the true particles against the ground truth; 0.5-0.7 px is best there |

## Trajectory fit

| Situation | What happens |
|---|---|
| same cameras in every frame, no wrong blobs | identical to the usual fit to 3D points |
| missed detections, wrong blobs | better than the usual fit (20 % and more in simulation) |
| track shorter than 5 frames | position kept, no velocity |
| jump to another particle of 0.3 mm or more | flagged (85 % at 0.3 mm, all at 0.5 mm); smaller jumps are not seen |
| motion too fast for the window | warned: from the residuals when positions suffer, from a second window length when only the accelerations do; `--window-sweep` recommends the length |
| very precise blobs, strongly curved paths (case 352: 0.024 px) | a fit in time can be worse than the per-frame positions (2.6 um per frame, 3.5 um with 9 frames, 2.9 um with 5, against the ground truth); the sweep recommends 5 frames; error bars 1.0-1.5 times too small there |
| linkage and correspondences of different runs, or other cameras | refused |
| merged or very small blobs | weighted by their measured error |
| particles stuck on a wall or fixed bright spots (15+ frames, no sideways motion) | flagged `STILL`, kept; left out of the noise estimate. On wp2 14.7 %, mostly on the pipe and the front and back walls |

## What the real recordings showed

On wp1 and wp2 a blob's error is still **85 % the same one frame later**, 76 % after 4 frames and about 30 % after 64
(moving particles; 95 % for stuck ones), while a particle moves 0.5 px per frame. What it is made of, after VSC
(wp2, 1072 frames, maps built from half of the particles and tested on the other half):

| Part of the error left after VSC (0.21 px) | Share | Notes |
|---|---|---|
| tied to the place in the image (per camera, 8 px cells) | 20-32 % | the lens, the sensor, the light path |
| tied to the place in the volume (4 mm cells) | 26-38 % | larger near the pipe (0.11 px) and at the far wall; the same over the whole recording |
| tied to the particle, fading over 4-16 frames | about 2/3 | follows the blob's shape: when a blob's size jumps by 3+ pixels its error jumps (0.25 against 0.11 px) |
| pixel locking (error against the sub-pixel position) | 0.02-0.05 px peak to peak | small |
| neighbouring blobs within 3 px | 0.22 against 0.21 px | small |

Blob size does matter, at the ends: blobs of 12 pixels or more (6 %, often two particles merged) have 1.7-2.2 times the
typical error, blobs under 5 pixels 1.1-1.4 times. (Twist 2 had concluded that size does not matter; it did not look at
the largest blobs.) The trajectory fit now measures this per size class and weights the blobs by it, and its standard
errors follow the measured fading: velocity and acceleration errors are about 35 % larger than with independent noise.

The camera correction does not move any measurable amount of divergence into the velocity field (wp2: -0.0007 +-
0.0004 of the velocity gradient, wp1: -0.0001 +- 0.0004), but that test cannot see a 1.5 % error either: only a
measurement of known length in the volume can check the velocity scale.
