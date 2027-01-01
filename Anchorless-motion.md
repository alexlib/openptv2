# Stage 21 · Can a trajectory start without a reconstructed point?

[Stage 20](Mirror-birth.md) · [Implementation](scripts/holistic/anchorless.py) · [Aggregate measurements](scripts/holistic/anchor_results/)

**Yes on test_STB.** In six development blocks, 24,838 additional correct links raised recall from 91.261% to 94.021%. Precision changed from 99.801% to 99.800%. In real jet images many proposals have repeated independent support, but many have none. Keep this as an experimental recovery pass.

## How it works

Use unclaimed target coordinates after Stage 20, including reservations from the five-point births. No images, intensity, OTF, truth, held-out peaks or pre-existing seed position enter the fit. Existing reconstructions still constrain occupancy and separation.

1. Within each camera pair detections two frames apart within 14 px. Keep the closest central detection within 0.6 px of the midpoint. These triples define observed image motions.
2. Across camera pairs, screen center rays by absolute scalar triple product of the origin difference and unit directions below 0.08 R. Reject absolute direction dot products at or above 0.98. For the six rays jointly solve for position X and velocity V by minimizing the sum of squared perpendicular distances from X + kV to rays at k = −1, 0, 1. Reject maximum distance at or above 0.045 R or speed at or above R/2. R is 0.4 mm for test_STB and 1.3 mm for the jet.
3. Project the hypothesis at five times from −2 to +2. Take the nearest free detection within 1 px per camera. Require at least two views per time. Independently intersect each time’s rays so constant velocity does not prescribe the final positions. Require step length below R/2, second difference below 0.06 R and separation from old positions above 0.05 R.
4. In screened runs require all five depths inside the calibration limits (±24.61 mm synthetic, −25 to 30 mm jet). Require every assigned ray to reproject within the selected pixel tolerance.
5. Merge overlapping windows at identical time and camera target tuples. Drop nodes with competing claims to a detection or multiple predecessors or successors. Keep unbranched runs of at least five positions. A surviving run may use parts of multiple windows.

The fitted velocity is a search variable. Smoothness gates may still bias measured accelerations. Track coordinates and claims are checked for identical reversal on the same Stage 20 input. This checks the new pass only.

## What made the difference

Conflict rejection can destroy valid trajectories when an incorrect candidate also requests their detections. Removing weak candidates *before* resolving conflicts can release many links. In the block starting at frame 13, the depth test alone retained 5,362 candidate windows and yielded 1,097 correct links. Adding a 0.20 px limit retained only 3,455 windows and yielded 4,419 correct links. The cutoff was selected after examining that block. All results are exploratory.

| Six 13-frame blocks | New correct links | New unmatched links | Total recall | Total precision |
|---|---:|---:|---:|---:|
| Stage 20 baseline | 0 | 0 | 91.261% | 99.801% |
| Unscreened | 6,175 | 104 | 91.948% | 99.790% |
| Depth and 0.45 px | 14,438 | 133 | 92.866% | 99.788% |
| Depth and 0.20 px | 24,838 | 59 | 94.021% | 99.800% |

At least one three-view time per unscreened five-frame proposal left just 592 additional correct links and 85 unmatched. Requiring three such times left 62 and four. These variants alter competition, so they need not select nested subsets. Of 3,448 new tracks at 0.20 px, 3,358 used exactly two views per time. The camera pair can change.

Three shorter blocks from the same sequence added 5,320 correct and 16 unmatched links at 0.20 px. Across all nine blocks this gives 30,158 correct of 30,233 added, no lost correct links and zero added switches. Match 3D points one-to-one within 30 µm and require the same identity at adjacent times. Unmatched links cannot be classified as ghosts from this metric alone. Of 25,702 identity-correct new triples, six exceeded 30 µm second-difference error. The pooled projection of measured second differences onto truth divided by total truth energy was 0.9996. This does not measure selection bias or certify derivative noise.

## Jet sequences 6 and 7

Four 45-frame windows starting at 1 and 53 gained 4,772 tracks and 33,797 links at 0.45 px, taking the count from 325,178 to 358,975. Of these tracks 4,266 used two views throughout and 199 moved less than 0.05 R end to end. Some may be stationary artifacts. The 0.20 px cutoff lost supported measurements in the sequence 6 pilot. With camera 0 omitted at start 1, hits dropped from 7,424 to 3,859. We retained 0.45 px for the wider jet audit.

In separate three-camera reconstructions rotate the omitted camera. Reserve its peaks near old points first, then match projections exclusively within 1.5 px. Repeat with an 8 px horizontal translation.

| Omitted index | Matched points / new points | Tracks with ≥3 hits | Tracks with zero hits | Total tracks |
|---|---:|---:|---:|---:|
| 0 | 29,999 / 71,415 | 3,337 | 3,351 | 7,363 |
| 1 | 29,804 / 56,021 | 3,344 | 2,120 | 5,760 |
| 2 | 21,337 / 59,090 | 2,221 | 3,168 | 6,005 |
| 3 | 34,470 / 60,621 | 3,768 | 1,606 | 5,742 |
| Pooled | 115,610 / 247,147 | 12,670 | 10,245 | 24,870 |

The shifted control yielded 642 point hits and 46 tracks with ≥3 hits. Omissions reuse particles and change the available free targets. These figures cannot establish the ghost fraction of the four-camera output. Coherent two-view ghosts may survive time reversal. Next, conceal a camera on established tracks matched by depth, speed, image location and track length. Compare repeated support and missingness with new tracks and a motion-preserving decoy.

## Cost and scope

Mean incremental time was 192 ms per 13-frame synthetic block at 0.20 px and 1.78 s per 45-frame four-camera jet window at 0.45 px. Single runs include proposal generation, filtering, assembly and insertion. Upstream work, reverse checks and evaluation are excluded. Jobs overlapped. No end-to-end comparison with OpenLPT follows. The camera-pair search remains quadratic in triple counts and the prototype holds a window of compact detections. A flank-ray pruning check preserved every proposal exactly in four pilot cases. Speed gains are unverified. Production work still needs ownership export, duplicate checks across disjoint target sets and bounded memory at higher density.

## Reproduction

Use the Stage 20 worktree environment and sibling datasets. No flux sidecars are needed. In anchor.csv, views denotes the minimum number of times with at least three cameras per five-frame proposal. The raw run recorded core link and point counts. The unified runner also emits supplemental diagnostics. In probe.csv an infinite limit means depth screening alone.

```sh
mkdir -p ../anchor21
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1
python -m scripts.holistic.anchor_trial ../anchor21 anchor
python -m scripts.holistic.anchor_trial ../anchor21 screen
python -m scripts.holistic.anchor_trial ../anchor21 tight
python -m scripts.holistic.anchor_probe ../anchor21
python -m pytest -q tests/unit/test_anchorless.py
```
