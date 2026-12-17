# Implement the measured band (twist 5) and the trajectory image fit (twist 3)

Date: 2026-12-08. Branch: `vsc/run-joint-band`. Approved by the user: implement both, default block weight 5 %,
test carefully when each thing applies and when it does not.

## Rule for all three

Each method must either work, or say that it does not apply and leave the data as it was. Every "does not apply"
rule below gets a test on synthetic data where the truth is known. Thresholds are set from those tests, not guessed.

## Step 1: block weight 20 % -> 5 %

Change the default (`--anchor-share`, still user-adjustable). Before trusting it, sweep the weight
(0, 1, 5, 20, 50, 90 %) over:

- camera errors: none, drift, wedge window, curved window, wrong fluid index, lens warp;
- block quality: ideal, 100 um plane-depth error, dot-centre bias from lighting, few points, a single plane,
  wrong block (points paired wrongly or shifted).

Measured: true 3D error. Then write down where 5 % is right and where it is not, and make `vsc.run` refuse or warn
in the bad cases, using only what is available on real data.

## Step 2: measured band

Already in `vsc.run`. Add and test the limits: fewer than three cameras; too few matches; cameras so far off that
the matches are mostly wrong; band measured without a correction (widens, lets ghosts in); dense images.
Fix the report wording ("narrower band" when it is not narrower).

## Step 3: trajectory fit as a command

`python -m openptv2.trajectory_fit <parameters.yaml> --out <folder>`, run after tracking. For every linked point:
a cubic in time over 9 frames around it, fitted to the blob centres of all cameras; far blobs count less.
Output (a file in `--out`; the run store is not touched): position, velocity, acceleration, their standard errors
(random part only), cameras used, residual, and a flag.

Does not apply, and is flagged or refused:

- track shorter than 5 frames: kept as it was, no velocity;
- first and last frames of a track: fitted, flagged (errors are larger);
- the cubic does not follow the motion (fast flow for this window): the report says so and suggests a shorter window;
- a window with a much larger residual than usual (probably a wrong link): flagged;
- linkage that does not match the correspondences: refused.

Tests on truth: errors against the usual 3D-point fit; the predicted standard errors against the real errors; each
rule above. Then wp1 and wp2 (read only).

## Not in this work

No change to matching or tracking code in `algorithms/`. No GUI or YAML-pipeline wiring. No track joining.

## Done (2026-12-08, branch `vsc/run-joint-band`, not pushed)

Use: `docs/vsc-user-guide.md`; limits: `docs/vsc-applicability.md`. 63 tests, lint and types
clean. Matching and tracking code unchanged.

Found while testing, and fixed:

- the old block veto refused every correction of cameras that moved after the block was photographed (1 px of motion:
  44 matches as calibrated, 4700 corrected, refused);
- one fit on the stored matches left 0.4 px of disagreement: the particles are now matched again first;
- at a 2 px rematching band wp1 and wp2 (same calibration) gave different corrections; 1.5 px agrees;
- wrong links were seen only from 1 mm jumps, now from 0.3 mm;
- standard errors assumed independent noise; on wp1/wp2 87 % of a blob's error repeats in the next frame.

Result on 150 frames of wp2 / wp1: mean track length 25.0 / 25.2 -> 27.5 / 27.4 frames, points in tracks of 5 or
more +7 %, centroid error 0.24 -> 0.17 px.

Open: 0.12 px of error shared by neighbouring particles that the camera model cannot describe.

Merged into `feat/volume-self-calibration` (2026-12-08), with a `STILL` flag for tracks that do not move (14.7 % of
wp2's points, mostly on the pipe and the walls), the user guide `docs/vsc-user-guide.md`, the twist 3 study tools and
the result notes of all five twists. Twist 1, 2 and 4 code stays on its branch.

Next: does the 0.12 px pattern come from the stuck points on the pipe (seen through it), from 2-3 px blobs, or from the
cameras; and a dumbbell check of the 1.5 % velocity change.

## The open problems (2026-12-08, later)

**The 0.12 px pattern after VSC.** Split with maps built on half of the particles and tested on the other half: a third
is tied to places (image 20-32 %, volume 26-38 %, largest near the pipe and the far wall, constant in time), about two
thirds to the particle and fading over 4-16 frames, following changes of the blob's shape. Pixel locking and
neighbours are small. Merged blobs (12+ pixels, 6 %) have 1.7-2.2 times the error. Done: `trajectory_fit` weights blobs
by their measured size-class error and computes the standard errors from the measured fading (velocity and
acceleration errors about 35 % larger than before, verified on synthetic tracks with fading errors). Not done: a
correction map for the place-tied third (it would narrow the band by roughly 10-15 % and hardly move 3D points; a
pipeline step to apply it does not exist).

**The 1.5 % velocity change.** No dumbbell recording exists (the `db*` files are camera files). Incompressibility was
tried: the correction changes the divergence by -0.0007 +- 0.0004 (wp2) and -0.0001 +- 0.0004 (wp1), but a made-up 1.5 %
error changes it by 0.0003 at most, so the test cannot decide. Done: `python -m openptv2.vsc.dumbbell --recording` checks
a real dumbbell recording against any set of cameras. Needs: a dumbbell recording.

What to change in the lab and at the computer: `docs/calibration_best_practices.md`, section "Volume Self-Calibration".
