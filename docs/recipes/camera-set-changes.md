# Tracks break when the set of cameras changes

**You have:** a finished run where a particle is seen by 4 cameras in one frame and by 3 in the next, and the tracks break
or show small false jumps at those moments.
**You want:** to know whether the cameras are the cause, and to repair it if they are.
**Time:** 15 minutes. **Tested:** every command below runs in CI on `test_data/test_cavity` (five frames, full images).

Course pages [5](../course/05-match.md) to [8](../course/08-calibration.md) explain the words used here.

## 1. What happens, in two sentences

With four cameras, four rays meet in one point. When one camera drops out, the other three rays meet in a *slightly different*
point if the calibration is not perfect. The track then gets a false step of that size (the *jump*).

## 2. Prepare a run

```bash
cp -r test_data/test_cavity fix_run
```

```bash
openptv2-batch --workdir fix_run --first 10000 --last 10004 --mode both
```

```text
Average over sequence, particles: 1662.8, links: 357.2, lost: 1305.5
Sealed: {'n_trajectories': 153, 'n_rows': 765, 'n_dropped': 0}
Batch processing completed successfully
```

## 3. Measure the jump

```bash
python -m openptv2.calibration_consistency check fix_run --first 10000 --last 10004
```

```text
calibration consistency: INCONSISTENT  (2255 four-camera points in 5 frames, 1 px = 95 um; 13 % left out as wrong matches)
  camera   residual median/p90 (px)   smooth field (px)   field reproducible   jump when missing (um): systematic +- s.e. / rms
       1      0.700 / 1.875             0.234                2 %       23.6 +- 4.8 / 212.9
       2      0.658 / 1.646             0.144                0 %       20.5 +- 5.7 / 251.4
       3      0.577 / 1.612             0.175                0 %       34.1 +- 5.9 / 262.6
       4      0.595 / 1.643             0.121                0 %       14.1 +- 4.3 / 188.4
  worst systematic jump 0.36 px footprint -> re-calibrate: self_calibrate_from_store() fits the cameras on this run's tracers
```

Rule: below 0.05 px, stop here, the cameras are not your problem. Between 0.05 and 0.30 px you have two repairs, below.
Above 0.30 px, calibrate again with better images (the first choice). This example is just above the line: 0.36 px, from
camera 3 (34 µm). Read [page 8](../course/08-calibration.md) for what each column means.

## 4. Repair A: fit new cameras to the particles (self-calibration)

The program fits every camera again, using the particles of your own run. It tests the result on frames it did not use.

```bash
python -m openptv2.calibration_consistency selfcal fix_run --first 10000 --last 10004
```

```text
self-calibration NOT accepted: no clear improvement on held-out frames: the inconsistency is not a camera-parameter error (keep the old cameras)
  SCALE NOT ANCHORED: tracers cannot define the scale. Volume scale vs the old cameras: 0.99891 (principal stretches 0.99639, 1.00010, 1.00025). A uniform scale error s scales every velocity and length by s and leaves strain rates and vorticity unchanged; unequal stretches do change them. See docs/self-calibration-scale-bias.md.
  fit: 787 points, reprojection rms 0.699 -> 0.697 px
  matching yield with the new cameras (held-out frames): not measured
  reference camera held fixed in the fit: 3 (its own errors cannot be corrected; camera with the smallest residual by default)
  held-out frames: worst jump 0.39 -> 0.21 px footprint (37.3 -> 20.1 um)
  volume vs old cameras: scale 0.99891, mean shift 0.142 mm
```

How to read it:

* **NOT accepted.** The program accepts new cameras only when the worst jump on the frames it did not fit falls by at least
  half, and matching again with the new cameras loses no points. Here the jump fell from 37.3 to 20.1 µm, by 46 %: close,
  but under the bar, so it keeps the old cameras and writes nothing. (The message "not a camera-parameter error" is the
  program's general reason for a refusal; on a near miss like this one, read it as "not enough of a gain to risk new cameras".)
  The reprojection error hardly moved (0.699 → 0.697 px): the example's cameras were already fitted to these particles,
  together with the calibration dots, so there was little left to fit.
* **SCALE NOT ANCHORED** is the part people miss. Particles cannot tell the program how big the volume is. Had the cameras
  been accepted, the volume would have shrunk by 0.11 %. If you publish absolute numbers (velocities in mm/s), check the
  scale against a known length, for example a [dumbbell](../tutorials/dumbbell_calibration.md). Background:
  [Self-calibration changes the volume](../self-calibration-scale-bias.md).

When the report says **ACCEPTED**, it writes the new cameras to `fix_run/cal_selfcal` (an `.ori` and an `.addpar` per
camera, named `cam_1.tif.ori` and so on; the originals are untouched). Use them on a copy of the run, and process the
frames again, because the stored points belong to the old cameras:

```sh
cp -r fix_run fix_new
for i in 1 2 3 4; do
  cp fix_run/cal_selfcal/cam_$i.tif.ori    fix_new/cal/cam$i.tif.ori
  cp fix_run/cal_selfcal/cam_$i.tif.addpar fix_new/cal/cam$i.tif.addpar
done
openptv2-batch --workdir fix_new --first 10000 --last 10004 --mode both
python -m openptv2.calibration_consistency check fix_new --first 10000 --last 10004
```

(These lines are not run on this example, since nothing was written.)

## 5. The honest result

On these five frames self-calibration does not pay. Five frames and 787 points make a small fit, and the cameras had been
fitted to the same particles before. The same method gave 5 to 15 % more long tracks on recordings of 300 frames or more
([measurements](../self-calibration-scale-bias.md)), but it hurt on one rig before we fixed the lens priors. So the rule is:

> Never adopt new cameras from the report alone. Process again, and compare the **tracks** of your own data.

Adopt the new cameras only if (1) the report says ACCEPTED, (2) you checked the scale against a known length when it matters,
and (3) the tracks of your frames are at least as many and as long as before.

## 6. Repair B: align only the points that miss a camera

This repair keeps your calibration, scale and frame unchanged. It moves only the 3-camera and 2-camera points to where the
4-camera solution would put them. It does not touch the 4-camera points.

```bash
cp -r fix_run fix_align
```

```bash
python -m openptv2.calibration_consistency align fix_align --first 10000 --last 10004
```

```text
align_partial_points: applied to 6059 partial-camera points: recorded in the store attributes
  partial-camera points moved by 91.9 um (median), 1628.0 um (99 %); 4-camera points changed: 0
```

The stored points changed, so track again (the matching is kept):

```bash
openptv2-batch --workdir fix_align --first 10000 --last 10004 --mode tracking
```

```text
Average over sequence, particles: 1662.8, links: 357.0, lost: 1305.8
Sealed: {'n_trajectories': 154, 'n_rows': 770, 'n_dropped': 0}
Batch processing completed successfully
```

One more trajectory than before (154 against 153): a small gain, as expected on five short frames. Align is the safe
choice when you must keep the validated scale. Use it with care on an *inconsistent* verdict (above 0.30 px): there the
cameras may be wrong, and aligning only hides it. This example is just over the line, with cameras already fitted to its
particles, so we show it here; on your data, calibrate again first.

## If it did not work

| You see | Cause | What to do |
|---|---|---|
| `too few to judge` | fewer than 300 four-camera points | use more frames, or a denser run |
| self-calibration declined | the cameras were already consistent, or the fit did not help | keep your cameras |
| ACCEPTED, but fewer tracks after re-matching | the fit helped the points it saw and hurt the rest | keep the old cameras |
| Verdict above 0.30 px even after the repair | the cameras are really wrong | calibrate again: [plates, two rigs](plate-calibration-two-rigs.md) or [classic calibration](../tutorials/calibration.md) |

## Next

[Self-calibration: how it works](../self-calibration.md), [the three layers in full](../calibration-consistency.md).
