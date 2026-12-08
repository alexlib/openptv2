# Checking a calibration with the disparity viewer

The disparity viewer shows whether the cameras agree on what they see, in the images themselves: one camera's dots or
particles are moved into another camera and laid over it. Red is the reference camera, cyan the other camera's blobs
moved into it, white where they coincide. It reads the experiment and writes nothing.

```bash
# the calibration images: is every dot numbered right?
uv run --extra viz marimo run src/openptv2/gui/disparity_nb.py -- --yaml <experiment>/parameters_Run1.yaml --source calibration
# a recording: do the matched particles agree?
uv run --extra viz marimo run src/openptv2/gui/disparity_nb.py -- --yaml <experiment>/parameters_Run1.yaml
```

`marimo edit` instead of `marimo run` shows the code next to the widgets. A starting view can be given:
`--ref 1 --other 3 --zoom 1/4 --cx 0.6 --cy 0.33` (cameras from 1; zoom centre as a fraction of the image).

## Why moving a blob needs its depth

A pixel of one camera sees a whole line of points in space; in another camera that line is the epipolar line. Where a
blob of camera 2 belongs in camera 1 therefore depends on how far away the point is. The viewer uses each point's own
3D position, placed **without the reference camera** (from the other cameras), so that the reference camera is an
independent judge. For calibration dots it can also use the target's known coordinates.

The second view, **one depth plane**, moves a whole image as if everything were at one depth: points at that depth turn
white, the others slide along the epipolar lines. It shows how the cameras are arranged (parallel lines mean that a third
camera barely tells particles apart) rather than how good the calibration is.

## 1. Calibration images: is every dot numbered right?

![The viewer on the test_cavity calibration images, zoomed onto the row of dot 23](images/disparity_viewer_calibration.png)

The dots are detected with the parameter file's `detect_plate` settings and numbered as the calibration numbers them
(`sortgrid` with `sortgrid.radius`). The table checks, for every dot and camera, whether the blob it was given is the
detected blob **nearest** to where the dot should be: from the other cameras (dots seen by three or more) and from the
target's known coordinates (every dot).

| What you see | What it means | What to do |
|---|---|---|
| every dot white, table clean | the numbering is right | calibrate |
| all dots off by the same few pixels in one direction (here: cyan 3 px left of red) | the calibration is not quite right there, but the numbering is | expected before (or after a rough) calibration; recheck after calibrating |
| one dot listed under "Dots to look at" | that dot was given another blob: a speck, a reflection, or the neighbouring dot | zoom on it; raise `detect_plate.sum_grey` or `min_npix` to drop specks, or shrink `sortgrid.radius` below half the dot spacing |
| dots listed as "sharing one blob" | dots hidden behind one another (a camera looking along a row of the target), or merged | leave them out of the calibration: the blob's centre is an average over different depths |
| many more blobs detected than dots | noise or the background is being detected | tune `detect_plate` (on test_cavity the particle settings had found 1580-3170 blobs per camera for 73 dots) |

Found this way on test_cavity: dot 23 of camera 1 had been given a faint speck beside the dot (35 pixels, brightness sum
834 against 10 326 for the dot); on case 352 the middle camera looks along the cube's rows, so 27 dots make 17 blobs.

## 2. A recording: do the matched particles agree?

![The viewer on a frame of case 352, each particle moved at its own depth](images/disparity_viewer_recording.png)

For each matched particle the 3D position comes from the other cameras, and the second camera's blob is moved to where
that point appears in the reference camera.

| What you see | What it means |
|---|---|
| almost all white; the summary says most points within 0.3 px | calibration and matching agree (case 352: median 0.06 px, 89 % within 0.3 px) |
| red alone | a particle of the reference camera that was not matched (missed, or seen by too few cameras) |
| red and cyan side by side | a match that misses: a wrong match, two particles merged into one blob, or a calibration error. If many do, in the same direction, it is the calibration |
| cyan alone | the other cameras put a particle where the reference camera has nothing: a ghost |

Step through frames and camera pairs; a problem of one camera shows in every pair that contains it.

## 3. The error across the epipolar lines

Press **compute**: for every point seen by both cameras, how far the reference blob lies *across* the epipolar line of
its partner (along the line is depth, across is the error), as a histogram and as arrows per image cell.

| Pattern | Likely cause |
|---|---|
| all arrows the same direction and length | one camera shifted or rotated slightly: exterior orientation or principal point (case 352: camera 2 by 0.02 px) |
| arrows growing towards the image edges, radially | lens distortion the camera model does not have |
| a pattern that differs between depths | the window or the fluid (refraction not modelled) |
| a narrow peak with a long tail | most blobs fine, some disturbed (overlapping particle images); do not set the band from the median |

## Using it to check a calibration, step by step

1. **Before calibrating**: open the calibration images; fix the detection until the number of detected blobs is close
   to the number of dots, and the table lists nothing.
2. **After calibrating**: open them again; the dots should now be white (the median miss well under 1 px). Remaining
   systematic offsets point to the camera model.
3. **On the recording**: open a few frames; most particles white. Then compute the error across the epipolar lines;
   its 95 % width is about the band (`criteria.eps0`) the matching needs.
4. **After `vsc.run`**: open the copy of the experiment with the corrected cameras and compare.
