# OpenPTV2 for pycalib users

**You have:** a rig calibrated with [pycalib](https://github.com/nbhr/pycalib)
(Nobuhara's teaching library) — a `save_calib` YAML/JSON file from its notebooks,
e.g. ChAruCo intrinsics plus a bundle-adjusted all-camera result.
**You want:** the same rig as OpenPTV2 camera files (`cal/camN.tif.ori` + `.addpar`),
then OpenPTV2's own refinement and tracking in OpenPTV2's lab convention.
**Time:** 10 minutes to import; the self-calibration pass afterwards is one tracking run.
**Tested:** the reader was verified on pycalib's own bundled files (including its
15-camera GoPro bundle-adjustment result with rational distortion), the projector
against OpenCV itself, and the import end-to-end on the shared demo rig below.

pycalib calibrates in the OpenCV convention — `x ~ K(RX + t)` per camera, with an
8-coefficient rational distortion model — and its world frame and scale are
whatever its bundle adjustment produced (usually each camera baseline normalised
to 1). OpenPTV2 calibrates in physical millimetres with an explicit
glass/water ray model. The import therefore does two jobs: convert the camera
geometry into OpenPTV2's `.ori` convention, and hand over to OpenPTV2's anchored
self-calibration, which is what fixes the scale and frame (section 3).

## 1. What translates to what

| pycalib | OpenPTV2 | Notes |
|---|---|---|
| `K` (`fx fy cx cy`) | `cc = fx · pix_x`, principal point | `fy` is carried by `pix_y = cc/fy` |
| `d` (8 coefficients, rational) | `k1 k2 k3 p1 p2` in `.addpar` | if `k4…k6` are non-zero there is no direct equivalent: the model is resampled and refitted (section 2) |
| `R`, `t` | camera position + angles | converted with the same verified block as the OpenCV door; the centre is `−Rᵀt` |
| world coordinates | lab coordinates | **not** converted automatically — see `--scale` and section 3 |
| `reproj` | — | informational only |

One deliberate deviation: pycalib's own `ba.project` uses `p1·(r²+2x²)` in the
vertical distortion equation where OpenCV requires `p1·(r²+2y²)` (verified
against `cv2.projectPoints`: up to 0.7 px difference when `p1 ≠ 0`). This
importer follows OpenCV, and the refit absorbs the difference either way.

## 2. Import

One batched file (the usual BA result, all cameras in one `save_calib` file):

```bash
uv run python scripts/import_calibration.py --source pycalib \
    --model-dir <output-ba.json> \
    --num-cams 15 --imx 5312 --imy 2988 --pix 0.0016 \
    --volume xmin,xmax,ymin,ymax,zmin,zmax \
    --out cal_refined
```

Per-camera files (`cam1.yaml`, `cam2.yaml`, … in one directory) work the same way.
What to supply:

- `--imx/--imy/--pix`: pycalib files carry no sensor size or pixel pitch — pass
  your real ones. `cc = fx · pix_x` is only physical with the real pitch.
- `--scale`: millimetres per pycalib world unit, *if you know it* (e.g. a
  known-length object measured in the pycalib world). Omit it (1.0) and fix
  the scale afterwards with the anchored self-calibration in section 3.
- `--volume`: bounds in **pycalib world units** over which the model is
  resampled and refitted. Required when the distortion is rational
  (`k4…k6 ≠ 0`, the wide-angle case), because then there is nothing to convert
  algebraically — the foreign model is evaluated on a grid and OpenPTV2's model
  fitted to those pixels, exactly like the other package doors. With plain
  Brown distortion the conversion is direct and `--volume` is only needed if
  you want the refit pass.
- `--points-dir`: alternatively refine against real marker points
  (`x y X Y Z` files) with the converted camera as seed.
- `--no-refine`: write the algebraic conversion only (no resampling/refit).

## 3. Then: self-calibrate in OpenPTV2's convention, and track

The imported cameras live in pycalib's world (arbitrary origin, rotation and
scale). To track in your lab frame:

1. **Align the frame if it differs.** If you have points with known coordinates
   in both frames (control points, or the same target in both calibrations),
   a similarity transform (rotation + translation + one scale) maps the
   pycalib cameras into the lab frame — rotate the *cameras*, not the points:

   ```python
   from openptv2.calibration_import import similarity_from_correspondences
   A, b, s = similarity_from_correspondences(pycalib_centres, lab_centres, with_scale=True)
   # per camera: C_lab = s * A @ C_pycalib + b   (dm_new = A @ dm_old)
   ```

2. **Track once** with the imported cameras (course pages 4–6) so there is a
   run store of tracers.
3. **Anchored self-calibration.** `python -m openptv2.calibration_consistency selfcal <run>`
   refits the cameras on the tracers themselves, anchored to a known body
   (the calibration target, which fixes scale *and* frame) and/or a dumbbell
   (known length, fixes scale). Read
   [Self-calibration](../self-calibration.md) and
   [Calibration consistency](../calibration-consistency.md) first — in
   particular: tracers alone fix consistency, **not scale**, so the anchor is
   not optional if absolute velocities matter.
4. **Re-track** with the self-calibrated cameras and check page 8
   (leave-one-camera-out jumps) before trusting the tracks.

If your pycalib calibration already used your lab coordinates as its world
(e.g. the 2D–3D notebook pattern with a known target), steps 1 is unnecessary
and `--scale` may already have put you in millimetres — the self-calibration
then simply refines in place.

## 4. Example result: `cam1.ori` and `cam1.addpar` (shared demo rig)

The worked example rig for all four translation pages is the shared demo dataset
[proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15):
4 cameras, 800×800 px, 6 depth planes, 2166 marker points per camera, in a
unit-cube lab frame `[0,1]^3` (pitch 0.01 per lab unit, so the numbers below are
in lab units, not mm).

The demo ships no pycalib files, so for this example a batched pycalib
`save_calib` file was written from the demo calibration imported from its marker
lists (see the MyPTV page), then imported back:

```bash
uv run python scripts/import_calibration.py --source pycalib \
    --model-dir <ba.json> --num-cams 4 \
    --imx 800 --imy 800 --pix 0.01 \
    --volume=0,1,0,1,0,1 --grid 6,6,6 \
    --out cal_refined
# cam1: direct seed C=(5.458,-0.101,1.028) cc=30.985
# cam1: refined matched 216/216 RMS=0.0667px flags=cc+xh+yh+k1+k2+k3+p1+p2
# (all four cameras RMS 0.05-0.35px; cross-camera RCM median 0.0003)
```

`cal_refined/cam1.ori`:

```text
 5.45934279 -0.10161703  1.02793617
    0.85355609  1.38987653  0.71836076

     0.1354700 -0.1184241  0.9836786
     0.9907387  0.0069748 -0.1356027
     0.0091976  0.9929386  0.1182722

     -0.0264   0.1154
     30.9847

       0.000000000000000    0.000000000000000     1.000000000000000
```

`cal_refined/cam1.addpar` (one line: `k1 k2 k3 p1 p2 scx she`):

```text
2.4267596594e-04 -1.0296234275e-05 -1.0300886450e-07 -8.8364404416e-04 4.1524622274e-04 1.0000000000e+00 0.0000000000e+00
```

The imported centre differs from the marker-list import it was written from by
0.0015 lab units, and `cc` is unchanged (30.9847) — the round-trip through
OpenCV convention → `.ori` convention is faithful. On pycalib's own bundled
15-camera GoPro result (rational distortion, wide-angle), the same command
takes the resampling route and recovers the camera centres to a median of
~7 units on a ~900-unit rig, with the refit RMS (2.4–7.8 px on a 5312 px-wide
sensor) reflecting the rational-vs-Brown model difference inside the resampled
volume.

## If it did not work

| You see | Cause | What to do |
|---|---|---|
| `no R/t (intrinsics only)` | you pointed at a step-1 intrinsics file | import the BA result file (with `R`/`t`) instead |
| `need --volume` for a rational camera | `k4…k6 ≠ 0` cannot convert algebraically | pass `--volume` in pycalib world units covering your scene |
| `only N resampled points inside the image` | volume outside the cameras' views | shrink the volume to the calibrated scene |
| tracks work but lengths/velocities are off by a constant factor | pycalib world scale never converted | `--scale` from a known length, or anchored self-calibration (section 3) |
| positions offset/rotated vs lab | pycalib world frame ≠ lab frame | similarity alignment (section 3, step 1), then anchored self-calibration |

Coming from a different package? [OpenPTV2 for MyPTV users](openptv2-for-myptv-users.md) ·
[OpenPTV2 for proPTV users](openptv2-for-proptv-users.md) ·
[OpenPTV2 for pyOpenLPT users](openptv2-for-pyopenlpt-users.md)
