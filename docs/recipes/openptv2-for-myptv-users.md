# OpenPTV2 for MyPTV users

**You have:** a rig calibrated in [MyPTV](https://github.com/ronshnapp/MyPTV) — either its
`camN_cal_points` marker files, or its camera files (`cam1`, `cam2`, …) in the Tsai or
extended-Zolof model.
**You want:** the same rig as OpenPTV2 camera files (`cal/camN.tif.ori` + `.addpar`), ready to track with.
**Time:** 10 minutes. **Tested:** the readers and projections were checked number-for-number against
MyPTV's own `TsaiModel/camera.py` and `extendedZolof/camera.py` (the Tsai projection matches to
~1e-11 px on MyPTV's bundled example). The worked example in section 4 uses the shared demo
dataset [proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15),
the same rig as the other two pages in this series.

The one idea behind every import in this series: do not convert MyPTV's model coefficients
into OpenPTV2's — land on the measurements ("this lab point appears at this pixel"), then let
OpenPTV2 fit its own physical model. That is what the import commands do, in two ways.

## 1. What translates to what

| MyPTV | OpenPTV2 | Notes |
|---|---|---|
| imaging centre `O` | camera position `x0 y0 z0` | a physical point in the lab, in mm |
| angles `theta` | orientation angles | **not** converted directly; the refit finds OpenPTV2's angles |
| focal length `f` | camera constant `cc` (mm) | MyPTV's `f` is in **pixels**: `cc = f × pix_x`. With `f = 6000` px and a 0.01 mm pitch, `cc = 60` mm |
| `xh`, `yh` | principal point (mm) | pixels in MyPTV, mm in OpenPTV2; the refit finds the OpenPTV2 values |
| correction matrix `E` (Tsai) or polynomial `A` (extended-Zolof) | distortion terms `k1…p2` | no coefficient-by-coefficient equivalent; the refit absorbs the correction into OpenPTV2's distortion, **inside the fitted volume** |
| `resolution` | `imx`, `imy` | MyPTV writes `(imx, imy)`; OpenPTV2 uses the same order in its YAML |
| `camN_cal_points` (`eta zeta X Y Z`, optional view column) | calibration points | already measurements — the most direct import |

The lab frame is **not** changed by the import: your MyPTV `X Y Z` coordinates stay your
lab coordinates in the OpenPTV2 `.ori` files. If you later need a different lab frame, rotate
the cameras, not the points.

## 2. If you have `camN_cal_points` (preferred)

These files already are the measurements, so no volume guess is needed:

```bash
uv run python scripts/import_calibration.py --source points \
    --points-dir <dir with cam1_cal_points, cam2_cal_points, ...> \
    --num-cams 3 --imx 1280 --imy 1024 --pix 0.01 \
    --out cal_refined
```

- `--imx/--imy` are your sensor size and `--pix` your real pixel pitch in mm. The pitch only
  sets the printed `cc`; still give the real one.
- The seed pose comes from a DLT resection on your points, so they must not all lie in one
  plane. Multi-view MyPTV calibration points normally span the depth — if yours are planar,
  use section 3 instead (it resamples a 3-D grid, so the seed is never planar).

## 3. If you only have the camera files

Both MyPTV models are *evaluated* on a grid over your measurement volume and the resulting
pixel observations refitted. The volume is required and never guessed, because a polynomial
model outside the region it was fitted on diverges:

```bash
# Tsai model files
uv run python scripts/import_calibration.py --source myptv-tsai \
    --model-dir <dir with cam1, cam2, ...> \
    --volume xmin,xmax,ymin,ymax,zmin,zmax --pix 0.01 \
    --out cal_refined

# extended-Zolof model files (sensor size is not in these files: pass --imx/--imy)
uv run python scripts/import_calibration.py --source myptv-extzolof \
    --model-dir <dir with cam1, cam2, ...> \
    --volume xmin,xmax,ymin,ymax,zmin,zmax \
    --num-cams 3 --imx 1280 --imy 1024 --pix 0.01 \
    --out cal_refined
```

Choose `--volume` from the lab extents of your own calibration points (the min/max `X Y Z`
in your `camN_cal_points`, or your target's extents), staying *inside* them. `--grid 5,5,5`
(the default) is the resampling grid; raise it for a smoother refit. `--no-refine` writes only
the DLT seed fitted to the resampled points — useful as a quick look, not as a final calibration.
`--source auto` sniffs the files and picks Tsai vs extended-Zolof for you.

## 4. Example result: `cam1.ori` and `cam1.addpar` (shared demo rig)

The worked example rig for all three translation pages is the shared demo dataset
[proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15):
4 cameras, 800×800 px, 6 depth planes, 2166 marker points per camera, in a unit-cube lab
frame `[0,1]^3` (the demo's `parametersMultiPlane/ptv.par` pitch is 0.01 per lab unit, so
the numbers below are in lab units, not mm). The demo also contains the same rig calibrated
natively in OpenPTV (`cal/`, multi-plane) in its own target frame — a different lab frame,
so the meaningful comparison here is between the import doors on the *same* marker frame.

Camera 1, imported from the demo marker list (the same five-column format as
`camN_cal_points`):

```bash
uv run python scripts/import_calibration.py --source points \
    --points-dir <demo>/calibration_images --num-cams 4 \
    --imx 800 --imy 800 --pix 0.01 --out cal_refined
# cam1: 2166 points (.../markerlist_c0.txt); DLT seed C=(5.5,-0.1,1.0) cc=30.965
# cam1: refined matched 2166/2166 RMS=1.5703px flags=cc+xh+yh+k1+k2+k3+p1+p2
# (all four cameras RMS 1.06-2.17px; cross-camera RCM median 0.0019)
```

`cal_refined/cam1.ori`:

```text
 5.45787433 -0.10145575  1.02783085
    0.85339669  1.38983735  0.71851833

     0.1354804 -0.1184708  0.9836716
     0.9907373  0.0069805 -0.1356128
     0.0091996  0.9929330  0.1183192

     -0.0263   0.1147
     30.9847

       0.000000000000000    0.000000000000000     1.000000000000000
```

`cal_refined/cam1.addpar` (one line: `k1 k2 k3 p1 p2 scx she`):

```text
2.3753095907e-04 -9.6402532153e-06 -1.4257224379e-07 -8.8774004731e-04 4.0783193102e-04 1.0000000000e+00 0.0000000000e+00
```

The first line is the camera position, the `30.9847` line the camera constant
(`cc = fx · pix`, so `fx ≈ 3098` px here); the middle block is the rotation matrix.
In your dataset these files live as `cal/cam1.tif.ori` / `.addpar` (renamed to your
image names).

**The Tsai door on the same rig.** The demo ships no Tsai camera files, so for this
comparison Tsai files were fitted from the same marker lists (24-parameter fit,
0.32–0.39 px RMS) and written in MyPTV's save format, then imported with
`--source myptv-tsai --volume=0,1,0,1,0,1 --pix 0.01`. Camera 1 came back at
RMS 1.7361 px with centre `(5.460, -0.103, 1.029)` and `cc = 30.9585` — its centre
differs from the points import above by 0.0025 lab units. (The Tsai reader itself was
verified separately on MyPTV's bundled example; see **Tested** above.)

## 5. Check the result before you track with it

The command prints, per camera, the reprojection RMS of the refit, then a cross-camera
ray-convergence miss (RCM) and the pairwise camera separations.

- **Pairwise separations are the strong check.** `|C_a − C_b|` does not depend on any lab-frame
  choice, so compare them with the distances between your camera centres in MyPTV (or with a
  tape measure). If they disagree, stop — the import has a frame or scale problem, whatever
  the RMS says.
- RMS alone can look excellent while the cameras are millimetres out of place (focal length,
  principal point and depth trade against each other). Judge the import on RMS **and** RCM
  **and** separations together; see [course page 8](../course/08-calibration.md) and
  [Calibration best practices](../calibration_best_practices.md).

## 6. Then track

Copy `cal_refined/camN.ori` and `camN.addpar` to your dataset's `cal/` folder (renaming to
match your image names), set `num_cams`, image size, pixel size and the refractive indices in
your parameters YAML, and follow the [course](../course/index.md) from page 4. Concepts from
MyPTV carry over: the kinematic-prediction ideas behind MyPTV's tracker are among the ideas
OpenPTV2's tracking engines build on (see the credits in the README).

## If it did not work

| You see | Cause | What to do |
|---|---|---|
| `only N resampled points inside the image` | `--volume` is mostly outside a camera's view, or behind it | shrink the volume to the calibrated region; check the bounds really are your lab extents |
| `DLT degenerate` / coplanar error | points door used with planar points | use the model door (section 3), whose grid is 3-D by construction |
| `legacy file ... no resolution` | very old Tsai files omit the resolution line; projection needs the sensor size | pass `--imx/--imy` (your sensor size) to the import, or re-save the camera with a current MyPTV |
| RMS high, RCM high | wrong `--pix`, wrong sensor size, or volume outside the fitted region | check the pitch and `imx/imy` first; then the volume |
| separations disagree with MyPTV | frame/scale mismatch between the two calibrations | compare the lab units (mm!) and axis conventions of the two setups before trusting either |

Coming from a different package? [OpenPTV2 for proPTV users](openptv2-for-proptv-users.md) ·
[OpenPTV2 for pyOpenLPT users](openptv2-for-pyopenlpt-users.md) ·
[OpenPTV2 for pycalib users](openptv2-for-pycalib-users.md)
