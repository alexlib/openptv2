# OpenPTV2 for proPTV users

**You have:** a rig calibrated in [proPTV](https://github.com/RobinBarta/proPTV) — its Soloff
coefficient files (`c{N}/soloff_c{N}x.txt`, `soloff_c{N}y.txt`), and/or its marker lists
(`markers_c{N}.txt`).
**You want:** the same rig as OpenPTV2 camera files (`cal/camN.tif.ori` + `.addpar`), ready to track with.
**Time:** 10 minutes. **Tested:** the Soloff reader and projection were checked number-for-number
against proPTV's own `soloff.py`. The worked example in section 4 uses the shared demo
dataset [proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15),
the same rig as the other two pages in this series.

proPTV's calibration is a Soloff cubic: a polynomial that maps lab `X Y Z` directly to pixels.
It deliberately has **no camera centre, no rotation and no focal length** — there is nothing
to convert coefficient-by-coefficient into OpenPTV2's physical model. So, as in the rest of
this series, the import lands on measurements instead: either your marker points directly, or
the Soloff model evaluated on a grid over your volume, and then OpenPTV2 fits its own model.

## 1. What translates to what

| proPTV | OpenPTV2 | Notes |
|---|---|---|
| `markers_c{N}.txt` (`x y X Y Z`) | calibration points | already measurements — the most direct import (section 2) |
| Soloff coefficients (19 per axis in v1.0, 20 in v1.1) | distortion + pose, refitted | the polynomial is *evaluated*, not converted; valid only inside the fitted volume |
| (no camera centre exists) | camera position `x0 y0 z0` | appears only after the refit; check it with pairwise separations (section 5) |
| lab coordinates | lab coordinates, unchanged | the import does not rotate or rescale your frame |

**Count the coefficient lines before interpreting them.** v1.0 files have 19 lines (no `Z³`
term), v1.1 files have 20. The reader pads a 19-line file with a trailing zero — every other
index stays aligned — and raises on any other count. proPTV's bundled example data is 19-line
v1.0, against a 20-coefficient evaluator: a real trap if you skip counting.

**Units.** OpenPTV2 works in millimetres (pixel pitch in mm, lab coordinates in mm). proPTV
examples often use a unit cube — fine for a benchmark, but your *real* import must use your
lab coordinates in mm and your real pixel pitch, or every length downstream silently carries
the wrong unit.

## 2. If you have `markers_c{N}.txt` (preferred)

```bash
# (the shared demo calls them markerlist_c0.txt, ... — recognised too)
uv run python scripts/import_calibration.py --source points \
    --points-dir <dir with markers_c0.txt, markers_c1.txt, ...> \
    --num-cams 4 --imx 2560 --imy 2048 --pix 0.005 \
    --out cal_refined
```

`--imx/--imy` are your sensor size, `--pix` your real pixel pitch in mm. No volume bounds are
needed — the points are measurements. The seed pose is a DLT resection, which needs
non-coplanar points; proPTV multi-plane marker lists satisfy that, a single-plane list does not
(use section 3 then).

## 3. If you only have the Soloff files

```bash
uv run python scripts/import_calibration.py --source proptv \
    --model-dir <dir with c0/soloff_c0{x,y}.txt, c1/..., ...> \
    --volume xmin,xmax,ymin,ymax,zmin,zmax --grid 5,5,5 \
    --num-cams 4 --imx 2560 --imy 2048 --pix 0.005 \
    --out cal_refined
```

- `--volume` is **required** and never guessed: it is the lab region your Soloff polynomial
  was fitted on. Take it from the extents of your marker files (min/max `X Y Z` in
  `markers_c*.txt`), staying inside them. A cubic evaluated outside its fitted region
  diverges quietly and the refit will happily follow it — this is the main way this import
  goes wrong.
- Sensor size and pitch are not in the Soloff files; pass the real ones.
- `--no-refine` writes only the DLT seed fitted to the resampled points. `--source auto`
  recognises the `soloff_c*` layout and picks this door for you.

## 4. Example result: `cam1.ori` and `cam1.addpar` (shared demo rig)

The worked example rig for all three translation pages is the shared demo dataset
[proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15):
4 cameras, 800×800 px, 6 depth planes, 2166 marker points per camera, in a unit-cube lab
frame `[0,1]^3` (the demo's `parametersMultiPlane/ptv.par` pitch is 0.01 per lab unit, so
the numbers below are in lab units, not mm).

The demo ships marker lists rather than Soloff files, so the Soloff files for this example
were fitted from those marker lists exactly as proPTV's own `calibration.py` does
(per-axis least squares; fit RMS 0.04 px) and laid out as `c0/soloff_c0{x,y}.txt`, …,
`c3/soloff_c3{x,y}.txt` (20 coefficients each). Importing them back:

```bash
uv run python scripts/import_calibration.py --source proptv \
    --model-dir <fitted Soloff dir> --num-cams 4 \
    --volume=0,1,0,1,0,1 --grid 6,6,6 --imx 800 --imy 800 --pix 0.01 \
    --out cal_refined
# cam1: 216 points (resampled from .../c0/soloff_c0x.txt + .../c0/soloff_c0y.txt); DLT seed C=(5.5,-0.1,1.0) cc=30.951
# cam1: refined matched 216/216 RMS=1.7785px flags=cc+xh+yh+k1+k2+k3+p1+p2
# (all four cameras RMS 1.23-2.51px; cross-camera RCM median 0.0023)
```

`cal_refined/cam1.ori`:

```text
 5.44958271 -0.10112718  1.02721354
    0.84292320  1.38702889  0.72885871

     0.1363083 -0.1217048  0.9831622
     0.9906224  0.0073869 -0.1364282
     0.0093415  0.9925388  0.1215704

     -0.0036   0.0148
     30.9536

       0.000000000000000    0.000000000000000     1.000000000000000
```

`cal_refined/cam1.addpar` (one line: `k1 k2 k3 p1 p2 scx she`):

```text
-7.7355364469e-05 1.5551452872e-05 -6.4768924038e-07 -9.2566342133e-04 4.1909877737e-04 1.0000000000e+00 0.0000000000e+00
```

There is no line to compare against in the Soloff files — they contain no camera centre.
The first `.ori` line, the camera position `(5.450, -0.101, 1.027)`, is new information
created by the refit, which is why section 5 checks it through pairwise separations rather
than against a proPTV value. Cross-check on this rig: importing the demo marker lists
directly (`--source points`, see the MyPTV page) puts camera 1 at
`(5.458, -0.101, 1.028)` with `cc = 30.9847` — the Soloff door's centre differs by
0.008 lab units. The refit RMS (~1.8 px) is the cubic-vs-Brown family difference, not a
fit failure; the cross-camera RCM (median 0.0023 lab units) is the number to judge.
In your dataset these files live as `cal/cam1.tif.ori` / `.addpar` (renamed to your
image names).

## 5. Check the result before you track with it

The command prints per-camera reprojection RMS of the refit, a cross-camera ray-convergence
miss (RCM) and the pairwise camera separations.

- A Soloff cubic and OpenPTV2's pinhole-plus-distortion model are different families, so the
  refit RMS will generally **not** be near zero — that alone is not a failure. Judge it on
  RCM and on the separations.
- **Pairwise separations are the strong check** when proPTV gives you no camera centres to
  compare with: `|C_a − C_b|` is frame-invariant, so compare the imported separations with
  the physical rig (tape measure between camera mounts). If they disagree, stop.
- Inside the fitted volume the imported calibration should be as good as the Soloff fit was;
  outside it, do not trust it at all. See [course page 8](../course/08-calibration.md) and
  [Calibration best practices](../calibration_best_practices.md).

## 6. Then track

Copy `cal_refined/camN.ori` and `camN.addpar` into your dataset's `cal/` folder (renamed to
match your images), set `num_cams`, sensor size, pixel size and refractive indices in the
parameters YAML, and follow the [course](../course/index.md) from page 4.

Note: proPTV's `origin_*.txt` benchmark files are ground-truth particle data, not a
calibration — `scripts/adapt_proptv_dataset.py` converts those benchmark cases for tracker
comparison, which is a different job from this page.

## If it did not work

| You see | Cause | What to do |
|---|---|---|
| coefficient count error | file is neither 19 nor 20 lines | check you pointed at the `x`/`y` pair of one camera, one float per line |
| `only N resampled points inside the image` | `--volume` mostly outside a camera's view | shrink the volume to the marker extents |
| RMS modest but separations look wrong | units mismatch (e.g. unit cube vs mm), or volume extrapolated | fix the units first; then the volume |
| RCM grows towards the volume edges | polynomial extrapolation, or the refit family reaching its limit | shrink `--volume` to the fitted region; if you need the edges, re-calibrate with points there |

Coming from a different package? [OpenPTV2 for MyPTV users](openptv2-for-myptv-users.md) ·
[OpenPTV2 for pyOpenLPT users](openptv2-for-pyopenlpt-users.md) ·
[OpenPTV2 for pycalib users](openptv2-for-pycalib-users.md)
