# OpenPTV2 for pyOpenLPT users

**You have:** a rig calibrated in [pyOpenLPT](https://github.com/Shiyong-Tan/pyOpenLPT) (OpenLPT) —
camera files `cam1.txt`, `cam2.txt`, … from its wand/plate calibration GUI, in one of its three
models: `PINHOLE`, `POLYNOMIAL`, or the refractive `PINPLATE`.
**You want:** the same rig as OpenPTV2 camera files (`cal/camN.tif.ori` + `.addpar`), ready to track with.
**Time:** 10 minutes. **Tested:** the reader and projections were checked against pyOpenLPT's own
`Camera.cpp` logic (including a vector-Snell ray trace for `PINPLATE`), and the import was run on
pyOpenLPT's bundled test cameras (imported centres reproduce the files' own `tvec_inv` values at
~0.0002 px RMS there). The worked example in section 4 uses the shared demo dataset
[proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15),
the same rig as the other two pages in this series.

pyOpenLPT's pinhole files look like OpenCV's (`K`, distortion, `rvec`/`R`, `tvec`), but with
two traps for a coefficient-by-coefficient conversion: shipped files carry a **negative
`fy`**, and `PINPLATE` files encode a whole refractive plate stack. The import therefore does
what the rest of this series does — evaluate pyOpenLPT's own forward projection on a grid over
your volume, then let OpenPTV2 fit its physical model to those pixel observations. The signs
and the refraction are preserved exactly, because the pixels are.

## 1. What translates to what

| pyOpenLPT | OpenPTV2 | Notes |
|---|---|---|
| `K` (`fx fy cx cy`) | `cc`, principal point | `fy` is often negative in shipped files — do not "fix" the sign by hand; resampling keeps the pixels right |
| distortion coefficients (4/5/8/12) | `k1 k2 k3 p1 p2` | OpenCV order; rational/thin-prism terms beyond OpenPTV2's model are absorbed by the refit inside the volume |
| `R`, `tvec` | camera position `x0 y0 z0` + angles | the file's `tvec_inv` *is* the camera centre; compare the imported pairwise separations against it |
| `# Image Size: (n_row, n_col)` | `imy, imx` | note the order: **rows first** here (MyPTV's `resolution` is the opposite order) |
| `POLYNOMIAL` power tables | — (evaluated, then refitted) | each row is `coeff · X^pX · Y^pY · Z^pZ`; the reference planes only matter for pyOpenLPT's inverse, not for this import |
| `PINPLATE` plane point/normal, refractive index array, plate widths | glass interface (approximately) | see section 3 before touching `--mmp` |

## 2. Import

```bash
uv run python scripts/import_calibration.py --source pyopenlpt \
    --model-dir <dir with cam1.txt, cam2.txt, ...> \
    --volume xmin,xmax,ymin,ymax,zmin,zmax --grid 5,5,5 \
    --pix 0.005 \
    --out cal_refined
```

- The sensor size comes from the files; `--imx/--imy` only override it.
- `--pix` (your real pixel pitch in mm) is still required: it sets the printed `cc = fx · pix_x`.
  The projections and RMS do not depend on it, but downstream quantities expect a physical pitch.
- `--volume` is required and never guessed. Take it from the region your wand/plate calibration
  actually covered (the calibrated points' lab extents), staying inside it — a polynomial model
  extrapolated outside diverges quietly. `--no-refine` writes only the DLT seed fitted to the
  resampled points. `--source auto` recognises the `# Camera Model` header.

## 3. Refractive (`PINPLATE`) calibrations: read this before `--mmp`

`PINPLATE` resampling traces the real ray through your plate stack (scalar Snell solve,
farthest→nearest indices and widths as written in the file), so the resampled pixels include
the refraction exactly as pyOpenLPT projects them.

What happens next is your choice:

- **Default (air refit, no `--mmp`):** OpenPTV2's pinhole-plus-distortion model absorbs the
  refraction into its distortion terms. The result is faithful **inside the volume** and is
  the safe default — the same status as any imported air calibration.
- **`--mmp n1,n2,n3,d`:** deliberately refit through OpenPTV2's own multimedia (glass)
  interface instead. Only do this if you understand the stack you are declaring: a foreign
  calibration shot through water has already absorbed refraction into its terms, so switching
  indices on afterwards double-counts it. And OpenPTV2's interface model is a *single* glass
  plate between two media — a multi-plate `PINPLATE` stack cannot be represented exactly,
  only approximated.

When in doubt, import in air first, check section 5, and only then experiment.

## 4. Example result: `cam1.ori` and `cam1.addpar` (shared demo rig)

The worked example rig for all three translation pages is the shared demo dataset
[proPTV_OpenPTV_MyPTV_Test_case_1024_15](https://github.com/alexlib/proPTV_OpenPTV_MyPTV_Test_case_1024_15):
4 cameras, 800×800 px, 6 depth planes, 2166 marker points per camera, in a unit-cube lab
frame `[0,1]^3` (the demo's `parametersMultiPlane/ptv.par` pitch is 0.01 per lab unit, so
the numbers below are in lab units, not mm).

The demo ships no pyOpenLPT files, so for this example camera files in pyOpenLPT
`PINHOLE` format (negative `fy`, sectioned text, as in pyOpenLPT's own test cameras)
were written from the demo calibration imported from its marker lists (see the MyPTV
page), and then imported back:

```bash
uv run python scripts/import_calibration.py --source pyopenlpt \
    --model-dir <pyOpenLPT-format files> --num-cams 4 \
    --volume=0,1,0,1,0,1 --grid 6,6,6 --pix 0.01 \
    --out cal_refined
# cam1: 216 points (resampled from .../cam1.txt); DLT seed C=(5.5,-0.1,1.0) cc=31.024
# cam1: refined matched 216/216 RMS=0.0703px flags=cc+xh+yh+k1+k2+k3+p1+p2
# (all four cameras RMS 0.05-0.38px; cross-camera RCM median 0.0003)
```

`cal_refined/cam1.ori`:

```text
 5.46460187 -0.10220743  1.02838697
    0.84141457  1.38682860  0.73032534

     0.1362764 -0.1220360  0.9831256
     0.9906270  0.0074496 -0.1363915
     0.0093208  0.9924977  0.1219073

     -0.0001   0.0008
     31.0236

       0.000000000000000    0.000000000000000     1.000000000000000
```

`cal_refined/cam1.addpar` (one line: `k1 k2 k3 p1 p2 scx she`):

```text
1.9382246692e-04 -6.7880534358e-06 -1.7256700408e-07 -8.7121946018e-04 3.7047824707e-04 1.0000000000e+00 0.0000000000e+00
```

The imported centre `(5.465, -0.102, 1.028)` differs from the marker-list import it was
written from by 0.007 lab units, and `cc = 31.0236` against its `30.9847` — the small
residual is the known distortion-centre difference between the two model families, not
a format error. That this round-trip is faithful is the point of the exercise: the
negative-`fy` files project to the same pixels, and the importer never had to care
about the sign. (On pyOpenLPT's own bundled test cameras, whose files are natively
pinhole with zero distortion, the same import lands at RMS ~0.0002 px.) In your dataset
these files live as `cal/cam1.tif.ori` / `.addpar` (renamed to your image names).

## 5. Check the result before you track with it

The command prints per-camera reprojection RMS, a cross-camera ray-convergence miss (RCM) and
the pairwise camera separations.

- For `PINHOLE` files the RMS should come back very small: the two model families are the
  same, so a large RMS means a wrong volume, a wrong pitch/sensor assumption, or a file
  parsing problem — investigate, do not just accept it.
- For `POLYNOMIAL` and refractive files a modest RMS is expected (different model family);
  judge on RCM and separations.
- **Pairwise separations are the strong check:** they are frame-invariant, and pyOpenLPT files
  carry their own camera centres (`tvec_inv`) to compare against directly.

See [course page 8](../course/08-calibration.md) and
[Calibration best practices](../calibration_best_practices.md).

## 6. Then track

Copy `cal_refined/camN.ori` and `camN.addpar` into your dataset's `cal/` folder (renamed to
match your images), set `num_cams`, sensor size and pixel size in the parameters YAML, and
follow the [course](../course/index.md) from page 4. If you imported a refractive rig in air,
keep the refractive indices in the YAML at air values too — the refraction is in the
distortion terms now (section 3).

## If it did not work

| You see | Cause | What to do |
|---|---|---|
| `only N resampled points inside the image` | `--volume` mostly outside a camera's view | shrink the volume to the calibrated region |
| RMS large on a `PINHOLE` file | wrong `--pix`/sensor override, or the volume extends where the foreign fit had no data | drop `--imx/--imy` overrides (the file's size is right); shrink the volume |
| points mirror-flipped vs your images | a sign was "fixed" by hand somewhere, or image size order swapped | re-import untouched; check `(n_row, n_col)` vs `(imx, imy)` in your YAML |
| refractive rig tracks well in the centre, badly at the edges | air-refit absorption reaching its limit, or `--mmp` double-counting | stay inside the fitted volume; remove `--mmp` unless you declared the real stack deliberately |

Coming from a different package? [OpenPTV2 for MyPTV users](openptv2-for-myptv-users.md) ·
[OpenPTV2 for proPTV users](openptv2-for-proptv-users.md) ·
[OpenPTV2 for pycalib users](openptv2-for-pycalib-users.md)
