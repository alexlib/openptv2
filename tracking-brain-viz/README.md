# Tracking Brain Viz — see how the tracker thinks, in image space

Rarely-used debug tool. Rebuilds the old GUI flow
(`Tracking → Debugging with display`, see
`docs/tutorials/tracking_debug_visualization.md`):
click a tracer → zoom window around it over 3–4 frames → candidates →
the tracker's choice.

Standalone marimo + plotly project (no Qt/chaco/TraitsUI):

```bash
uv run marimo run tracking-brain-viz/brain_viz.py
```

Every figure is plotly: zoom, pan, hover values. One focus state —
frame `t`, 3D particle row, neighbourhood `radius_mm` — drives all panels:

* **Row 1 — same 3D particle in all 4 cameras.** Crop around the particle +
  its 3D neighbours (KD-tree ball in mm, so the crop is the *same physical
  neighbourhood* everywhere). Titles show `3D:<row>/t:<tid>` = global 3D id
  + local camera id; `-1` / "not seen in this cam" is honest missing data.
* **Row 2 — zoomable 3D cloud.** Full cloud blue, neighbours orange,
  selected red diamond. Checkbox zooms axes to the same neighbourhood;
  uncheck for full-cloud context. Answers "real clump or projection accident?".
* **Row 3 — t…t+3 strip** in one camera: linkage anchor (cyan cross),
  pixel gate (dashed), kept candidate green, rejected red, plus a decision
  table (`tid, dx, dy, dist_px, chosen`) per frame.

## Link interrogation (the "why")

For step `f → f+1` of the picked particle, below the timeline:

* prediction = constant velocity (`2·pos[f] − pos[f−1]`, or `pos[f]` cold);
* choice set = every `f+1` row inside the `radius_mm` gate, ranked by
  distance to prediction, with per-camera 2D displacements and
  multi-camera frequency (the old `quali`);
* `verdict` per candidate from the **stored** linkage: `WINNER`,
  `stolen by 3D:<row>` (prev-pointer owned elsewhere), `free`;
* before/after crops in the decision cam: diamond at `f`, numbered
  candidates at `f+1` (green / red / gray).

Tracker-agnostic: no engine is re-run, the stored `ptv_is` linkage is read
as-is. Two-phase cost replay (leaf costs + Hungarian component) plugs into
the same table when calibrations are wired up.

## Interaction model (after the original `ptv.tcl`)

Borrowed from [`3dptv/ptv.tcl`](https://github.com/3dptv/3dptv/blob/master/ptv.tcl)
+ `src_tcl/display.tcl` / `draw.tcl` + `src_c/mousefunction.c`:

* **Anchor + synced zoom** — old "Zoom corr" (middle mouse in cam 1 recentered
  all cams via epipolar geometry at one factor). Here the anchor is a picked
  particle and the sync is a correspondence lookup (same result, no geometry
  needed); one `zoom` preset (`1x/2x/4x/8x/16x`) frames all 4 crops.
* **Snap to nearest detection** — old right-click `nearest_neighbour_geo`:
  give approximate pixels in the anchor cam, we snap to the nearest target
  within tolerance and resolve its 3D row. Typed row is the fallback.
* **Feature readout** — old `printf "%d %d %d %d" pnr/n/nx/ny/sumg`: the path
  line prints tid, pixels, shape counts, grey sum, 3D position, chain.
* **Per-cam colors** (yellow/green/red/blue) echo the old epipolar palette.

## Synced zoom

`radius_mm` is the sync: one slider re-frames all 4 crops *and* the 3D axes
to the same mm-ball. Each plotly panel stays freely zoomable on top.

## Data contract

* **Overlays** come from zarr: `targets/cam_{c}/frame_{f:06d}}`
  `(N,8)` = `[pnr, x, y, n, nx, ny, sumg, tnr]`,
  `correspondences/frame_*` = `(N, 3+C)` 3D pos + per-cam target ids,
  `linkage/ptv_is/frame_*` = `prev/next/pos` (row ids are per-frame array rows).
* **Pixels** come from disk (raw images are NOT in zarr):
  `img_dir/cam{cam}.{frame}` (extensionless TIFF in `test_data/*`).
* Defaults point at `test_data/test_cavity/run.zarr` + `test_data/test_cavity/img`.

## Layers (all toggleable)

`image | target ids | linkage arrows | gate + candidates | chosen link`

View 1 = full frame, one camera, selected particle circled.
View 2 = zoom strip `t … t+3`: crop around the tracer (followed through
linkage `next` pointers), pixel gate circle, candidates numbered,
winner green / losers red.
View 3 = decision table: per candidate `dx, dy, dist_px, chosen`.

Note: the image-space gate here is a pixel-radius *approximation* of the
tracker's 3D gate — it shows *what the tracker had to choose between*,
not the tracker's internal search volume. Pair with
`notebooks/two_phase_link_lab.py` (synthetic, exact 3D gate + cost matrix)
when a verdict needs the algorithm-level "why".
