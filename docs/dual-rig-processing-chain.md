# Worked example: from bubble images to merged trajectories of two rigs

The processing chain of the barrel rig dataset (two rigs of four cameras,
helium-filled soap bubbles, 10 fps), after calibration
([4-camera case study](plate-calibration-worked-example.md)). Each step is a
generic library function; the scripts in `scripts/plate_rigs/` only add the
The example rig specifics (folders, camera groups, shards, barrel geometry).

| step | generic code | the example rig script | settings (parameter file of the rig) |
|---|---|---|---|
| 1. bubble detection + correspondences | `openptv2-batch --mode sequence`, detection `bubble` | — | `bubble_detection:`, `background:`, `criteria:` |
| 2. re-correspondence with the current calibration, from the stored detections | `openptv2.recorrespond` (`load_parameters`, `stored_frames`, `correspond_frame`, `write_store`) | `correspond_fulldiam.py` (one process per shard) | `ptv:`, `criteria:`, `cal_ori:` |
| 3. tracking | `openptv2.plugins.two_phase_tracking.track_store` (what the `two_phase` plugin runs) | `assemble_track.py` (merges the shards into `res/run_fulldiam.zarr`) | `track:` |
| 4. cleaning | `openptv2.storage.linkage_arrays.read_linkage_arrays`, `openptv2.reconnect.reconnect_pieces`, then `flowtracks.clean.clean_trajectories` (postptv) | `build_postptv_clean.py` | `postptv_clean:` (every value printed with its source) |
| 5. merging the two rigs | `flowtracks.merge` (postptv): rigid map from common bubbles, overlaps, duplicates | `merge_dual_rig.py` (rotations to try, barrel frame and walls, output layout) | command line (`--dup-mm`, `--keep-duplicates`) |
| 6. movie | `flowtracks.graphics.animate_trajectories_3d` (postptv) | `make_barrel_movie.py` (view, colour bar, barrel rims) | `plate.yaml` (barrel size) |

Nothing is set inside the scripts: the camera model, the tracker gates and
every cleaning value come from the rig's `parameters_Run1.yaml`.

## Running it

One rig, steps 1-4, with the runner kept in the dataset folder (it refuses to
overwrite existing results), then the merge:

```bash
bash claude_work_2026-10-10/pipeline/full_pipeline_tuned.sh 14
bash claude_work_2026-10-10/pipeline/full_pipeline_tuned.sh 58
uv run python scripts/plate_rigs/merge_dual_rig.py \
    --clean run_fulldiam_clean.zarr --out merged_fulldiam.zarr
```

`flowtracks.clean` and `flowtracks.merge` come with flowtracks >= 1.7.0 (postptv),
which openptv2's environment installs.

## The two rigs

Each rig is calibrated in its own frame (the front and back faces of the
plate). The merge measures the map from rig 5-8 to rig 1-4 from bubbles both
see in the same frame: a 180° turn about the vertical and an offset of about
(−1.1, 0.6, 8.9) mm, from 12,364 bubble pairs. Rig 5-8 trajectories that share
same-frame points (closer than 20 mm) with an at least as long rig 1-4
trajectory are duplicates; the merged store keeps the longer copy, or with
`--keep-duplicates` keeps both and marks them in `track_info`.

## Long, correct, smooth trajectories (2026-12)

Settings and tools that took the merged result from 4,082 jumps (a point more
than 10 mm off the line its neighbours draw) to none, with more points on long
jump-free tracks (1.54 M → 1.82 M). The measurements behind each choice are in
the plan [two-rig best trajectories](plans/2026-12-17-two-rig-best-trajectories.md).

**Tracker (step 3).** In the rig's tracking YAML:

```yaml
track:
  direction: both     # track forward and backward, keep the better links
  confirm_tol: 12.0   # two-hop confirmation [mm]; two_phase turns it on by
                      # default only for small search boxes
```

Against the other rig, this removed 95 % of the switches to another bubble.

**Cleaning (step 4).** `build_postptv_clean.py` has two new kinds of options:

- `--despike K`: before cleaning, a point farther than max(K σ,
  `--despike-min-mm`) from the cubic through its 4 + 4 neighbours is put back
  on that cubic (`bench/despike.py`). We used K = 6.
- Every `flowtracks.clean.CLEAN_DEFAULTS` key is an option. The safe-joining
  keys `--stitch-fit-mm 5 --stitch-unique 1 --jump-mm 10` need the postptv
  version that has them (`stitch_fit_mm`, `stitch_unique`, `jump_mm`; see
  postptv's README, "Cleaning tracker output").

```bash
uv run python scripts/plate_rigs/build_postptv_clean.py RIGDIR --params RIG_YAML \
    --fps 10 --store run.zarr --out run_clean.zarr \
    --despike 6 --stitch-fit-mm 5 --stitch-unique 1 --jump-mm 10
```

**Checks without ground truth** (`bench/`, each with usage in its docstring):

| tool | what it measures |
|---|---|
| `track_quality.py STORE ...` | smoothness: second difference at every point, jumps (> `--jump-mm`) per 1000 points, share of points on a track with a jump, points on jump-free tracks of 50+ frames |
| `cross_rig_links.py --b B_STORE A_STORE ...` | wrong links: where both rigs see a bubble, a link of rig A must land on rig B's track of the same bubble. `--lag L` checks steps t → t+L, which catches a wrong join across a gap |
| `despike.py` | the despike step above, as a function (used by `build_postptv_clean.py`) |
| `fuse_rigs.py` | one position per bubble from the cameras of both rigs (6–8 rays). Measured only; not used in the result: it lowers the noise of the shared bubbles but leaves a step where a track enters or leaves the shared region |

**3D animation** (`bench/trajectory_web_viewer.py` + template
`trajectory_web_viewer.html`). It writes one web page that plays all the
trajectories of a store, with fading tails, in WebGL; no library is needed.
You can turn, zoom and pan the view, and colour the tracks by speed, by
vertical velocity, or by rig. `--cylinder R H` draws a cylindrical chamber (mm,
in the store's frame). The output is `NAME.html`, with the data inside (open it
by double-click, or mail it), plus `index.html` with the data beside it, for a
web server.

```bash
uv run python bench/trajectory_web_viewer.py merged.zarr OUT_DIR \
    --title "Bubble trajectories" --min-len 10 --fps 10 --cylinder 3575 3580
```

## Whole chamber depth (2026-12-18)

Earlier runs limited the observed volume to ±1500 mm in x and depth (z), but
the chamber radius is 3575 mm: each rig matched only the near half of its view,
and the self-calibration was fitted on bubbles near the centre only (the plate
pitch error grew with depth to 0.9 mm). The rigs face each other along z (rig
1–4's cameras at z ≈ +3000 mm, rig 5–8's at z ≈ −3000 mm), so the limits
must be one-sided. Symmetric ±3700 limits put the cameras inside the volume,
and matching then loses 90 % of the points.

| rig | `X_lay` | `Zmin_lay` | `Zmax_lay` |
|---|---|---|---|
| 1–4 | ±3700 | −3600 | +2000 |
| 5–8 | ±3700 | −2000 | +3600 |

**1. Self-calibration input.** Re-match the detections already stored with the
wide limits and track them (no image is read):

```bash
uv run python bench/rematch_targets.py RIG_A/STAGE2.yaml RIG_A/res/run.zarr RIG_A/selfcal_fullz \
    --first 1901 --last 2100 --x-lay 3700 --zmin -3600 --zmax 2000
uv run python bench/rematch_targets.py RIG_B/STAGE2.yaml RIG_B/res/run.zarr RIG_B/selfcal_fullz \
    --first 1901 --last 2100 --x-lay 3700 --zmin -2000 --zmax 3600
```

**2. All eight cameras together.** The start is the previous 8-camera fit (rig
B already in rig A's world, so the join is the identity):

```bash
uv run python bench/two_rig_selfcal.py RIG_A/selfcal_fullz RIG_B/selfcal_fullz \
    --plate-a RIG_A/cal/labelled_all_frames.npz --plate-b RIG_B/cal/labelled_all_frames.npz \
    --join RIG_B/cal_selfcal_8cam/rig_join.json --cal-a RIG_A/cal_selfcal_8cam --cal-b RIG_B/cal_selfcal_8cam \
    --first 1901 --last 2100 --free-cc --edge-px 5 --ext-sigma-scale 10 --rescale-pitch \
    --out-a RIG_A/cal_selfcal_8cam_fullz --out-b RIG_B/cal_selfcal_8cam_fullz --json fit.json
```

`--free-cc` frees the focal lengths. That halves the residuals, but it shrank
the whole scene by 0.37 %: bubbles carry no scale. `--rescale-pitch` puts it
back. It scales the camera positions so that rig A's reference plate has its
nominal pitch, then re-anchors. A tighter plate prior did not hold the scale,
and fixing the focal lengths loses most of the gain.

On frames the fit never used:
- the residuals went from 0.31–0.53 px to 0.13–0.16 px;
- the distance between the two rigs' copies of a bubble went from 2.57 mm to 1.04 mm;
- the pitch error by depth went from up to 0.89 mm to at most 0.11 mm.

**3. Processing.** Each rig gets a new stage-2 YAML: the new cameras and the
limits above. Leave the stage-1 plate YAML as it is. Run the YAML with
`openptv2-batch YAML 1901 2400`.

If one camera's image of a frame is damaged, the batch stops there. In that
case:
1. detect the frames on each side of it with `--mode sequence`;
2. detect the damaged frame with `bench/detect_frame_blind_camera.py YAML FRAME CAM`;
3. match it with `--mode match`;
4. track the whole range with `--mode tracking`.

**4. Cleaning, merging, animation.** Cleaning and merging are the same as
above (`--despike 6 --stitch-fit-mm 5 --stitch-unique 1 --jump-mm 10`, then
`merge_dual_rig.py`). Two animations come from the merged store:

```bash
uv run notebooks/two_rig_setup_animation_marimo.py --store MERGED.zarr
```

That command writes `trajectories_animation.html` (Plotly, with a play button
and frame slider, a sample of the tracks) and `trajectories_animation.mp4`
(PyVista, every track) next to the store.

Against the ±1500 run:
- points deeper than 1500 mm rose from 0.7 % to 18.7 %;
- merged points per frame rose from 3,924 to 5,409;
- the spread of the two rigs' copies of a bubble fell from 1.04/0.88/1.55 mm to 0.48/0.29/0.65 mm (x/y/z);
- there are still no jumps;
- the share of wrong links found by the cross-rig check is unchanged.
