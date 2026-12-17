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
