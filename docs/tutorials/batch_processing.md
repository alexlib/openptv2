# Tutorial: Command-Line Batch Processing with OpenPTV2

Batch processing runs the Cython 3 engine headlessly — ideal for large datasets, overnight runs, or clusters.

---

## CLI Command Structure

```bash
uv run openptv2-batch <experiment_directory_or_yaml> <first_frame> <last_frame> [options]
```

### Key Positional Arguments:
* `<experiment_directory_or_yaml>`: Directory or `.yaml` (e.g., `parameters_Run1.yaml`). Directory auto-selects first YAML.
* `<first_frame>`, `<last_frame>`: Inclusive frame range.

### Major Optional Flags:
* `--mode <both|sequence|tracking>`:
  * `both` (Default): Full pipeline → `res/run.zarr` (targets, correspondences, linkage, trajectories)
  * `sequence`: Detection + correspondence only → `correspondences/` + `targets/`
  * `tracking`: Tracking only → reads existing `correspondences/`/`targets/` → writes `linkage/` + `trajectories/`/`traj` via `seal`
* `--track3d`: the same as `--tracker fast_3d`.
* `--detection <name>` / `--correspondence <name>` / `--tracking-plugin <name>`: another method for a stage (`default`, `bubble`, `two_phase`, `fast_3d`, …); `--mode detect` or `--mode match` runs one of the first two alone. An old `--sequence-plugin` name is translated to its detection. A splitter dataset needs no plugin: its YAML has `ptv.splitter: true` and the standard detection splits each frame:
  ```bash
  uv run openptv2-batch test_data/test_splitter 1000001 1000002 --tracker fast_3d
  ```
  See [Plugins tutorial](plugins.md).
* `--output <name>`: the store the run writes, saved in the YAML as `output.store`. A bare name goes under `res/` (`bench.zarr` → `res/bench.zarr`); a path is relative to the YAML's folder. A new store starts empty, so run both steps into it:
  ```bash
  uv run openptv2-batch <exp>/parameters_Run1.yaml 1 50 --mode both --tracking-plugin two_phase --output bench_two_phase.zarr
  # res/run.zarr is left alone; the YAML now names res/bench_two_phase.zarr
  ```
  Python API: `main(yaml, 1, 50, mode="both", tracking_plugin="two_phase", output="bench.zarr")`.

  To track several YAMLs from one store's correspondences without running the sequence step again, give each YAML `input: {store: res/run.zarr}` and run `--mode tracking --output <its own>.zarr`: each tracking run copies the correspondences and targets into its own store first, and `res/run.zarr` is only read. A tracking run whose store (or input store) lacks the correspondences of some frames stops and names them.

**Command-line values are written into the YAML.** A value given on the command line that differs from the YAML — `--tracker`/`--tracking-plugin`, `--direction`, `--holistic-rounds`, `--shared-correction`, `--align-4cam`, `--sequence-plugin`, `--output`, the frame range — is written into the YAML before the run, so the file always describes the results it last produced. Each change is printed, and `run_log.jsonl` keeps the old and new values and the file's previous text. `--mode`, `--workdir` and the number of processes are only logged. To keep a YAML as it is, run with a copy of it.

---

## Guided Walkthrough: Cavity Flow Dataset

### 1. Identifying the Frame Range

`test_data/test_cavity/parameters_Run1.yaml`:
```yaml
sequence:
  first: 10001
  last: 10004
```

### 2. Standard Tracking Mode (`--mode tracking`)

Run tracking only using pre-existing zarr correspondences:

```bash
uv run openptv2-batch test_data/test_cavity 10001 10004 --mode tracking
```

#### Expected Output:
```text
Starting batch processing with YAML file: .../parameters_Run1.yaml
Frame range: 10001 to 10004
Running tracking plugin: default
track3d step: 1, curr: 672, next: 699, links: 447
...
Sealed: {'n_trajectories': 1148, 'n_rows': 3121, 'n_dropped': 0}
Batch processing completed successfully
```

All results in `res/run.zarr` (`correspondences/`, `linkage/ptv_is/`, `trajectories/`, `traj/`). Inspect via `zarr.open_group("res/run.zarr")` (`docs/zarr-hdf5-storage.md`). `seal` (`src/openptv2/storage/seal.py:73`) builds flat `trajectories` + index `traj` with `min_trajectory_length` filtering (default 5, set in `track:`).

### 3. Full Pipeline Mode (`--mode both`)

```bash
uv run openptv2-batch test_data/test_cavity 10001 10004 --mode both
```

> Requires tuned `targ_rec`/`detect_plate` thresholds — use GUI (`uv run pyptv`) first.

---

## Benefits of Single-Engine Batch Mode
1. **Headless** — no GUI/X11, runs over SSH/Docker.
2. **C-compiled** — Cython 3 loops at C speed.
3. **Reproducible** — YAML is the sole provenance; `res/run.zarr` + `seal` with `source_hash` memoization.

## Viewing Trajectories

```python
import zarr, numpy as np

root = zarr.open_group("res/run.zarr", mode="r")
traj = root["traj"]
ln = np.asarray(traj["length"])
fr = np.asarray(traj["first_row"])
top = np.argsort(ln)[::-1][:100]
for tid, fr_i, ln_i in zip(np.asarray(traj["trajid"])[top], fr[top], ln[top]):
    pts = np.asarray(root["trajectories/pos"][fr_i : fr_i + ln_i])  # [m]
```

Or `notebooks/marimo_trajectory_viewer.py` (plotly, top-N longest).

See also `docs/zarr-hdf5-storage.md` (copying to Dropbox) and `docs/tracking_guide.md`.
