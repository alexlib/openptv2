# Cloud-like batch deployment (headless, no GUI)

For running the tracking/sequence pipeline on a server or in a container —
fast to deploy, no Qt, no display. The engine is the compiled Cython 3 runtime
with OpenMP kernels; that is where the performance comes from.

## Install (one command)

The cloud profile is the **default** install (no GUI extras). Use a
non-editable install so the compiled kernels land in `site-packages` and the
source tree is not needed at runtime:

```bash
uv venv --python 3.14t /opt/venv          # or 3.11–3.13; 3.14t = free-threaded
VIRTUAL_ENV=/opt/venv uv pip install .
```

This pulls **18 packages** (numpy, scipy, scikit-image, pydantic, pyyaml,
imageio, traits, cython + deps) and compiles the extensions in ~7 s. No Qt,
chaco, PySide6, or matplotlib. Verify:

```bash
/opt/venv/bin/python -c "import openptv2; print(openptv2.get_runtime_info())"
# {"engine": "cython3-pure-python", "compiled": true, "package": "openptv2"}
```

## Run a batch

`openptv2-batch` takes a YAML parameter file (frames default to its `sequence`
section) or an experiment directory:

```bash
openptv2-batch /data/exp1/parameters_Run1.yaml            # frames from YAML
openptv2-batch /data/exp1/parameters_Run1.yaml 10001 10004  # explicit range
openptv2-batch /data/exp1 --mode both                     # dir; both=seq+track
```

`--mode {both,sequence,tracking}` selects the steps; `--track3d` is the same as
`--tracker fast_3d`. Output (`ptv_is.*`, `rt_is.*`, `added.*`) is written to the
experiment's `res/` directory. The run is verbose by default — per-frame
correspondences and per-step tracking links/lost are printed to stdout.

With no plugin flags, the runner uses the `plugins.selected_*` selection
saved in the experiment YAML by the GUI — the YAML alone fully describes
the run, so a GUI-tuned splitter experiment needs nothing extra:

```bash
openptv2-batch /data/exp1/parameters_Run1.yaml 1000001 1000002
```

`--sequence-plugin`/`--tracking-plugin` override that selection — for
example, an image-splitter dataset that multiplexes four views onto one
sensor (its YAML has `ptv.splitter: true`, so the standard sequence splits
each frame):

```bash
openptv2-batch /data/exp1/parameters_Run1.yaml 1000001 1000002 --tracker fast_3d
```

In splitter mode the multiplexed frame is split into per-camera views in
memory (nothing intermediate is written to disk) and detection + stereo
matching run in the same process — this also holds per worker in the
parallel runner (`python -m openptv2.batch.pyptv_batch_parallel <yaml>
<first> <last> <n_processes>`), which splits the frame range into chunks.

### Command-line values are written into the YAML

The YAML is the run's only source of truth. A command-line value that differs
from the YAML — `--tracker`/`--tracking-plugin`, `--direction`,
`--holistic-rounds`, `--shared-correction`, `--align-4cam`,
`--sequence-plugin`, `--output` (`output.store`; a bare name goes under
`res/`), the frame range — is written into the YAML before the run, once, by
the parent process (never by parallel workers). The GUI then opens the YAML as
the run left it; a GUI that already had it open asks, before it next saves
it, whether to overwrite the file or reload it. The GUI saves the YAML before
every run, so a GUI run also follows the file. A YAML that would change but can't be written stops the run;
run with a copy to keep a file as it is. `--mode`, `--workdir` and the number
of processes are logged, not written.

### Stores shared by several YAMLs

Each YAML names its store in `output.store` (default `res/run.zarr`). Two
YAMLs naming the same store share it: a run writes over a store whose last
run followed another YAML with a warning naming that YAML, and the run log
records it (`store_written_by`). To keep results apart, give each YAML its own
store (`--output`).

A tracking run (`--mode tracking`) needs the correspondences of every frame it
tracks: a store that lacks some stops the run, naming the frames. To track
several YAMLs from one store's correspondences, for example to compare
trackers, give each of them `input: {store: res/run.zarr}`: its tracking run
copies that store's targets and correspondences into its own store first,
then tracks there; `res/run.zarr` is only read. A YAML with `input.store`
runs no sequence step of its own.

A sequence run removes the store's tracking results first (all linkage, the
aligned positions, the trajectory cache), since they would point into the new
correspondences; a tracking run removes its own earlier linkage first. What a
run removed is printed and logged.

### The run log

Every run — batch, parallel batch, a GUI button, or a script calling the plugin
loader — appends two JSON lines to `run_log.jsonl` in the YAML's folder: a
`started` line before anything runs and a `finished` (or `failed`, with the
error) line after, sharing one `run_id`. The started line holds the command,
the YAML path and SHA-256 (before and after the command line's values were
written, each changed key with its old and new value, and the previous YAML
text when it changed), the output store, frames, steps, plugins, versions,
and the SHA-256 of the calibration files (`.ori`, `.addpar`), background masks
and ROI polygons the run reads (images: name pattern and count). The log sits
outside the store, so it survives the store being overwritten; the store's own
run records carry the same `run_id` and input hashes. A run whose started line
can't be written does not run.

```bash
tail -n 2 /data/exp1/run_log.jsonl | python -m json.tool --json-lines
```

`default` and every other plugin name go through the same
`openptv2.plugins` loader — see `src/openptv2/plugins/` for the built-ins
(`bubble_sequence`, `contour_sequence`, `rembg_sequence`,
`rembg_contour_sequence`, the trackers) and docs/tutorials/plugins.md for how
to add your own. The old names `splitter_sequence`/`splitter_tracking` still
run (the standard sequence with `ptv.splitter: true`, and `fast_3d`).

## Free-threading (3.14t): measured, not assumed

The `test_cavity` demo (4 frames, sequence + tracking) on free-threaded
3.14.3, compiled Cython + OpenMP:

| Mode | Wall clock | CPU | Tracking result |
|------|-----------|-----|-----------------|
| GIL **on** (default) | **4.6 s** | 127% | particles 1195.0, links 772.3, lost 422.7 |
| GIL **off** (`PYTHON_GIL=0`) | 5.9 s | 200% | *identical* |

**Free-threading does not speed up this batch — it is ~25% slower.** The
kernels are OpenMP-parallel Cython driven by a single Python process; there is
no Python-level thread pool for a disabled GIL to unlock, so `PYTHON_GIL=0`
only adds interpreter overhead. Two consequences:

- The Cython modules **re-enable the GIL on import** (they didn't declare
  `Py_mod_gil` free-thread safety), printing a `RuntimeWarning`. (Since the
  `freethreading_compatible` directive was added, see the
  [free-threading guide](developer_guide/free_threading.md), a `cp314t` build keeps the GIL off.)
- To scale across cores, run **independent experiments/frame-ranges as separate
  processes** (multiprocessing / one container task per range). Separate
  processes don't share a GIL, so free-threading buys nothing there either.

Use the standard interpreter (or 3.14t at its default GIL-on behavior). Only
force `PYTHON_GIL=0` to experiment; revisit if the algorithms modules ever
declare free-threading safety.

## Docker

`Dockerfile.cloud` bakes exactly the install above (free-threaded 3.14t,
`uv pip install .`, no GUI) plus two demos: `test_cavity` at
`/demo/test_cavity` (default pipeline) and `test_splitter` at
`/demo/test_splitter` (exercises the built-in splitter plugins, proving
plugin support ships in this image with no extra data):

```bash
docker build -f Dockerfile.cloud -t openptv2-cloud .

# zero-data smoke test on the baked demo (default pipeline):
docker run --rm openptv2-cloud sh -c \
  "cp -r /demo/test_cavity /tmp/c && cd /tmp/c && \
   openptv2-batch parameters_Run1.yaml 10001 10004"

# zero-data smoke test of a non-default plugin (image-splitter dataset):
docker run --rm openptv2-cloud sh -c \
  "cp -r /demo/test_splitter /tmp/s && cd /tmp/s && \
   openptv2-batch parameters_Run1.yaml 1000001 1000002 --tracker fast_3d"

# your own data (mounted at /data):
docker run --rm -v "$PWD:/data" openptv2-cloud \
  openptv2-batch /data/<exp>/parameters_Run1.yaml <first> <last>
```

The image leaves the GIL enabled by default. Add `-e PYTHON_GIL=0` to force it
off (see the table above first).

## Several runs sharing one calibration

For an experiment that splits into multiple runs/workpieces on one shared
calibration -- folder layout, calibration-sharing checklist, YAML prep
(including the splitter frame-naming gotcha), and `scripts/run_pipeline_multi.sh`
for running them all -- see `docs/multi-folder-runs.md`.

Running these batches on Google Cloud (Cloud Batch / Cloud Run, GCS sync, the
sample-run quality gate and the parallel per-run dispatcher) is the job of the
separate `openptv-cloud` repository -- see its `docs/tutorials/` for setup.
