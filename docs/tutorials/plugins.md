# Tutorial: Sequence & Tracking Plugins

openptv2's detection/correspondence step ("sequence") and its tracking step
each run through a **plugin**: a small class that implements one method.
The core algorithm is itself a plugin named `default` — there is no separate
code path for "the real pipeline" versus "a plugin". Selecting a different
sequence or tracking plugin swaps out the processing strategy while
everything else (parameters, calibration, output files) stays the same.

This is useful for dataset-specific preprocessing — an image-splitter
camera, background removal, contour masking — without forking the core
pipeline.

---

## Built-in plugins

Shipped in `src/openptv2/plugins/`:

A run has three stages, and each is a plugin you can swap. Only the run store passes between them:

| Stage | Reads | Writes |
|---|---|---|
| detection | the images | particles (targets) per camera and frame |
| correspondence | the targets | matched points, 3D positions, ray miss distances |
| tracking | the above | trajectories (linkage) |

| Name | Stage | What it does |
| --- | --- | --- |
| `default` | detection | Threshold and size limits. Splits four-view splitter images when `ptv.splitter` is on (see the [4-view splitter tutorial](four_view_splitter/README.md)). |
| `bubble` | detection | Faint bubbles and glare points: local contrast, glare spots merged. Options in `bubble_detection:`. |
| `soap_bubble` | detection | The standard detector, then blobs closer than `soap_bubble.group_radius` (default 3 px) joined into one target: a faint spot the threshold cut in two. For soap bubbles after the [median background](../recipes/background.md). |
| `contour` | detection | Masks each frame to its largest smooth contour first. |
| `rembg`, `rembg_contour` | detection | Removes the background with [rembg](https://github.com/danielgatis/rembg) first; `rembg_contour` also writes the mask area per frame to `res/mask_areas.csv`. Requires `openptv2[rembg]`. |
| `existing` | detection | Detects nothing: match the particles already in the store. |
| `default` | correspondence | Epipolar matching with the `.ori` cameras and triangulation (`ptv.triangulation`, `ptv.shared_pass`, `ptv.light_check`). |
| `two_phase`, `trackcorr`, `fast_3d` | tracking | The three trackers ([trackers](../trackers.md)); `default` means the YAML's `track.tracker`. |

Old YAMLs are translated: `plugins.selected_sequence` becomes `selected_detection` (all old
sequence methods used the standard matching; `bubble_sequence` → `bubble`, and so on) and
`pft_version.Existing_Target: 1` becomes `selected_detection: existing`. The next save writes the
new keys. Since the other methods now go through the standard correspondence, they honour your
triangulation, shared-blob pass, light check and trajectory region, which their own copies ignored.

## Selecting a plugin

**Batch / cloud** (`openptv2-batch`): with no flags, the runner uses the
`plugins.selected_*` selection saved in the YAML — a GUI-tuned experiment
runs identically on a headless machine from the YAML alone:

```bash
openptv2-batch parameters_Run1.yaml 1000001 1000002
```

The `--detection` / `--correspondence` / `--tracking-plugin` flags override the YAML
selection when given, and `--mode detect` or `--mode match` runs one stage alone. The same applies to the parallel runner
(`openptv2.batch.pyptv_batch_parallel`), which processes frame chunks in
worker processes: in splitter mode each worker splits the multiplexed image
in memory, runs detection and stereo matching in the same process, and
writes only the target/`rt_is` files. See
[Command-Line Batch Processing](batch_processing.md) for the full CLI, and
[Cloud-like batch deployment](../cloud-batch.md) for the Docker image (which
ships every built-in plugin — no extra data-folder setup needed).

**GUI** (`openptv2-gui`): each stage has one method picker, in the dialog
where its other parameters are:

- the detection and correspondence methods: **Main parameters → Sequence** tab, at the top;
- the tracker: **Tracking parameters**, at the top.

Under the picker, a few lines say what the chosen method does, and below them
its own options appear (only the chosen method's). Every option has a tooltip;
a value outside what the method accepts keeps the dialog open with a message
naming the option ([GUI parameters guide](../gui-parameters-guide.md) says
which to choose). The list is the built-ins, then plugins installed as
packages, then the files in the experiment's `plugins/` folder, rescanned each
time the dialog opens. OK saves the choice and the options into the YAML; Run
reads them from the YAML, exactly as a batch run does.

**YAML** (read by both GUI and batch): the `plugins:` section records the
current selection —

```yaml
plugins:
  selected_detection: bubble
  selected_correspondence: default
  selected_tracking: two_phase
bubble_detection:       # the options of the bubble detection
  z_thresh: 5.0
```

Only the selection is persisted: which plugins are *available* is a runtime
fact (installed package + the experiment's `plugins/` dir), rediscovered by
the GUI and batch runners on every start. Old YAMLs that still carry
`available_*` lists load fine — the lists are
ignored and dropped on the next save.

---

## Writing your own plugin

A plugin module defines any of `Detection`, `Correspondence` and `Tracking`:

```python
class Detection:
    def __init__(self, pipeline=None, exp=None):
        self.pipeline = pipeline  # openptv2.pipeline.ptv, injected by the loader
        self.exp = exp

    def do_detection(self) -> None:
        def find(stage, frame, images):  # images: one array per camera
            return self.pipeline.find_particles(stage, images)  # your detector here

        self.pipeline.detect_frames(self.exp, find)  # reads the images, writes the targets


class Correspondence:
    def __init__(self, pipeline=None, exp=None):
        self.pipeline = pipeline
        self.exp = exp

    def do_correspondence(self) -> None:
        ...  # read targets from the run store, write correspondences (any camera model)


class Tracking:
    def __init__(self, pipeline=None, exp=None):
        self.pipeline = pipeline
        self.exp = exp

    def do_tracking(self) -> None:
        ...  # link the points across frames, write the linkage
```

A correspondence plugin is where a different calibration model goes: it gets the particles in
pixels and nothing obliges it to use the `.ori` files. See
`src/openptv2/plugins/default_detection.py` and `default_correspondence.py` for the minimal
reference, `bubble_detection.py` for a detector with its own options.

The old combined `Sequence` class is no longer run: split it into `Detection` and, only if it
matched cameras its own way, `Correspondence`.

### Declaring options: a GUI form for free

A plugin's own options are declared once, as a pydantic model named `Params`
on the class. The GUI draws a form from it, every run checks the YAML against
it, and the plugin imports no GUI toolkit:

```python
from typing import Literal

from pydantic import BaseModel, Field


class Tracking:
    """Links particles by nearest neighbour in 3D.

    The first paragraph of the docstring is shown under the picker.
    """

    label = "Nearest neighbour"        # optional: the picker text (default: the plugin's name)
    params_section = "my_linker"       # optional: the YAML section (default: the plugin's name)

    class Params(BaseModel):
        radius: float = Field(5.0, gt=0, title="Search radius [mm]",
                              description="Largest distance to a candidate in the next frame.",
                              json_schema_extra={"group": "Linking"})
        mode: Literal["near", "far"] = Field("near", title="Mode",
                                             json_schema_extra={"choices": {"near": "Nearest first"}})
        gate: float | None = Field(None, ge=0, title="Gate (0 = off)",
                                   json_schema_extra={"none_as": 0.0})

    def __init__(self, ptv=None, exp=None):
        self.ptv, self.exp = ptv, exp

    def do_tracking(self) -> None:
        options = self.exp.pm.parameters.get("my_linker", {})
        radius = options.get("radius", 5.0)
        ...
```

- Every option needs a default. `title` is the label, `description` the
  tooltip, `ge`/`gt`/`le`/`lt` the bounds, `Literal[...]` a dropdown.
- `json_schema_extra`: `group` gathers options (several groups become tabs),
  `row` puts options on one line, `none_as` shows `None` as a value (saved
  back as `None`), `choices` labels the dropdown values.
- The YAML keeps only what the user changed or what it already had: opening
  the dialog and pressing OK adds no option.
- A run stops before the plugin starts if a value in its section breaks the
  declaration, with a message naming the YAML, the key and the problem.
- A class that runs several names (`default_tracking.py` runs `trackcorr` and
  `fast_3d`) declares `Params = {"trackcorr": ..., "fast_3d": ...}`.

The design: [docs/plans/archive/2026-12-05-method-pickers-and-generated-forms.md](../plans/archive/2026-12-05-method-pickers-and-generated-forms.md).

Plugins are deliberately **pure Python, not Cython** — they're I/O-and-glue
code around the compiled `algorithms/` kernels, and users need to be able to
read and drop in a `.py` file without a build step.

### Where to put it

Three ways a plugin becomes resolvable, in this order:

1. **Built-in** — add a module under `src/openptv2/plugins/` and register it
   in `BUILTIN_SEQUENCE_PLUGINS`/`BUILTIN_TRACKING_PLUGINS` in
   `src/openptv2/plugins/loader.py`. For plugins meant to ship with
   openptv2 itself.
2. **Third-party package** — register an
   [entry point](https://packaging.python.org/en/latest/specifications/entry-points/)
   in the `openptv2.plugins` group, mapping a plugin name to your module.
   For a plugin distributed as its own installable package.
3. **Experiment-local** — drop a `.py` file into a `plugins/` folder next to
   the experiment's YAML file, named after the plugin (e.g.
   `plugins/my_sequence.py` for a plugin selected as `my_sequence`). No
   packaging needed — the loader imports it directly. This is the right
   place for a one-off, dataset-specific script; it's tried last, so it
   can't accidentally override a built-in of the same name.

`default` is always a built-in, so it can never be shadowed by an
experiment-local file — selecting `"default"` always runs the core
pipeline.

### Failure handling

If a selected plugin can't be resolved (unknown name) or fails to import
(e.g. `rembg` without the `rembg` extra installed), the loader
raises `openptv2.plugins.PluginError` (or the underlying `ImportError`).
Batch propagates this as a non-zero exit; the GUI shows it in a dialog
instead of crashing.
