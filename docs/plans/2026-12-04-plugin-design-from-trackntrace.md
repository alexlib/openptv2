# What our plugins and GUI could take from TrackNTrace

> **Status 2026-12-17:** Done apart from step 6 (apply settings to other folders); see the [open-work plan](2026-12-17-open-work.md), section 5.

Status: direction decided (below); steps in progress. Written 2026-12-04 after reading
[TrackNTrace](https://github.com/scstein/TrackNTrace) (MATLAB, commit d01c3a7,
2022; Stein & Thiart, *Sci. Rep.* 6, 37947, 2016), a plugin-based framework
for single-molecule localization and tracking with a GUI built around its
plugins.

TrackNTrace is GPLv3 and openptv2 is MIT: we take **ideas only, no code**.

## Direction (decided 2026-12-04)

The GUI becomes a **framework**, and the methods become **plugins**:

- The GUI handles what is hard to do anywhere else and the same for every
  method: holding the data in memory and passing it between steps, the user
  interface for changing things with mouse and keyboard, the difficult
  interactive parts (calibration, epipolar lines), and working with and
  showing images and results.
- Plugins carry the methods (detection, correspondence, tracking, post-
  processing) and describe themselves (name, stage, parameters, outputs),
  so that new methods can be added without touching the GUI, and the GUI
  offers them, their settings and their results on its own.

**Everything is a plugin; the defaults are the plugins loaded first**
(decided 2026-12-04). A built-in method, a lab's own method and one from
another package go through the same contract (name, stage, description,
parameters, declared outputs). The built-ins are listed first and a file of
the same name can't replace them (lookup already works this way). The GUI
knows no method by name. What this means:

- The built-in trackers declare their parameters like any plugin, and the GUI
  generates their forms: the hand-written Tracking Parameters dialog is
  replaced, not kept beside them (this decides the second open question
  below). The shared settings (velocity limits, angle, acceleration) live in
  one shared model the trackers build on, so the disagreeing defaults (step 1)
  must be settled first.
- "default" stops being special. For tracking it is now a pointer ("the
  tracker the YAML names"); it becomes the selected plugin, `two_phase` unless
  the YAML says otherwise. Old names are declared by the plugin they belong to,
  not kept in the loader's dicts.
- The framework owns the data contract, the run store, which is what makes
  plugins interchangeable. Plugin boundaries are whole stages, never inside a
  per-particle loop, so the design costs no speed.
- Open: the stages. "Sequence" bundles detection and correspondence; as two
  stages, a new detector (bubbles, say) would reuse the standard
  correspondence. Interactive calibration and epipolar tools stay in the
  framework; calibration *methods* could become plugins later.

**The YAML file is the experiment; plugins are the GUI's design**
(decided 2026-12-04). The YAML parameter file is what makes a run
reproducible: the GUI and the command line / batch read the same file and must
give the same results. Plugins decide what the GUI offers and how. So:

- a plugin's declared parameters are its keys in the YAML; the GUI only edits
  YAML values, batch only reads them, and both hand the same values to the
  same plugin (both already go through `openptv2.plugins.loader`);
- a missing key is filled in one place, the plugin's parameter model, for both
  paths; the GUI's own fallback values go; a required key is declared without a
  default and both paths refuse a YAML without it with the same message;
- the run record (step 3) holds the resolved parameters, so a GUI run and a
  batch run can be compared by their records.

Checked 2026-12-04 on test_cavity_small: batch refuses a YAML without `angle`
and `dacc` (two_phase and trackcorr); the GUI shows a value and writes it on
OK. Pressing OK in Tracking Parameters without changes writes 13-15 optional
keys into the YAML, and the linkage of the next batch run is identical to the
one before, for all three kept trackers. Not exercised: the `vfc_*` fallbacks
(`vfc_mode` was off). The disagreeing defaults (step 1 table) therefore decide
what a new experiment starts with, not a difference between GUI and batch. To
add as a test: "OK without changes doesn't change results", per tracker and
with `vfc_mode` on.

**The YAML is the run's only source of truth** (decided 2026-12-04). An
experiment can have many YAML files, for runs that differ by one value or not
at all. Plugins let the YAML parameters exist without a GUI widget and still
run: a plugin reads its keys from the YAML, from the GUI or from batch. Found
against this rule (2026-12-04):

- *several YAMLs, one store*: every YAML of an experiment folder writes to
  `res/run.zarr` (batch `--output` copies it afterwards), so a second run
  overwrites the first. Needs a decision: one store per YAML, and its name.
- *batch command-line overrides* (`--tracker`, `--direction`,
  `--holistic-rounds`, `--shared-correction`, the frame range) make a run
  differ from its YAML file. Decision: drop them, or have them write a new
  YAML that is then run.
- `set_candidate_limit` (added 2026-12-04, item 3 of the beyond-20k plan) is a
  library setting outside the YAML: it should become a YAML key
  (`criteria.candidate_limit`).
- the run record (step 3) showed the YAML's frame range, not the frames run.
  **Fixed** (06cdfa3f): the record names the YAML file, its SHA-256 and the
  frames run.
- environment variables (`OPENPTV_NUM_WORKERS`, `OPENPTV_PARALLEL_PREPROCESS`,
  `OPENPTV_STORAGE`) set how a run executes; they must not change results. To
  test: identical YAMLs, serial and parallel, give identical stores.

**Switching to another GUI system must stay easy** (decided 2026-12-04). The
plugin design is what makes that possible, so:

- plugins never import a GUI toolkit (TraitsUI, Qt, Chaco, marimo) or the
  `gui` package; they get the data and the run engine from the framework;
- what a plugin declares (name, stage, parameters, outputs) is toolkit-neutral
  data (pydantic models); each GUI has a renderer for it (TraitsUI now, marimo
  or another later), so changing GUI means writing renderers, not touching
  plugins;
- a GUI is a thin layer over the run engine, the YAML and the run store.

State (2026-12-04): no plugin imports a toolkit. But the run engine
(`openptv2.gui.ptv`, passed to plugins as `ptv`) and the parameter modules live
in the `gui` package, so `import openptv2` imports `openptv2.gui`, whose
`__init__` imports `traits` (the core library, to configure the toolkit; not
TraitsUI). `feat/pipeline-extract` (ADR-002) moves them to `openptv2.pipeline`
and `openptv2.config`; after it, a test should check that importing
`openptv2.pipeline`, `openptv2.config` and every built-in plugin loads no
toolkit module (ADR-002 Stage 3 plans the first two).

What is already true: the default sequence step (`default_sequence.py`) and
the three kept trackers (`two_phase_tracking.py`, `default_tracking.py`) are
ordinary plugins with `Sequence`/`Tracking` classes; discovery, run records and
the output check treat them like any other.

The steps below move toward that, smallest and least disputed first. The
open questions at the end are decided when a step needs them.

## How TrackNTrace is built

A run has fixed stages: import → candidate detection → refinement (fitting)
→ tracking → post-processing. Each stage has a dropdown of plugins.

**A plugin is one file** (`plugins/plugin_<name>.m`) whose constructor
returns an object that declares everything about it:

- name, stage, a description (shown in the GUI's help),
- the main function, optional `init` (once before) and `post` (once after)
  hooks, and whether frames may be processed in parallel,
- the **names of the output columns** it produces (`outParamDescription`);
  after a run the program checks them against the real output and warns on a
  mismatch,
- its **parameters**, each with a type (int, float, bool, string, list, file,
  button), a default, bounds, and a tooltip:
  `add_param('maxTrackRadius', 'float', {6, 0, inf}, 'Maximum linking distance [pixels]')`.

**The GUI is generated from those declarations.** The program finds plugins
by file name, constructs each one, sorts it into its stage by the type it
declares, and builds the options panel of the selected plugin from its
parameter list. A plugin that fails to load gives a warning and the program
carries on. Adding a method is one file; it gets a GUI for free.

**Settings travel with the plugin name.** Saving stores each stage's
options together with the name of the plugin they belong to; loading selects
that plugin and fills in its values.

**Preview on a test range with stage caching.** The user sets a test frame
range (default 1-50) and presses Preview. Only the stages whose options
changed are run again, and the ones after them; the earlier results are
reused. Results open in a visualizer that shows candidates, fits and tracks
over the movie, so the effect of a parameter is seen in seconds.

**Batch: tune once, apply to all.** With several movies, the user tunes the
first one with preview and either continues movie by movie or presses
"Continue for all". Each result file stores every stage's output **and the
options and plugin that produced it**.

## How openptv2 does it today

- A plugin is a module with a `Sequence` class (`do_sequence`) and/or a
  `Tracking` class (`do_tracking`), constructed with `(ptv, exp)`
  (`plugins/base.py`). It reads its own settings from the experiment's
  parameters (the YAML sections); it declares none.
- `plugins/loader.py` keeps the names in dicts (built-in sequence and
  tracking plugins, legacy aliases, deprecated and retired sets) and also
  resolves entry points and an experiment-local `plugins/` folder.
- The GUI's tracking settings are written out by hand in one dialog for all
  trackers (`gui/parameter_gui.py`, `Tracking_Params`): a trait, a read line
  and a write line per key, with `enabled_when` to grey out the keys of other
  trackers. The sequence plugin picker lists names only.

Three problems that the TrackNTrace design avoids, all found while writing
this:

1. **Defaults disagree.** The same tracking parameter has a different
   default in each place that defines one:

   | Key | `parameter_models.py` | `parameter_defaults.py` | GUI fallback (`parameter_gui.py`) |
   |---|---|---|---|
   | `dvxmin` | -15.5 | -20 | -10.0 |
   | `dvxmax` | 15.5 | 20 | 10.0 |
   | `angle` | 120.0 | 10 | 120.0 |
   | `dacc` | 5.5 | 2 | 5.0 |

   `legacy_parameters.py` starts `dvxmin` at 0.0. Which one a user gets
   depends on how the experiment was created and which code read it.

2. **A plugin's own settings have no GUI.** Settings that belong to one
   tracker, or to a third-party plugin, can be edited only in the YAML file
   unless someone adds them to the dialog by hand.

3. **Discovery guesses.** Local plugins are listed by file name (does it
   contain "sequence" or "track"?) without being imported: a broken plugin is
   listed and fails only when run, a tracker in `my_linker.py` is never
   listed, and `track_sequence.py` lands in both pickers. Entry-point plugins
   can be run by name but are never listed.

**Fixed 2026-12-05 (step 1a).** `config/parameter_models.py` is the only place with defaults;
`parameter_defaults.py` and the GUI shim are gone. Keys that depend on the rig or the data are
listed in each model's `run_requires` and are never assumed; YAML loading is strict. Enforced by
`tests/unit/test_one_source_of_defaults.py` (no literal fallback for a model key anywhere in the
package). Found and fixed on the way:

- `get_orient_par` read `ccflag`... while the YAML says `cc`: it always fitted nothing.
- `get_target_par` read `discont` while the YAML says `disco`.
- two_phase's radius was `dvxmax` alone (or a hidden `v_max`), not the documented largest of the
  six bounds; `v_max` is now a visible option.
- choosing a tracker silently wrote `flagNewParticles` and `track_mode`; the add-particles flag is
  now a trackcorr option and `track_mode` (read by no kernel) is no longer written.
- a missing `dumbbell_eps` filtered nothing in the run while the dialog showed 3 mm.

## What to take, in order of value

### 1. Each plugin declares its parameters once (pydantic)

A plugin carries a `Params` model; its fields are the parameters, with
default, bounds and description:

```python
from pydantic import BaseModel, Field

class Params(BaseModel):
    dvxmin: float = Field(-15.5, description="Smallest x displacement per frame [mm]")
    dvxmax: float = Field(15.5, description="Largest x displacement per frame [mm]")
    angle: float = Field(120.0, ge=0, le=180, description="Largest turn between frames [deg]")
    passes: int = Field(2, ge=0, le=10, description="Corrective passes")
```

From that one declaration:

- **defaults** come from one place (fixes problem 1 for whatever moves into
  a model; the shared tracking keys would live in one shared model);
- the **YAML section is validated** on load, with the bounds and a message
  that names the key (pydantic is already used in `parameter_models.py`);
- the **GUI form is generated**: a field per parameter, the description as
  tooltip, the bounds enforced (fixes problem 2). One renderer for TraitsUI
  now; a second one for marimo (`mo.ui.number(start=, stop=)`) serves the
  GUI migration to notebooks without declaring anything again.

Layout: TrackNTrace's `newRow`/`add_text` calls put layout into the plugin.
Grouping fields by a `json_schema_extra={"group": ...}` tag, or by nested
models, does the same without tying a plugin to one toolkit.

### 2. Each plugin declares what it is

Name, stage (`sequence`, `tracking`, later finer stages), a description,
aliases, and whether it is offered in pickers (`retired`), as attributes of
the plugin rather than entries in `loader.py`'s dicts. Discovery imports each
candidate (built-in, entry point, local file) and asks; a plugin that fails
to import gives one warning naming the file and the error, and the rest load
(fixes problem 3). The dicts become a list of modules.

**Done (discovery part)** (011b24d7): discovery imports each local file and
entry point and offers it for the stages it implements (`plugin_stages`); a
broken plugin warns and the rest load; entry-point plugins are listed.
**Done (GUI part)** (ff635ceb): the Tracking Parameters tracker field lists
the kept trackers, then the custom tracking plugins with the first line of
their `Tracking` docstring; a custom selection is shown and survives OK (it
used to be replaced by two_phase). **Done (sequence picker)** (2026-12-05, docs/plans/archive/2026-12-05-method-pickers-and-generated-forms.md):
the Plugins dialog is gone; the sequence method is picked at the top of Main
parameters → Sequence, with the method's description and options, like the
tracker. Still to do: `retired`/aliases as plugin attributes instead of the
loader's dicts.

### 3. Each run records what produced it

Every plugin run writes its name, the openptv2 version and its resolved
parameters (the validated `Params`, defaults filled in) into the run's store
(`run.zarr` `meta`). `tracking_decision.py` already does this for one
tracker. Then a result can always be traced to its settings, and "use the
settings of that run" is one call, as TrackNTrace's saved options are.

**Done** (504dc077): after each successful sequence or tracking run,
`meta.attrs["plugin_runs"]` gets the stage, plugin, module, openptv2 version,
time, duration and a copy of the parameters (`RunStore.read_plugin_runs()`).
"Use the settings of that run" is still to do.

### 4. Preview with stage caching

`gui/tracking_preview.py` runs tracking on 5 frames. TrackNTrace's version
goes further and is the part of its GUI that makes tuning fast: on a test
frame range, keep the detection and correspondence results and run again
only what changed. Changing a tracking parameter then re-runs tracking alone,
in seconds, while changing a detection parameter re-runs everything after
detection. With declared parameters (1) the GUI knows which stage a changed
key belongs to. Pairs well with the `openptv-tuning-advisor` skill and
`bench/` harnesses.

### 5. Declared outputs, checked

A stage declares what it writes (for a tracker: the linkage name, the
columns) and the loader checks it after the run, warning on a mismatch, as
TrackNTrace's `verifyOutParamDescription` does. Small, catches plugins that
silently write nothing.

**Done** (b6082429): a plugin class may declare `writes` (`"correspondences"`,
`"targets"`, `"linkage"`, `"linkage:<name>"`, or `()`); the defaults are what
the built-in plugins write for every frame (checked on test_cavity_small, no
warning from the default sequence and the three kept trackers). After a
successful run the frames of the run that lack a declared output are named in
a warning. Output from an earlier run hides a plugin that writes nothing over
it.

### 6. Tune once, apply to all, in the GUI

`docs/multi-folder-runs.md` and `scripts/run_pipeline_multi.sh` cover
several runs with one calibration from the command line. A GUI step "use
these settings for the other folders" would follow from 3. Lowest priority.

## What not to take

- MATLAB idioms: globals between stages, integer stage codes, positional
  main-function signatures, layout calls inside plugins.
- Their stage split as is: they fit spots in single images; our sequence
  stage (detection + correspondence over cameras) and tracking stage are the
  natural units, with detection and correspondence as possible finer stages
  later.

## Order and size

| Step | Size | Check |
|---|---|---|
| 2. Plugins declare name/stage; discovery imports and warns | small | a broken local plugin warns and the GUI starts; an entry-point plugin is listed; `my_linker.py` with a `Tracking` class is listed |
| 1a. Shared tracking `Params` model; one source of defaults — **done 2026-12-05** | medium | the table above has one value per key; YAMLs in `test_data/` all validate; loading then saving a YAML changes nothing |
| 1b. Form generated from `Params` (TraitsUI) for a plugin's own settings — **done 2026-12-05** | medium | a plugin with a `Params` model gets an editable form with no GUI code |
| 3. Run records plugin, version, parameters | small | every tracking/sequence run's store has them; a test reads them back |
| 4. Preview with stage caching — **done 2026-12-05** | medium-large | changing a tracking key re-runs tracking only (timed) |
| 5. Declared outputs checked | small | a plugin that writes no linkage gets a warning |
| 1c. marimo renderer of the same `Params` — **done 2026-12-05** | medium | one notebook form per plugin, no extra declarations |

Decisions needed before starting:

- which defaults are right for the keys in the table (they decide results
  for experiments that leave the keys out);
- ~~whether the existing hand-written `Tracking_Params` dialog is replaced by
  the generated form or kept for the shared keys~~: replaced (everything is a
  plugin, above);
- the stages: keep "sequence" as one stage, or split it into detection and
  correspondence;
- whether this waits for the `feat/pipeline-extract` work (ADR-002), which
  moves `parameter_*` modules into `openptv2.config`: doing step 1 after it
  avoids editing the same files twice.
