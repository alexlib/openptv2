# One method picker per stage, with the method's own options generated

Status: implemented 2026-12-05 (local commit, lands with the plugin PR).
Follows docs/plans/2026-12-04-plugin-design-from-trackntrace.md (step 1b, and
the sequence half of step 2's GUI part) and
docs/plans/archive/2026-12-04-yaml-source-of-truth.md.

## What the user saw before

- The tracker was chosen in Tracking parameters, next to its options. Options
  that belong to one tracker were all on screen, greyed out for the others
  (`enabled_when`), with the tracker's name in the label ("two_phase: 2D leaf
  weight"). A custom tracker's own options could only be edited in the YAML.
- The sequence method was chosen in a separate dialog, Plugins → Select
  plugin, holding one dropdown and nothing else. Its options were elsewhere or
  nowhere: `bubble_sequence` reads a `bubble_detection:` section no dialog
  shows; `splitter_sequence` only checked that the splitter checkbox in Main
  parameters was ticked, then ran the standard sequence (which already splits
  images when it is ticked).
- The Plugins dialog also saved a hidden tracker choice.

## What the user sees now

The same pattern in both places: **pick a method, read one line about it, see
its options right below.**

**Main parameters → Sequence tab**, at the top:

```
Method:  [Standard: find particles, match cameras, 3D positions ▾]
         Finds particles in each camera image (threshold and size limits in
         "Particle recognition"), matches them across cameras ...
┌ Bubbles options ───────────────────────────────────┐   (only if the method has options)
│ Window [px]  25     Contrast threshold [σ]  7.0    │
│ ...                                                │
└────────────────────────────────────────────────────┘
First image ..  Last image ..  (as before)
```

**Tracking parameters**:

```
┌ Method ─────────────────────────────────────────────┐
│ Tracker:   [Two-phase (default: ...)             ▾] │
│            what it does, in two lines               │
│ Direction: [Forward + backward ▾]                   │
│ [ ] Align 4-camera subsets                          │
├ How far a particle can move between frames ─────────┤   (all trackers)
│ x min/max, y min/max, z min/max [mm/frame]          │
│ largest turn [gon], largest acceleration            │
├ Two-phase options ──────────────────────────────────┤   (swaps with the tracker)
│ [Linking] [Overlapping particles] [Spatial consensus]  tabs if >1 group
└─────────────────────────────────────────────────────┘
```

- Only the chosen method's options are on screen; no greyed-out fields, no
  tracker names in labels.
- Every field has a tooltip (the declared description) and is checked against
  its declared bounds when OK is pressed; a bad value keeps the dialog open
  with a message naming the field ("Two-phase › VFC radius: must be ≥ 0").
- OK saves what is on screen: the chosen method and its options. Switching
  methods back and forth inside one dialog keeps what was typed.
- An option the YAML does not have is written only if the user changed it
  from the shown default (the old dialog wrote every option it showed). The
  tracker setup keys (`tracker`, `direction`, `postprocess`, ...) and the
  search box are written on every OK, as before; a second OK changes nothing.
- Plugins → Select plugin is gone; the menu has one fewer item.

## How a plugin declares its options (toolkit-neutral)

```python
from pydantic import BaseModel, Field

class Tracking:
    """Links particles by nearest neighbour in 3D.      <- first line: picker text

    More lines: the description shown under the picker.
    """
    label = "Nearest neighbour"        # optional: picker text (else the docstring's first line)
    params_section = "my_linker"       # optional: the YAML section (else the plugin's name)

    class Params(BaseModel):
        radius: float = Field(5.0, gt=0, title="Search radius [mm]",
                              description="Largest distance to a candidate in the next frame.")
        both_ways: bool = Field(True, title="Check both directions")
```

- `title` is the label, `description` the tooltip, `ge/gt/le/lt` the bounds,
  `Literal[...]` a dropdown. `json_schema_extra={"group": "Linking"}` puts
  fields in a group (groups become tabs), `{"row": "x"}` puts fields on one
  line, `{"none_as": 0}` shows `None` as 0 (and saves 0 as `None`).
- A module that serves several names (`default_tracking` runs `trackcorr` and
  `fast_3d`) declares `Params = {"trackcorr": ..., "fast_3d": ...}`.
- The declaration imports no toolkit. `openptv2.plugins.params` turns it into
  field descriptions (`FieldSpec`); `openptv2.gui.params_form` draws them with
  TraitsUI. A marimo or other GUI writes one more renderer of `FieldSpec` and
  touches no plugin.
- Every run checks the plugin's YAML section against its declaration before
  the plugin starts: a bad value stops the run with a message naming the YAML,
  the key and the problem (GUI and batch alike).

The built-in plugins keep reading their sections as dicts. A test reads each
built-in's `section.get("key", default)` calls and checks the default equals
the declared one, so the declaration is the one place defaults are stated and
the code cannot drift from it.

## Declared now

| Plugin | Section | Fields |
|---|---|---|
| two_phase | `track` | leaf_weight, max_gap · shared_correction, holistic_rounds · vfc_mode, vfc_radius, vfc_min_neighbors, vfc_gate, vfc_post_min_tol, vfc_bootstrap, vfc_affine |
| trackcorr | `track` | postprocess · corrective_passes, corrective_release_ghosts, corrective_forward |
| fast_3d | `track` | postprocess, epi_weight, accel_gate · corrective_* |
| bubble_sequence | `bubble_detection` | win, z_thresh, merge_radius, nnmin, nnmax, filter_hp, lowpass_dim (its `background:` section stays YAML-only: one section per plugin) |
| (all trackers) | `track` | dvxmin … dvzmax, angle, dacc (`TrackingLimits`) |

Defaults are the ones the code uses when the key is absent. One changes in
the dialog only: the corrective-pass count showed 2 for a YAML without the
key, while trackcorr and fast_3d run 0 passes then; it now shows 0. The
limits show the `parameter_models.TrackParams` defaults for a YAML without
them (such a YAML cannot run: the keys are required).

## Retired

- `splitter_sequence`: still accepted (old YAMLs, `--sequence-plugin`), runs
  the standard sequence, which splits images when `ptv.splitter` is on; not
  offered in the picker. Same for the aliases `bubble`, `bubble_detection`.
- `Plugins` dialog class and the GUI's `plugins.track_alg` /
  `plugins.sequence_alg` traits: the run buttons read the YAML's
  `plugins.selected_sequence` and the tracker setup.

## Checks

- Unit: `FieldSpec` from models (kinds, bounds, groups, rows, none_as);
  read/write rules (absent and unchanged → not written); validation messages;
  the declared-defaults test; importing `openptv2.plugins.params` and every
  built-in plugin loads no toolkit.
- GUI (traits objects, no display): tracker switch swaps the options and
  keeps typed values; OK writes only the chosen tracker's options; OK adds no
  option the YAML lacks and a second OK leaves the file byte-identical;
  sequence method round trip, old and unknown names; a plugin dropped in the
  folder is offered on the next open; a custom plugin with `Params` gets a
  form with no GUI code (tests/gui/test_method_pickers.py,
  tests/unit/test_plugin_params.py).
- Every YAML in the repository passes the run-time check (the shared limits
  carry no bounds: `test_data/parameters.yaml` has `dacc: -2.0`).
- Run: a bad value in the YAML stops a batch run with the key named.
- Screenshot of both dialogs rendered off-screen, checked by eye.

## Follow-up: help for choosing (2026-12-05)

Asked after a first GUI test: "so many parameters that even I do not know how to choose them".

- **A tip on every field.** Main parameters: `openptv2.gui.parameter_tips.MAIN_TIPS` (what it does,
  when to change it, the YAML key), attached as trait `tooltip` metadata. Generated forms: the
  declared description plus the default, the bounds and the YAML key. Descriptions now say when to
  change an option, not only what it is, with the measured advice of docs/trackers.md and
  docs/tracking_parameters_guide.md (no new advice invented).
- **Which limits the chosen tracker uses**, under the search box (`TRACKER_LIMITS_NOTES`): two_phase
  only the largest bound; fast_3d the six bounds, turn and velocity change only with its switch;
  trackcorr all eight.
- **Suggest from my data** (Tracking parameters): `tracking_advice.describe_store` + `advise` on the
  YAML's store after a sequence run; sets the tracker and the shared-blob correction, and the
  shared-blob pass (`ptv.shared_pass`) on OK; prints the reasons, the typical step (search box
  about 3 steps) and a warning below 20 frames.
- **docs/gui-parameters-guide.md**: the order of work, which method and tracker, what else to set
  per tracker, overlapping particles (when, by the shared-blob flag; what each option brings and
  costs), spatial consensus, splitter cameras; screenshots from `scripts/gui_screenshots.py`
  (off-screen). **docs/gui-parameter-reference.md** is generated from the hover texts
  (`scripts/gui_reference.py`); a test fails when it is out of date, and another when a Main
  parameters field has no tip or a declared option no description.
- Calibration parameters has tips too (`CAL_TIPS`; keys the current code does not read say so), and shows
  its splitter switch. The tracker, direction and sequence-method pickers have tips.

## Follow-ups: no hidden settings (2026-12-05)

- Fields for `multi_planes.plane_name` (n_planes = its length), `criteria.candidate_limit`,
  `ptv.highpass_size`, `output.store`; a Two-phase tab "Ghost points and confirmation" plus the
  backward radius and parallel directions.
- `plugins/yaml_only.py` lists the expert keys without a field; a test fails when an offered
  tracker reads a key that is neither in a form nor listed.
- Removed: `unsharp_mask`, `orient.pnfo`, `dumbbell_gradient_descent`, `dumbbell_niter` (read by
  nothing). `flagNewParticles` is used by trackcorr and became its option instead.
- Both dialogs note when `ptv.splitter` and `cal_ori.cal_splitter` disagree; loading prints it.
- Calibration best practices: fine sortgrid pass 8-10 px, not 5. Detection sliders have tips.
