"""Methods and tracking parameters in a marimo notebook.

    uv run --extra viz marimo run src/openptv2/gui/parameters_nb.py -- --yaml path/to/parameters_Run1.yaml

The detection, correspondence and tracking methods with the options each declares, the search box,
Preview (``openptv2.batch.preview``) and Save. The same declarations and the same save rules as the
Qt dialogs (``openptv2.choices``); the other Main and Calibration parameters stay in those dialogs or
the YAML.
"""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    yaml_arg = mo.cli_args().get("yaml") or ""
    yaml_input = mo.ui.text(value=str(yaml_arg), label="Parameter file (YAML)", full_width=True)
    mo.vstack([mo.md("# openptv2: methods and tracking"), yaml_input])
    return (yaml_input,)


@app.cell
def _(mo, yaml_input):
    from pathlib import Path

    from openptv2.config.experiment import Experiment
    from openptv2.config.parameter_manager import ParameterManager

    mo.stop(not Path(yaml_input.value).is_file(), mo.md("Give the path of a parameter file."))
    yaml_path = Path(yaml_input.value).resolve()
    pm = ParameterManager()
    pm.from_yaml(yaml_path)
    experiment = Experiment(pm=pm)
    return Path, experiment, pm, yaml_path


@app.cell
def _(mo, pm, yaml_path):
    from openptv2.choices import STAGE_CHOICES, tracker_section
    from openptv2.gui import params_marimo
    from openptv2.plugins.loader import stage_methods, tracking_methods
    from openptv2.tracking_setup import (
        DIRECTION_LABELS,
        TRACKERS,
        TrackingLimits,
        resolve_tracking_setup,
    )

    _folder = yaml_path.parent / "plugins"
    methods = {stage: stage_methods(stage, _folder) for stage in STAGE_CHOICES}
    methods["tracking"] = tracking_methods(_folder)
    _plugins = pm.parameters.get("plugins") or {}
    _setup = resolve_tracking_setup(pm.parameters.get("track") or {}, _plugins)

    shown = {}
    selected = {}
    for _stage in STAGE_CHOICES:
        _saved = _plugins.get(f"selected_{_stage}") or "default"
        selected[_stage] = _saved if _saved in methods[_stage] else "default"
        shown[_stage] = selected[_stage] if selected[_stage] == _saved and "selected_sequence" not in _plugins else None
    selected["tracking"] = _setup.tracker if _setup.tracker in methods["tracking"] else TRACKERS[0]

    pickers = mo.ui.dictionary({
        stage: mo.ui.dropdown(
            options={m.label: name for name, m in methods[stage].items()},
            value=methods[stage][selected[stage]].label, label=f"{stage.capitalize()} method")
        for stage in methods
    })

    # every method's options are made once, so switching methods keeps what was typed
    def _section(stage, method):
        if stage == "tracking":
            return tracker_section(pm.parameters, method)
        section = pm.parameters.get(method.section)
        return section if isinstance(section, dict) else {}

    forms = mo.ui.dictionary({
        f"{stage}:{name}": params_marimo.form(mo, m.model, _section(stage, m))
        for stage in methods for name, m in methods[stage].items()
    })
    limits = params_marimo.form(mo, TrackingLimits, pm.parameters.get("track") or {})
    direction = mo.ui.dropdown(
        options={text: key for key, text in DIRECTION_LABELS.items()},
        value=DIRECTION_LABELS[_setup.direction], label="Direction")
    align = mo.ui.checkbox(value=_setup.align_4cam, label="Align 4-camera subsets")
    return STAGE_CHOICES, TrackingLimits, align, direction, forms, limits, methods, params_marimo, pickers, shown


@app.cell
def _(TrackingLimits, align, direction, forms, limits, methods, mo, params_marimo, pickers):
    def _stage(stage):
        name = pickers.value[stage]
        method = methods[stage][name]
        return mo.vstack([
            mo.md(f"## {stage.capitalize()}"),
            pickers[stage],
            mo.md(method.description),
            params_marimo.layout(mo, method.model, forms[f"{stage}:{name}"]),
        ])

    mo.vstack([
        _stage("detection"),
        _stage("correspondence"),
        _stage("tracking"),
        mo.hstack([direction, align], justify="start"),
        mo.md("### How far a particle can move between frames (all trackers)"),
        params_marimo.layout(mo, TrackingLimits, limits),
    ])
    return


@app.cell
def _(mo):
    preview_frames = mo.ui.number(value=5, start=2, step=1, label="Frames")
    preview_button = mo.ui.run_button(label="Preview on a few frames")
    save_button = mo.ui.run_button(label="Save to the YAML")
    mo.hstack([preview_button, preview_frames, save_button], justify="start")
    return preview_button, preview_frames, save_button


@app.cell
def _(STAGE_CHOICES, TrackingLimits, align, direction, forms, limits, methods, params_marimo, pickers, pm, shown):
    import copy

    from openptv2.choices import apply_stage_choices, apply_tracking_choices

    def chosen_parameters():
        """(the parameter file's content with the choices above, what is wrong with them)."""
        parameters = copy.deepcopy(pm.parameters)
        found, stages = [], {}
        box = params_marimo.form_values(TrackingLimits, limits.value)
        found += params_marimo.form_problems(TrackingLimits, box, "Search box")
        for stage in (*STAGE_CHOICES, "tracking"):
            name = pickers.value[stage]
            method = methods[stage][name]
            values = params_marimo.form_values(method.model, forms.value[f"{stage}:{name}"])
            found += params_marimo.form_problems(method.model, values, method.label)
            stages[stage] = (method, values)
        if not found:
            tracker, options = stages.pop("tracking")
            apply_stage_choices(parameters, stages, shown)
            apply_tracking_choices(parameters, tracker, direction=direction.value, align_4cam=align.value,
                                   limits=box, values=options)
        return parameters, found

    return (chosen_parameters,)


@app.cell
def _(chosen_parameters, experiment, mo, pm, preview_button, preview_frames, save_button, yaml_path):
    mo.stop(not (preview_button.value or save_button.value))
    _parameters, _found = chosen_parameters()
    mo.stop(bool(_found), mo.callout(mo.md("Not done:\n\n" + "\n".join(f"- {t}" for t in _found)), kind="danger"))
    if save_button.value:
        if pm.changed_on_disk():
            _message = "Not saved: the file changed on disk since it was loaded. Reload the notebook."
            _kind = "danger"
        else:
            pm.parameters = _parameters
            experiment.pm.to_yaml(yaml_path)
            _message, _kind = f"Saved to {yaml_path.name}.", "success"
        _result = mo.callout(mo.md(_message), kind=_kind)
    else:
        from openptv2.batch.preview import preview

        with mo.status.spinner("Running the preview"):
            _text = preview(yaml_path, int(preview_frames.value or 5), parameters=_parameters).text()
        _result = mo.md(f"```\n{_text}\n```")
    _result
    return


if __name__ == "__main__":
    app.run()
