"""How a form's choices are put into a parameter file's content, for any GUI toolkit.

The Qt dialogs (``openptv2.gui.parameter_gui``) and the marimo notebook
(``openptv2.gui.parameters_nb``) both save through here, so they follow the same rules:

- an option is written when the file already has it or it differs from its default;
- the tracker setup and the search box are always written (every run needs them);
- a stage's method is written when the choice changed.
"""

from __future__ import annotations

from typing import Any, Mapping

from openptv2.plugins.params import Method, values_to_write
from openptv2.tracking_setup import (
    TRACKERS,
    TrackingSetup,
    apply_tracking_setup,
    resolve_tracking_setup,
)

#: the tracker setup keys a kept tracker's options may declare
SETUP_KEYS = ("postprocess", "holistic_rounds", "shared_correction", "epi_weight", "accel_gate")
#: the stages whose method Main parameters chooses
STAGE_CHOICES = ("detection", "correspondence")


def _section(parameters: dict, name: str) -> dict:
    if not isinstance(parameters.get(name), dict):
        parameters[name] = {}
    section: dict = parameters[name]
    return section


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def tracker_section(parameters: Mapping[str, Any], method: Method) -> dict:
    """What a tracker's options are read from: its YAML section; for the kept trackers the ``track``
    section with the tracker setup's reading of it (old spellings, nested keys)."""
    if method.name in TRACKERS:
        track = dict(parameters.get("track") or {})
        setup = resolve_tracking_setup(track, dict(parameters.get("plugins") or {}), name=method.name)
        declared = method.model.model_fields if method.model is not None else {}
        return {**track, **{k: getattr(setup, k) for k in SETUP_KEYS if k in declared}}
    section = parameters.get(method.section)
    return dict(section) if isinstance(section, dict) else {}


def apply_tracking_choices(
    parameters: dict, method: Method, *, direction: str, align_4cam: bool,
    limits: Mapping[str, Any], values: Mapping[str, Any], shared_pass: bool | None = None,
) -> None:
    """Put the chosen tracker, the search box and the tracker's options into ``parameters``.
    ``shared_pass``: set ``ptv.shared_pass`` too (as "Suggest from my data" advises), None: leave it."""
    track, plugins = _section(parameters, "track"), _section(parameters, "plugins")
    kept = method.name in TRACKERS
    # what the chosen tracker does not declare stays as the YAML has it
    setup = TrackingSetup(
        tracker=method.name,
        direction=direction,
        align_4cam=bool(align_4cam),
        postprocess=bool(values.get("postprocess", track.get("postprocess", True))),
        holistic_rounds=_int(values.get("holistic_rounds", track.get("holistic_rounds", 0))),
        shared_correction=bool(values.get("shared_correction", track.get("shared_correction", False))),
        epi_weight=float(values.get("epi_weight", 0.0)),
        accel_gate=bool(values.get("accel_gate", False)),
        custom=not kept,
    )
    updates = {**track, **limits}
    if kept:
        updates.update(values_to_write(method.model, track, values))
    t_dict, p_dict = apply_tracking_setup(setup, updates, plugins)
    track.update(t_dict)
    plugins.update(p_dict)
    if shared_pass is not None:
        ptv = _section(parameters, "ptv")
        if bool(ptv.get("shared_pass", False)) != shared_pass:
            ptv["shared_pass"] = shared_pass
    if not kept and method.model is not None:
        section = _section(parameters, method.section)
        section.update(values_to_write(method.model, section, values))


def apply_stage_choices(
    parameters: dict, chosen: Mapping[str, tuple[Method, Mapping[str, Any]]], shown: Mapping[str, str | None]
) -> None:
    """Put the detection and correspondence methods and their options into ``parameters``.
    ``chosen``: stage -> (method, option values). ``shown``: stage -> the name the file had when the
    form opened (None: what it had cannot be shown, so the choice is written)."""
    for stage, (method, values) in chosen.items():
        if method.name != shown.get(stage):
            plugins = _section(parameters, "plugins")
            for other, (chosen_method, _) in chosen.items():
                plugins[f"selected_{other}"] = chosen_method.name
            plugins.pop("selected_sequence", None)
        if method.model is not None:
            section = parameters.get(method.section)
            section = section if isinstance(section, dict) else {}
            changed = values_to_write(method.model, section, values)
            if changed:
                parameters[method.section] = {**section, **changed}
