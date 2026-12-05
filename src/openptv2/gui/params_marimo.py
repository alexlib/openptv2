"""Draw a plugin's declared ``Params`` with marimo widgets: the second renderer of the same
declaration as :mod:`openptv2.gui.params_form` (TraitsUI). It declares nothing itself.

``mo`` is passed in (``import marimo as mo``), so importing this module needs no marimo.
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import BaseModel

from openptv2.plugins.params import FieldSpec, field_specs, problems


def widget(mo: Any, spec: FieldSpec, value: Any) -> Any:
    """The marimo element of one option, showing ``value`` (as the YAML or the default has it).
    Bounds are not given to the element: a value outside them is reported by :func:`form_problems`
    instead of failing to open."""
    shown = spec.show(value)
    label = spec.label
    if spec.kind == "bool":
        return mo.ui.checkbox(value=bool(shown), label=label)
    if spec.kind in ("int", "float"):
        number = None if shown is None else (int(shown) if spec.kind == "int" else float(shown))
        return mo.ui.number(value=number, step=1 if spec.kind == "int" else None, label=label)
    if spec.kind == "choice":
        options = {text: choice for choice, text in spec.choices}
        current = next((text for choice, text in spec.choices if choice == shown), None)
        if current is None:  # the file has a value that is not a choice: keep it visible
            options[str(shown)] = shown
            current = str(shown)
        return mo.ui.dropdown(options=options, value=current, label=label)
    return mo.ui.text(value=str(shown), label=label)


def form(mo: Any, model: type[BaseModel] | None, section: Mapping[str, Any] | None) -> Any:
    """The options of a method as one ``mo.ui.dictionary``, name -> element."""
    section = section or {}
    return mo.ui.dictionary({
        s.name: widget(mo, s, section[s.name] if s.name in section else s.default) for s in field_specs(model)
    })


def form_values(model: type[BaseModel] | None, shown: Mapping[str, Any]) -> dict:
    """The values to save for what the elements hold."""
    out = {}
    for s in field_specs(model):
        raw = shown.get(s.name)
        out[s.name] = s.default if raw is None and s.kind in ("int", "float") else s.value(raw)
    return out


def form_problems(model: type[BaseModel] | None, values: Mapping[str, Any], title: str = "") -> list[str]:
    prefix = f"{title} › " if title else ""
    return [prefix + text for _, text in problems(model, values)]


def layout(mo: Any, model: type[BaseModel] | None, elements: Any) -> Any:
    """The form drawn: one tab per declared group, each option with its description and YAML key."""
    specs = field_specs(model)
    if not specs:
        return mo.md("*No options of its own.*")
    groups: dict[str, list] = {}
    for s in specs:
        default = s.show(s.default)
        note = mo.md(f"<small>{s.help} Default: {default}. [YAML: {s.name}]</small>")
        groups.setdefault(s.group or "Options", []).append(mo.vstack([elements[s.name], note], gap=0))
    if len(groups) == 1:
        return mo.vstack(next(iter(groups.values())))
    return mo.ui.tabs({name: mo.vstack(rows) for name, rows in groups.items()})
