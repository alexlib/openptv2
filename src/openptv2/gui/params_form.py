"""TraitsUI forms generated from a plugin's declared ``Params``.

The only toolkit code of the plugin options: ``openptv2.plugins.params`` turns a
declaration into :class:`~openptv2.plugins.params.FieldSpec` items, and this
module draws them. Another GUI (marimo, ...) writes its own drawer of the same
specs; no plugin changes. docs/plans/archive/2026-12-05-method-pickers-and-generated-forms.md.
"""

from __future__ import annotations

import textwrap
from typing import Any, Mapping

from traits.api import Bool, Enum, Float, HasTraits, Int, Str, TraitError
from traitsui.api import EnumEditor, Group, HGroup, Item, Label, Tabbed, VGroup, View

from openptv2.plugins.params import FieldSpec, field_specs, problems


def _tooltip(spec: FieldSpec) -> str:
    """The hover text: the description, the default, the bounds and the YAML key, wrapped."""
    parts = [spec.help or spec.label]
    shown = spec.show(spec.default)
    parts.append(f"Default: {shown}" + (" (off)" if spec.none_as is not None else "") + ".")
    low = "" if spec.minimum is None else f"{'>' if spec.exclusive_minimum else '>='} {spec.minimum:g}"
    high = "" if spec.maximum is None else f"{'<' if spec.exclusive_maximum else '<='} {spec.maximum:g}"
    if low or high:
        parts.append("Allowed: " + ", ".join(p for p in (low, high) if p) + ".")
    return "\n".join(textwrap.fill(p, 70) for p in parts) + f"\n[YAML key: {spec.name}]"


def _trait(spec: FieldSpec) -> Any:
    tip = {"tooltip": _tooltip(spec)}
    if spec.kind == "bool":
        return Bool(bool(spec.default), **tip)
    if spec.kind == "int":
        return Int(**tip)
    if spec.kind == "float":
        return Float(**tip)
    if spec.kind == "choice":
        return Enum(*[value for value, _ in spec.choices], **tip)
    return Str(**tip)


class ParamsForm(HasTraits):
    """One plugin's options as a form: a field per declared option, its description as
    the tooltip, groups as tabs, fields of one ``row`` side by side."""

    def __init__(self, model: Any, values: Mapping[str, Any] | None = None, *, title: str = "",
                 empty_text: str = "This method has no options of its own.") -> None:
        super().__init__()
        self._model = model
        self._specs = field_specs(model)
        self._title = title
        self._empty_text = empty_text
        self._names: dict[str, str] = {}
        values = dict(values or {})
        for spec in self._specs:
            trait_name = spec.name if not hasattr(ParamsForm, spec.name) else f"p_{spec.name}"
            self._names[spec.name] = trait_name
            self.add_trait(trait_name, _trait(spec))
            self._set_shown(spec, values.get(spec.name, spec.default))

    def _set_shown(self, spec: FieldSpec, value: Any) -> None:
        shown = spec.show(value)
        if spec.kind == "int" and isinstance(shown, float) and shown.is_integer():
            shown = int(shown)
        if spec.kind == "float" and isinstance(shown, int) and not isinstance(shown, bool):
            shown = float(shown)
        try:
            setattr(self, self._names[spec.name], shown)
        except TraitError:
            print(f"Warning: {self._title or 'plugin'} option {spec.name}={value!r} cannot be shown; "
                  f"showing the default {spec.default!r}")
            setattr(self, self._names[spec.name], spec.show(spec.default))

    @property
    def model(self) -> Any:
        return self._model

    def values(self) -> dict[str, Any]:
        """The values to save, as the YAML holds them."""
        return {s.name: s.value(getattr(self, self._names[s.name])) for s in self._specs}

    def problems(self) -> list[str]:
        """``"<title> › <label>: <what is wrong>"`` for each value the declaration refuses."""
        prefix = f"{self._title} › " if self._title else ""
        return [prefix + text for _, text in problems(self._model, self.values())]

    def set_values(self, values: Mapping[str, Any]) -> None:
        for spec in self._specs:
            if spec.name in values:
                self._set_shown(spec, values[spec.name])

    def _item(self, spec: FieldSpec) -> Item:
        kwargs: dict[str, Any] = {"label": spec.label, "tooltip": _tooltip(spec)}
        if spec.kind == "choice":
            kwargs["editor"] = EnumEditor(values={
                value: f"{i:02d}:{label}" for i, (value, label) in enumerate(spec.choices)
            })
        return Item(self._names[spec.name], **kwargs)

    def _group_items(self, specs: list[FieldSpec]) -> list[Any]:
        items: list[Any] = []
        i = 0
        while i < len(specs):
            row = specs[i].row
            j = i + 1
            while row and j < len(specs) and specs[j].row == row:
                j += 1
            if j - i > 1:
                items.append(HGroup(*[self._item(s) for s in specs[i:j]]))
            else:
                items.append(self._item(specs[i]))
            i = j
        return items

    def default_traits_view(self) -> View:
        if not self._specs:
            return View(VGroup(Label(self._empty_text)))
        groups: dict[str, list[FieldSpec]] = {}
        for spec in self._specs:
            groups.setdefault(spec.group, []).append(spec)
        if len(groups) == 1:
            return View(VGroup(*self._group_items(next(iter(groups.values())))))
        return View(Tabbed(*[
            Group(*self._group_items(specs), label=name or "General", orientation="vertical")
            for name, specs in groups.items()
        ]))
