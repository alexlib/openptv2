"""What a plugin declares about itself, read without any GUI toolkit.

A plugin class (``Sequence`` or ``Tracking``) may declare:

- ``Params``: a pydantic model of its own options. Each field has a default, a
  ``title`` (the label), a ``description`` (the tooltip), bounds
  (``ge``/``gt``/``le``/``lt``); a ``Literal[...]`` type makes a dropdown.
  ``json_schema_extra`` may add ``group`` (fields of a group are shown
  together; several groups become tabs), ``row`` (fields with the same row are
  shown on one line), ``none_as`` (``None`` is shown as this value, which is
  saved back as ``None``) and ``choices`` (labels for the dropdown values).
  A class that runs several plugin names declares ``Params`` as a mapping
  ``{name: model}``.
- ``params_section``: the YAML section the options live in (default: the
  plugin's name).
- ``label``: the text in the method picker; ``description``: the text shown
  under it (default: the class docstring's first paragraph).

This module turns those declarations into :class:`FieldSpec` lists and applies
the rules every GUI shares: what to show for a YAML (its value, else the
default), what to save (a key the YAML has, or one the user changed), and how
to report a bad value. A GUI only draws :class:`FieldSpec` (TraitsUI:
``openptv2.gui.params_form``); a plugin never imports a toolkit.
docs/plans/archive/2026-12-05-method-pickers-and-generated-forms.md.
"""

from __future__ import annotations

import inspect
import types
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Union, get_args, get_origin

import annotated_types
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined

#: The kinds of field a GUI has to draw.
KINDS = ("bool", "int", "float", "choice", "text")


@dataclass(frozen=True)
class FieldSpec:
    """One option of a plugin, as a GUI draws it."""

    name: str
    kind: str                      # one of KINDS
    label: str
    help: str
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False
    exclusive_maximum: bool = False
    choices: tuple[tuple[Any, str], ...] = ()
    group: str = ""
    row: str = ""
    none_as: Any = None            # shown for None, saved back as None
    optional: bool = False         # None is a valid value
    yaml_text: bool = False        # kind "text" holding a value that is not a string (typed as YAML)

    def show(self, value: Any) -> Any:
        """The value as the form shows it."""
        if value is None and self.none_as is not None:
            return self.none_as
        if self.kind == "text":
            if value is None:
                return ""
            if self.yaml_text:
                import yaml

                return yaml.safe_dump(value, default_flow_style=True).strip().removesuffix("...").strip()
            return str(value)
        return value

    def value(self, shown: Any) -> Any:
        """The value to save for what the form shows."""
        if self.none_as is not None and shown == self.none_as:
            return None
        if self.kind == "text":
            text = str(shown)
            if text.strip() == "" and self.optional:
                return None
            if self.yaml_text:
                import yaml

                try:
                    return yaml.safe_load(text)
                except yaml.YAMLError:
                    return text  # validation names the field
            return text
        return shown


@dataclass(frozen=True)
class Method:
    """A method offered for a stage: what the picker shows and where its options are."""

    name: str
    label: str
    description: str
    plugin_cls: Any
    model: type[BaseModel] | None
    section: str


def params_model(plugin_cls: Any, name: str | None = None) -> type[BaseModel] | None:
    """The plugin's declared ``Params`` model (for ``name`` if it declares several), or None."""
    declared = getattr(plugin_cls, "Params", None)
    if isinstance(declared, Mapping):
        declared = declared.get(name) if name is not None else None
    if isinstance(declared, type) and issubclass(declared, BaseModel):
        return declared
    return None


def params_section(plugin_cls: Any, name: str) -> str:
    """The YAML section of the plugin's options: ``params_section``, else its name."""
    section = getattr(plugin_cls, "params_section", None)
    return str(section) if section else name


def _first_paragraph(doc: str | None) -> str:
    text = inspect.cleandoc(doc or "")
    return " ".join(text.split("\n\n", 1)[0].split()) if text else ""


def plugin_label(plugin_cls: Any, name: str) -> str:
    """The picker text: the class's ``label``, else the plugin's name."""
    label = getattr(plugin_cls, "label", None)
    return str(label) if label else name


def plugin_description(plugin_cls: Any) -> str:
    """The text under the picker: the class's ``description``, else its docstring's first paragraph."""
    described = getattr(plugin_cls, "description", None)
    if described:
        return " ".join(str(described).split())
    return _first_paragraph(getattr(plugin_cls, "__doc__", None))


def method(name: str, plugin_cls: Any, *, label: str | None = None, description: str | None = None) -> Method:
    """A :class:`Method` for a plugin class run under ``name``."""
    return Method(
        name=name,
        label=label or plugin_label(plugin_cls, name),
        description=description if description is not None else plugin_description(plugin_cls),
        plugin_cls=plugin_cls,
        model=params_model(plugin_cls, name),
        section=params_section(plugin_cls, name),
    )


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1 and len(get_args(annotation)) == 2:
            return args[0], True
    return annotation, False


def _bounds(metadata: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in metadata:
        if isinstance(m, annotated_types.Ge):
            out["minimum"] = m.ge
        elif isinstance(m, annotated_types.Gt):
            out["minimum"], out["exclusive_minimum"] = m.gt, True
        elif isinstance(m, annotated_types.Le):
            out["maximum"] = m.le
        elif isinstance(m, annotated_types.Lt):
            out["maximum"], out["exclusive_maximum"] = m.lt, True
    return out


def field_specs(model: type[BaseModel] | None) -> list[FieldSpec]:
    """The fields of a ``Params`` model, in declaration order. Every field needs a default."""
    if model is None:
        return []
    specs = []
    for name, info in model.model_fields.items():
        if info.default is PydanticUndefined and info.default_factory is None:
            raise TypeError(f"{model.__name__}.{name}: a plugin option needs a default")
        default = info.get_default(call_default_factory=True)
        extra: dict[str, Any] = dict(info.json_schema_extra) if isinstance(info.json_schema_extra, dict) else {}
        base, optional = _unwrap_optional(info.annotation)
        none_as = extra.get("none_as")
        choices: tuple[tuple[Any, str], ...] = ()
        yaml_text = False
        if get_origin(base) is Literal:
            kind = "choice"
            labels = extra.get("choices")
            labels = labels if isinstance(labels, dict) else {}
            choices = tuple((v, str(labels.get(v, v))) for v in get_args(base))
        elif base is bool:
            kind = "bool"
        elif base is int and (not optional or none_as is not None):
            kind = "int"
        elif base in (float, int) and (not optional or none_as is not None):
            kind = "float"
        elif base is str:
            kind = "text"
        else:  # an optional number without none_as, a list, ...: typed as YAML
            kind, yaml_text = "text", True
        specs.append(FieldSpec(
            name=name,
            kind=kind,
            label=info.title or name,
            help=" ".join((info.description or "").split()),
            default=default,
            choices=choices,
            group=str(extra.get("group", "")),
            row=str(extra.get("row", "")),
            none_as=none_as,
            optional=optional,
            yaml_text=yaml_text,
            **_bounds(info.metadata),
        ))
    return specs


def shown_values(model: type[BaseModel] | None, section: Mapping[str, Any] | None) -> dict[str, Any]:
    """The value of each option for a YAML section: the section's, else the declared default."""
    section = section or {}
    return {s.name: section[s.name] if s.name in section else s.default for s in field_specs(model)}


def values_to_write(
    model: type[BaseModel] | None, section: Mapping[str, Any] | None, values: Mapping[str, Any]
) -> dict[str, Any]:
    """The options to save: those the section already has, and those that differ from the default.

    Opening a form and pressing OK then leaves a YAML as it was."""
    section = section or {}
    out = {}
    for s in field_specs(model):
        if s.name not in values:
            continue
        if s.name in section or values[s.name] != s.default:
            out[s.name] = values[s.name]
    return out


def _messages(model: type[BaseModel], err: ValidationError, label_of: Mapping[str, str]) -> list[tuple[str, str]]:
    out = []
    for e in err.errors():
        key = str(e["loc"][0]) if e["loc"] else ""
        out.append((key, f"{label_of.get(key, key)}: {e['msg']}"))
    return out


def problems(model: type[BaseModel] | None, values: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(field, "Label: what is wrong")`` for each value the model refuses; empty if all are fine."""
    if model is None:
        return []
    try:
        model.model_validate(dict(values))
    except ValidationError as err:
        return _messages(model, err, {s.name: s.label for s in field_specs(model)})
    return []


def check_section(model: type[BaseModel] | None, section: Mapping[str, Any] | None, where: str) -> list[str]:
    """Problems with the declared keys a YAML section has, as ``"<where>.<key>: ... (got ...)"``.

    Keys the model does not declare are left alone (a section is shared: ``track`` holds
    every tracker's keys)."""
    if model is None or not isinstance(section, Mapping):
        return []
    present = {k: section[k] for k in model.model_fields if k in section}
    try:
        model.model_validate(present)
    except ValidationError as err:
        out = []
        for e in err.errors():
            key = str(e["loc"][0]) if e["loc"] else ""
            got = f" (got {present[key]!r})" if key in present else ""
            out.append(f"{where}.{key}: {e['msg']}{got}")
        return out
    return []

