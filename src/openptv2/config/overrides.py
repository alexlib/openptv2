"""Command-line overrides are written into the YAML before the run.

The YAML file is the run's only source of truth: when batch is told to run with
values that differ from the file (another tracker, frame range, output store,
...), it writes them into the file first, once, from the parent process, so the
file describes the results it last produced. The run log keeps every changed
key with its old and new value and the file's previous text.
docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 5-7.

Only the overridden keys change; the rest of the file is kept as it was (key
order kept; comments are not, as with the GUI's save). A tracker choice is
written as the GUI's Tracking dialog writes it (``apply_tracking_setup``).

Toolkit-free.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from openptv2.config.parameter_models import migrate_sequence_selection


class YamlNotWritableError(PermissionError):
    """The YAML would change but can't be written: the run doesn't start."""


@dataclass
class YamlOverrides:
    """What writing the overrides did to the YAML."""

    yaml_path: Path
    sha256_before: str
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)  # "track.tracker": {"old", "new"}
    previous_text: str | None = None  # the file before, only when it changed
    notes: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.changes)


def output_store_value(output: str) -> str:
    """``--output``: a bare name (``run_b.zarr``) goes under ``res/``, as the old
    flag's copy did; a path is relative to the YAML's folder, or absolute."""
    value = str(output).replace("\\", "/")
    if not value.endswith(".zarr"):
        raise ValueError(f"--output must name a .zarr store, got {output!r}")
    return value if "/" in value else f"res/{value}"


def _flat(data: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(data, dict):
        return {prefix: data} if prefix else {}
    out: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(_flat(value, name))
        else:
            out[name] = value
    return out


def _section(data: dict, name: str) -> dict:
    sec = data.get(name)
    if not isinstance(sec, dict):
        sec = {}
        data[name] = sec
    return sec


def _apply_tracker(data: dict, tracker: str | None, track: dict[str, Any] | None, notes: list[str]) -> None:
    from openptv2.tracking_setup import apply_tracking_setup, resolve_tracking_setup

    track_cfg = dict(data.get("track") or {})
    track_cfg.update(track or {})
    plugins = dict(data.get("plugins") or {})
    setup = resolve_tracking_setup(track_cfg, plugins, name=tracker)
    notes.extend(setup.notes)
    if setup.custom:
        track_cfg["tracker"] = setup.tracker
        plugins["selected_tracking"] = setup.tracker
    else:
        track_cfg, plugins = apply_tracking_setup(setup, track_cfg, plugins)
    data["track"] = track_cfg
    data["plugins"] = plugins


def write_overrides(
    yaml_path: Path | str,
    *,
    tracker: str | None = None,
    detection_plugin: str | None = None,
    correspondence_plugin: str | None = None,
    output: str | None = None,
    first: int | None = None,
    last: int | None = None,
    track: dict[str, Any] | None = None,
) -> YamlOverrides:
    """Write the given values into the YAML, if any differs from it.

    ``tracker``: ``--tracker`` / ``--tracking-plugin`` (``"default"`` or None:
    the YAML's own); ``track``: ``--direction``, ``--holistic-rounds``,
    ``--shared-correction``, ``--align-4cam`` as ``track`` keys;
    ``detection_plugin`` / ``correspondence_plugin``: ``plugins.selected_detection`` /
    ``selected_correspondence``; ``output``:
    ``output.store`` (see :func:`output_store_value`); ``first``/``last``: the
    ``sequence`` section. None leaves a value as the file has it.
    """
    path = Path(yaml_path)
    text = path.read_text(encoding="utf-8")
    # the file's bytes, as every other hash of the YAML: on Windows the text has other line ends
    result = YamlOverrides(yaml_path=path, sha256_before=hashlib.sha256(path.read_bytes()).hexdigest())
    data = yaml.safe_load(text) or {}
    new = copy.deepcopy(data)

    if first is not None:
        _section(new, "sequence")["first"] = int(first)
    if last is not None:
        _section(new, "sequence")["last"] = int(last)
    if detection_plugin is not None or correspondence_plugin is not None:
        migrate_sequence_selection(new)  # one way of saying each choice in the saved file
        plugins = _section(new, "plugins")
        plugins.pop("selected_sequence", None)
        if detection_plugin is not None:
            plugins["selected_detection"] = str(detection_plugin)
        if correspondence_plugin is not None:
            plugins["selected_correspondence"] = str(correspondence_plugin)
    if output is not None:
        _section(new, "output")["store"] = output_store_value(output)
    if (tracker is not None and tracker != "default") or track:
        _apply_tracker(new, tracker if tracker != "default" else None, track, result.notes)

    before, after = _flat(data), _flat(new)
    changes = {
        key: {"old": before.get(key), "new": after.get(key)}
        for key in list(before) + [k for k in after if k not in before]
        if before.get(key) != after.get(key) or (key in before) != (key in after)
    }
    if not changes:
        return result

    # whenever batch saves a YAML it names the store explicitly (decision 3)
    if not (isinstance(new.get("output"), dict) and new["output"].get("store")):
        from openptv2.storage import default_store_name

        store = default_store_name(path.parent)
        _section(new, "output")["store"] = store
        changes["output.store"] = {"old": None, "new": store}

    if not os.access(path, os.W_OK):
        raise YamlNotWritableError(
            f"{path} is not writable, but the command line changes it ({', '.join(sorted(changes))}); "
            "the YAML must describe the run, so the run does not start. Make the file writable, "
            "or run with a copy of it."
        )
    _replace(path, yaml.safe_dump(new, default_flow_style=False, sort_keys=False))
    result.changes = changes
    result.previous_text = text
    return result


def _replace(path: Path, text: str) -> None:
    """Write via a temporary file in the same folder, so a crash never leaves half a YAML."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, path.stat().st_mode & 0o7777)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
