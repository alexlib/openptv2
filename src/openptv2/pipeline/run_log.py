"""The run log: every run, from the GUI, batch or a script, in one append-only file.

``<experiment folder>/run_log.jsonl`` (the YAML's folder) sits outside the run
store, so it survives the store being overwritten. Each run writes two JSON
lines with one run id: ``started`` before anything runs, then ``finished`` or
``failed`` (with the error). See docs/plans/archive/2026-12-04-yaml-source-of-truth.md,
decisions 8-10.

A started line records the YAML (path and SHA-256), the output store, frames,
steps, plugins, versions, how the run was started, and the SHA-256 of the
input files the YAML names: calibration (``.ori`` and ``.addpar``), the
background masks, the ROI polygons; images by name pattern and count only.

Runs nest: a batch run opens one run for both steps, and each stage the plugin
loader runs inside it joins that run instead of logging its own. A started line
that can't be written stops the run (a run is logged or doesn't run); a closing
line that can't be written is only warned about, since the results exist.

Toolkit-free: no GUI import here.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import platform
import sys
import time
import uuid
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = 1
LOG_NAME = "run_log.jsonl"

_IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class RunEntry:
    """One run being logged. ``stages`` collects what actually ran."""

    run_id: str
    log_path: Path
    yaml_path: Path | None
    inputs: dict[str, Any]
    t0: float
    stages: list[dict[str, Any]] = field(default_factory=list)
    cleared: set[str] = field(default_factory=set)  # stores whose stale results this run cleared


_CURRENT: contextvars.ContextVar[RunEntry | None] = contextvars.ContextVar(
    "openptv2_current_run", default=None
)


def current_run() -> RunEntry | None:
    """The run being logged in this process, if any."""
    return _CURRENT.get()


def file_sha256(path: Path | str) -> str | None:
    """SHA-256 of a file, or None if it doesn't exist."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _shown(path: Path, folder: Path) -> str:
    """A path relative to the log's folder when it is inside it, else absolute."""
    try:
        return path.resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve(name: str, folder: Path) -> Path:
    p = Path(str(name).replace("\\", "/"))
    return p if p.is_absolute() else folder / p


def _calibration_files(params: dict, folder: Path) -> list[Path]:
    """The files the run engine reads a camera's calibration from (``pipeline.calibration.calibration_files``:
    ``cal_ori.img_ori``, else ``ptv.img_cal`` plus ``.ori``), with their ``.addpar``."""
    from openptv2.pipeline.calibration import calibration_files

    n = int(params.get("num_cams") or max(len((params.get("cal_ori") or {}).get("img_ori") or []),
                                          len((params.get("ptv") or {}).get("img_cal") or [])))
    out = []
    for ori, addpar in calibration_files(params, n):
        if ori:
            out += [_resolve(ori, folder), _resolve(addpar, folder)]
    return out


def _mask_files(params: dict, folder: Path, num_cams: int) -> list[Path]:
    """The background images subtracted when ``masking.mask_flag`` is on."""
    masking = params.get("masking") or {}
    base = masking.get("mask_base_name") or ""
    if not masking.get("mask_flag") or not base:
        return []
    from openptv2.background import background_path

    return [background_path(base, i_cam, folder) for i_cam in range(num_cams)]


def _image_count(pattern: str, folder: Path, frames: tuple[int, int] | None) -> int:
    if frames is None or "%" not in pattern:
        return int(_resolve(pattern, folder).is_file())
    n = 0
    for frame in range(frames[0], frames[1] + 1):
        try:
            p = _resolve(pattern % frame, folder)
        except (TypeError, ValueError):
            return 0
        if p.is_file() or any(p.with_name(p.name + s).is_file() for s in _IMAGE_SUFFIXES):
            n += 1
    return n


def input_files(
    params: dict, folder: Path | str, frames: tuple[int, int] | None = None
) -> dict[str, Any]:
    """SHA-256 of the input files a run reads (None for a file that is missing),
    keyed by path relative to ``folder``; images as name pattern and count."""
    folder = Path(folder)
    num_cams = int(params.get("num_cams") or len((params.get("ptv") or {}).get("img_cal") or []))

    def hashed(paths: list[Path]) -> dict[str, str | None]:
        return {_shown(p, folder): file_sha256(p) for p in paths}

    roi = [folder / f"mask_{i}.txt" for i in range(num_cams)]  # roi_mask.mask_file_path
    images = [
        {"pattern": str(pat), "count": _image_count(str(pat), folder, frames)}
        for pat in (params.get("sequence") or {}).get("base_name") or []
    ]
    return {
        "calibration": hashed(_calibration_files(params, folder)),
        "masks": hashed(_mask_files(params, folder, num_cams)),
        "roi_masks": hashed([p for p in roi if p.is_file()]),
        "images": images,
    }


def _versions() -> dict[str, str]:
    import numpy

    from openptv2.version import __version__

    return {"openptv2": __version__, "python": platform.python_version(), "numpy": numpy.__version__}


def _append(log_path: Path, line: dict[str, Any]) -> None:
    """One JSON line, written in one call (appends from one process don't interleave)."""
    text = json.dumps(line, default=str, sort_keys=False) + "\n"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(text)


@contextmanager
def logged_run(
    yaml_path: Path | str | None,
    *,
    source: str,
    steps: list[str],
    params: dict | None = None,
    folder: Path | str | None = None,
    frames: tuple[int, int] | None = None,
    plugins: dict[str, str] | None = None,
    store: Path | str | None = None,
    command: list[str] | None = None,
    execution: dict[str, Any] | None = None,
    overrides: Any = None,
) -> Iterator[RunEntry]:
    """Log one run around the ``with`` body; joins the run already being logged.

    ``yaml_path`` is the YAML the run follows (None: a script's run with no YAML
    file; then ``folder`` says where the log goes). ``params`` are the
    parameters the run uses (default: the YAML file's), from which the input
    files are found. ``overrides`` (a ``config.overrides.YamlOverrides``): what
    the command line wrote into the YAML before the run; logged with each
    key's old and new value, and the file's previous text when it changed.
    """
    outer = _CURRENT.get()
    if outer is not None:
        yield outer
        return

    yp = Path(yaml_path).resolve() if yaml_path is not None and Path(yaml_path).is_file() else None
    log_folder = yp.parent if yp is not None else Path(folder if folder is not None else ".").resolve()
    if params is None:
        params = {}
        if yp is not None:
            import yaml

            params = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
    entry = RunEntry(
        run_id=uuid.uuid4().hex,
        log_path=log_folder / LOG_NAME,
        yaml_path=yp,
        inputs=input_files(params, log_folder, frames),
        t0=time.perf_counter(),
    )
    yaml_sha = file_sha256(yp) if yp is not None else None
    input_path = None
    if yp is not None:
        try:
            from openptv2.storage.run_store import input_store

            input_path = input_store(yp)
        except Exception:  # a bad input.store: the run itself says so
            input_path = None
    written_by = store_written_by(Path(store), yp) if store is not None and yp is not None else None
    if written_by is not None and store is not None and yp is not None:
        warnings.warn(
            StoreOverwriteWarning(
                f"{Path(store).name} was last written by {written_by['yaml']} (run {written_by.get('run_id')}); "
                f"this run of {yp.name} writes over it. To keep both results, give {yp.name} "
                "another output.store."
            ),
            stacklevel=3,
        )
    started = {
        "schema": SCHEMA,
        "run_id": entry.run_id,
        "event": "started",
        "time": _now(),
        "source": source,
        "command": list(command) if command is not None else list(sys.argv),
        "yaml": _shown(yp, log_folder) if yp is not None else None,
        "yaml_sha256": yaml_sha,
        "yaml_sha256_before": getattr(overrides, "sha256_before", None) or yaml_sha,
        "overrides": dict(getattr(overrides, "changes", None) or {}),
        "notes": list(getattr(overrides, "notes", None) or []),
        "previous_yaml": getattr(overrides, "previous_text", None),
        "store": _shown(Path(store), log_folder) if store is not None else None,
        "input_store": _shown(input_path, log_folder) if input_path is not None else None,
        "store_written_by": written_by,
        "frames": list(frames) if frames is not None else None,
        "steps": list(steps),
        "plugins": dict(plugins or {}),
        "execution": dict(execution or {}),
        "versions": _versions(),
        "inputs": entry.inputs,
    }
    _append(entry.log_path, started)  # can't log: don't run

    token = _CURRENT.set(entry)
    try:
        yield entry
    except BaseException as exc:
        _close(entry, "failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        _close(entry, "finished")
    finally:
        _CURRENT.reset(token)


class StoreOverwriteWarning(UserWarning):
    """A run writes over a store whose last run followed another YAML."""


def yaml_from_store(yaml_path: Path | str, store: Path | str) -> str:
    """The YAML's path seen from the store: the same when the experiment folder
    is moved or synced elsewhere, unlike an absolute path."""
    return Path(os.path.relpath(Path(yaml_path).resolve(), Path(store).resolve())).as_posix()


def store_written_by(store: Path, yaml_path: Path) -> dict | None:
    """The YAML of the store's last run, when it isn't ``yaml_path`` (decision
    4); None when it is, or the store is new, or its runs don't say. Records
    copied from an input store (``input.store``) don't count."""
    if not store.is_dir():
        return None
    try:
        from openptv2.storage import RunStore

        records = RunStore(store, mode="r").read_plugin_runs()
    except Exception:
        return None
    last = next((r for r in reversed(records) if r.get("yaml") and not r.get("from_input_store")), None)
    if last is None:
        return None
    if "yaml_from_store" in last:
        same = last["yaml_from_store"] == yaml_from_store(yaml_path, store)
    elif Path(last["yaml"]).is_absolute():
        same = Path(last["yaml"]).resolve() == Path(yaml_path).resolve()
    else:  # an older record, relative to where that run started
        same = Path(last["yaml"]).name == Path(yaml_path).name
    if same:
        return None
    return {"yaml": str(last["yaml"]), "run_id": last.get("run_id"), "time": last.get("time")}


@contextmanager
def joined_run(entry: RunEntry | None) -> Iterator[RunEntry | None]:
    """In a worker process: take part in the parent's run, writing nothing (the
    parent logs it). With no run given, or one already current, a no-op."""
    if entry is None or _CURRENT.get() is not None:
        yield _CURRENT.get()
        return
    token = _CURRENT.set(entry)
    try:
        yield entry
    finally:
        _CURRENT.reset(token)


def _close(entry: RunEntry, event: str, error: str | None = None) -> None:
    line: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": entry.run_id,
        "event": event,
        "time": _now(),
        "duration_s": round(time.perf_counter() - entry.t0, 3),
        "stages": entry.stages,
        "yaml_sha256": file_sha256(entry.yaml_path) if entry.yaml_path is not None else None,
    }
    if error is not None:
        line["error"] = error
    try:
        _append(entry.log_path, line)
    except OSError as exc:
        warnings.warn(f"could not write the end of run {entry.run_id} to {entry.log_path}: {exc}", stacklevel=3)


def read_run_log(folder: Path | str) -> list[dict[str, Any]]:
    """All lines of a folder's run log, oldest first (a damaged line is skipped)."""
    path = Path(folder) / LOG_NAME
    if not path.is_file():
        return []
    out = []
    for text in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(text))
        except json.JSONDecodeError:
            continue
    return out
