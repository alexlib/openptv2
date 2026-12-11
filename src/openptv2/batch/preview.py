"""Preview a run on a few frames, rerunning only the stages a change affects.

    openptv preview parameters_Run1.yaml --frames 5

The preview works in ``<experiment>/.preview/<yaml name>/``: links to the experiment's images,
calibration and plugins, its own copy of the YAML and its own ``res/``. The experiment's run
store, run log and caches are never touched.

Each stage has a key: a hash of what it reads. Anything not known to be read only by a later stage
counts for the earliest one, so a doubtful change reruns more, never less. docs/plans/
2026-12-05-split-detection-correspondence.md, step 4.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from openptv2.background import background_path
from openptv2.config.parameter_models import migrate_sequence_selection

STAGES = ("detection", "correspondence", "tracking")
_BATCH_MODE = {"detection": "detect", "correspondence": "match", "tracking": "tracking"}
FOLDER = ".preview"
STORE = "res/preview.zarr"

#: YAML sections no stage reads (calibration tools, and where results go)
_UNUSED = ("output", "input", "sortgrid", "shaking", "dumbbell", "orient", "examine", "man_ori",
           "man_ori_coordinates", "multi_planes", "plugins")
#: what only the correspondence stage (and those after it) reads
_MATCHING_SECTIONS = ("criteria",)
_MATCHING_PTV = ("triangulation", "shared_pass", "light_check")
#: what only tracking reads
_TRACKING_SECTIONS = ("track", "trajectories")


@dataclass
class StageRun:
    stage: str
    method: str
    reused: bool
    seconds: float


@dataclass
class PreviewResult:
    first: int
    last: int
    stages: list[StageRun]
    particles: list[float]  # mean per frame, per camera
    points: float  # mean 3D points per frame
    linked: float | None = None  # share of points that continue into the next frame
    step_median: float | None = None  # [mm/frame]
    step_max: float | None = None
    workspace: Path = field(default_factory=Path)

    def text(self) -> str:
        lines = [f"Preview of frames {self.first}-{self.last}"]
        for s in self.stages:
            how = "kept from the last preview" if s.reused else f"run in {s.seconds:.1f} s"
            lines.append(f"  {s.stage} ({s.method}): {how}")
        lines.append("Particles per camera and frame: " + ", ".join(f"{n:.0f}" for n in self.particles))
        lines.append(f"3D points per frame: {self.points:.0f}")
        if self.linked is None:
            lines.append("No links: tracking needs at least two frames.")
        else:
            lines.append(f"Points that continue into the next frame: {100 * self.linked:.0f} %")
        if self.step_median is not None:
            lines.append(f"Step of those links: median {self.step_median:.2f}, largest {self.step_max:.2f} mm/frame")
        return "\n".join(lines)


def _signature(paths: list[Path]) -> list:
    out: list[list] = []
    for path in sorted(paths):
        try:
            stat = path.stat()
        except OSError:
            out.append([str(path), None])
            continue
        out.append([str(path), stat.st_size, stat.st_mtime_ns])
    return out


def _files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts] if folder.is_dir() else []


def _images(root: Path, params: dict, first: int, last: int) -> list[Path]:
    names = (params.get("sequence") or {}).get("base_name") or []
    if (params.get("ptv") or {}).get("splitter"):
        names = names[:1]
    out = []
    for name in names:
        for frame in range(first, last + 1):
            try:
                out.append(root / (str(name) % frame))
            except (TypeError, ValueError):
                out.append(root / str(name))
    return out


def stage_keys(params: dict, root: Path, names: dict, sections: dict, first: int, last: int) -> dict:
    """stage -> hash of what it reads. ``sections``: stage -> the YAML section of its method's options."""
    from openptv2.version import __version__

    earliest = {k: v for k, v in params.items() if k not in _UNUSED}
    later: dict[str, dict] = {"correspondence": {}, "tracking": {}}
    for section in _TRACKING_SECTIONS:
        if section in earliest:
            later["tracking"][section] = earliest.pop(section)
    for section in _MATCHING_SECTIONS:
        if section in earliest:
            later["correspondence"][section] = earliest.pop(section)
    ptv = dict(earliest.get("ptv") or {})
    later["correspondence"]["ptv"] = {k: ptv.pop(k) for k in _MATCHING_PTV if k in ptv}
    earliest["ptv"] = ptv
    for stage in ("correspondence", "tracking"):
        own = sections.get(stage)
        if own and own in earliest:
            later[stage][own] = earliest.pop(own)

    mask = (params.get("masking") or {}).get("mask_base_name")
    masks = [background_path(mask, c, root) for c in range(int(params.get("num_cams") or 4))] if mask else []
    read = {
        "detection": {"yaml": earliest, "frames": [first, last], "version": __version__,
                      "files": _signature(_images(root, params, first, last) + masks
                                          + _files(root / "plugins") + list(root.glob("*roi*")))},
        "correspondence": {"yaml": later["correspondence"], "files": _signature(_files(root / "cal"))},
        "tracking": {"yaml": later["tracking"]},
    }
    keys, before = {}, ""
    for stage in STAGES:
        text = json.dumps([before, names[stage], read[stage]], sort_keys=True, default=str)
        before = keys[stage] = hashlib.sha256(text.encode()).hexdigest()
    return keys


def _link_workspace(root: Path, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    skip = {"res", FOLDER, "run_log.jsonl"}
    for entry in root.iterdir():
        if entry.name in skip or entry.suffix in (".yaml", ".yml", ".zarr"):
            continue
        target = workspace / entry.name
        if target.is_symlink() or target.exists():
            continue
        try:
            target.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        except OSError as exc:
            raise RuntimeError(f"the preview needs links to the experiment's files, and could not make one: {exc}") from exc


def _copy_stored_targets(yaml_path: Path, store_path: Path, first: int, last: int, num_cams: int) -> None:
    """Detection "existing": the preview matches the experiment's stored particles."""
    from openptv2.storage import RunStore, find_existing_store

    source_path = find_existing_store(yaml_path)
    if source_path is None:
        raise FileNotFoundError("detection 'existing' keeps stored particles, but this experiment has no run store yet")
    source, target = RunStore(source_path, mode="r"), RunStore(store_path, mode="a")
    for frame in range(first, last + 1):
        for cam in range(num_cams):
            if source.has_targets(cam, frame):
                target.write_targets(cam, frame, source.read_targets(cam, frame))


def _summary(store_path: Path, first: int, last: int, num_cams: int) -> dict[str, Any]:
    from openptv2.storage import RunStore

    store = RunStore(store_path, mode="r")
    frames = range(first, last + 1)
    out: dict[str, Any] = {
        "particles": [float(np.mean([store.num_targets(c, f) for f in frames])) for c in range(num_cams)],
        "points": float(np.mean([len(store.read_correspondences(f)[0]) for f in frames])),
    }
    linked = total = 0
    steps: list[float] = []
    for f in range(first, last):
        if not (store.has_linkage(f) and store.has_linkage(f + 1)):
            continue
        _, nxt, pos = store.read_linkage(f)
        _, _, pos_next = store.read_linkage(f + 1)
        nxt = np.asarray(nxt)
        has = (nxt >= 0) & (nxt < len(pos_next))
        linked += int(has.sum())
        total += len(nxt)
        steps.extend(np.linalg.norm(np.asarray(pos_next)[nxt[has]] - np.asarray(pos)[has], axis=1))
    if total:
        out["linked"] = linked / total
    if steps:
        out["step_median"], out["step_max"] = float(np.median(steps)), float(np.max(steps))
    return out


def preview(
    yaml_file: str | Path, frames: int = 5, parameters: dict | None = None, fresh: bool = False
) -> PreviewResult:
    """Run the stages on the first ``frames`` frames of the sequence, reusing what an earlier preview
    computed if nothing it reads has changed. ``parameters``: preview these instead of the file's
    (a dialog's unsaved values). ``fresh``: rerun everything."""
    from openptv2.batch.pyptv_batch import resolve_selected_plugins, run_batch
    from openptv2.plugins.loader import stage_methods, tracking_methods

    yaml_path = Path(yaml_file).resolve()
    root = yaml_path.parent
    params = copy.deepcopy(parameters) if parameters is not None else yaml.safe_load(yaml_path.read_text())
    migrate_sequence_selection(params)
    sequence = params.get("sequence") or {}
    first = int(sequence["first"])
    last = min(int(sequence["last"]), first + max(1, int(frames)) - 1)
    num_cams = int(params["num_cams"])

    class _PM:
        parameters = params

    names = dict(zip(STAGES, resolve_selected_plugins(_PM)))
    offered = {"correspondence": stage_methods("correspondence", root / "plugins"),
               "tracking": tracking_methods(root / "plugins")}
    tracker = (params.get("track") or {}).get("tracker") if names["tracking"] == "default" else names["tracking"]
    chosen = {"correspondence": names["correspondence"], "tracking": tracker or "two_phase"}
    sections = {stage: offered[stage][name].section for stage, name in chosen.items() if name in offered[stage]}
    keys = stage_keys(params, root, {**names, "tracking": chosen["tracking"]}, sections, first, last)

    workspace = root / FOLDER / yaml_path.stem
    _link_workspace(root, workspace)
    cache_file = workspace / "cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.is_file() and not fresh else {}
    store_path = workspace / STORE
    if not store_path.is_dir():
        cache = {}
    stale = [stage for stage in STAGES if cache.get(stage) != keys[stage]]
    # a tracker that rewrote the matching (merged-blob rounds, shared-blob correction) leaves it changed
    if "tracking" in stale and cache.get("matching_changed") and "correspondence" not in stale:
        stale.insert(0, "correspondence")
    if "detection" in stale:
        shutil.rmtree(workspace / "res", ignore_errors=True)  # old results and method caches
        cache = {}

    mine = copy.deepcopy(params)
    mine["sequence"] = {**sequence, "first": first, "last": last}
    mine["output"] = {"store": STORE}
    mine.pop("input", None)
    preview_yaml = workspace / yaml_path.name
    preview_yaml.write_text(yaml.safe_dump(mine, sort_keys=False))
    (workspace / "res").mkdir(exist_ok=True)

    runs = []
    for stage in STAGES:
        method = chosen["tracking"] if stage == "tracking" else names[stage]
        if stage not in stale or (stage == "tracking" and last == first):
            runs.append(StageRun(stage, method, True, 0.0))
            continue
        for name in STAGES[STAGES.index(stage):]:
            cache.pop(name, None)  # until it has run, nothing from here on can be trusted
        cache_file.write_text(json.dumps(cache))
        if stage == "detection" and method == "existing":
            _copy_stored_targets(yaml_path, store_path, first, last, num_cams)
        started = time.perf_counter()
        run_batch(preview_yaml, first, last, mode=_BATCH_MODE[stage])
        runs.append(StageRun(stage, method, False, time.perf_counter() - started))
        cache[stage] = keys[stage]
        if stage == "correspondence":
            cache["matching_changed"] = False
        if stage == "tracking":
            track = params.get("track") or {}
            cache["matching_changed"] = bool(track.get("holistic_rounds") or track.get("shared_correction"))
        cache_file.write_text(json.dumps(cache))

    return PreviewResult(first, last, runs, workspace=workspace, **_summary(store_path, first, last, num_cams))


def main(argv: list[str] | None = None) -> None:
    import argparse
    import contextlib
    import io

    parser = argparse.ArgumentParser(prog="openptv preview", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--frames", type=int, default=5, help="how many frames from the start of the sequence")
    parser.add_argument("--fresh", action="store_true", help="rerun every stage")
    parser.add_argument("--verbose", action="store_true", help="show what the stages print")
    args = parser.parse_args(argv)
    quiet = contextlib.nullcontext() if args.verbose else contextlib.redirect_stdout(io.StringIO())
    with quiet:
        result = preview(args.yaml_file, args.frames, fresh=args.fresh)
    print(result.text())


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
