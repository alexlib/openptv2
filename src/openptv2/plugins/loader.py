"""Resolve and run sequence/tracking plugins.

Single resolution path shared by the GUI (``openptv2.gui.ptv``) and the batch
pipeline (``openptv2.batch.pyptv_batch_plugins``). Resolution order:

1. Built-in plugins shipped in this package (``STAGES`` /
   ``BUILTIN_TRACKING_PLUGINS``).
2. Third-party plugins registered via the ``openptv2.plugins`` entry-point
   group.
3. An experiment-local ``plugins/`` directory (defaults to
   ``<cwd>/plugins``), for one-off per-dataset scripts that don't warrant
   shipping in the package or a separate distribution.

Legacy ``ext_sequence_*`` / ``ext_tracker_*`` names (from when plugins lived
in per-experiment ``plugins/`` folders) still resolve, via ``LEGACY_ALIASES``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, cast

_log = logging.getLogger(__name__)

_DEPRECATED_TRACKING_PLUGINS = frozenset({
    "fast",
    "fast_3d",
    "priority_segment_3d",
    "openptv_fast_3d",
    "cython_3d",
    "cython_3d_tracking",
    "standard_forward",
    "two_directional",
    "four_be",
    "4be",
    "full_multipass",
    "trackcorr",
    "cython_epipolar",
    "cython_epipolar_tracking",
    "openptv_epipolar",
})

# Still resolvable by name (saved YAMLs, scripts), but not offered in pickers: use the kept trackers
# ``two_phase`` (default), ``trackcorr`` and ``fast_3d``; ``holistic_rounds`` > 0 adds the merged-blob loop.
RETIRED_TRACKING_PLUGINS = frozenset({
    "4be", "four_be", "hybrid_deltat_3d", "multi_deltat_3d", "splitter_tracking",
    "unified", "unified_tracking", "holistic",
})

# The detection and correspondence stages (docs/plans/archive/2026-12-05-split-detection-correspondence.md).
# Built-ins are tried first in resolve_plugin_module, so an experiment-local file can never shadow
# them -- deliberately. The old combined "sequence" names are translated by
# openptv2.config.parameter_models.OLD_SEQUENCE_NAMES.
BUILTIN_DETECTION_PLUGINS = {
    "default": "openptv2.plugins.default_detection",
    "bubble": "openptv2.plugins.bubble_detection",
    "soap_bubble": "openptv2.plugins.soap_bubble_detection",
    "contour": "openptv2.plugins.contour_detection",
    "rembg": "openptv2.plugins.rembg_detection",
    "rembg_contour": "openptv2.plugins.rembg_contour_detection",
    "existing": "openptv2.plugins.existing_detection",
}

BUILTIN_CORRESPONDENCE_PLUGINS = {
    "default": "openptv2.plugins.default_correspondence",
}

#: stage -> (the plugin class, its method, the built-ins)
STAGES = {
    "detection": ("Detection", "do_detection", BUILTIN_DETECTION_PLUGINS),
    "correspondence": ("Correspondence", "do_correspondence", BUILTIN_CORRESPONDENCE_PLUGINS),
}

BUILTIN_TRACKING_PLUGINS = {
    "default": "openptv2.plugins.cython_3d_tracking",
    "priority_segment_3d": "openptv2.plugins.cython_3d_tracking",
    "openptv_fast_3d": "openptv2.plugins.cython_3d_tracking",
    "cython_3d_tracking": "openptv2.plugins.cython_3d_tracking",
    "cython_3d": "openptv2.plugins.cython_3d_tracking",
    "openptv_epipolar": "openptv2.plugins.cython_epipolar_tracking",
    "cython_epipolar_tracking": "openptv2.plugins.cython_epipolar_tracking",
    "cython_epipolar": "openptv2.plugins.cython_epipolar_tracking",
    "fast": "openptv2.plugins.cython_3d_tracking",
    "fast_3d": "openptv2.plugins.cython_3d_tracking",
    "4be": "openptv2.plugins.four_be_tracking",
    "four_be": "openptv2.plugins.four_be_tracking",
    "hybrid_deltat_3d": "openptv2.plugins.hybrid_deltat_3d",
    "multi_deltat_3d": "openptv2.plugins.hybrid_deltat_3d",
    "trackcorr": "openptv2.plugins.cython_epipolar_tracking",
    "full_multipass": "openptv2.plugins.cython_epipolar_tracking",
    "standard_forward": "openptv2.plugins.cython_epipolar_tracking",
    "two_directional": "openptv2.plugins.cython_epipolar_tracking",
    "splitter_tracking": "openptv2.plugins.cython_3d_tracking",
    "two_phase": "openptv2.plugins.two_phase_tracking",
    "holistic": "openptv2.plugins.holistic_tracking",
    "unified": "openptv2.plugins.unified_tracking",
    "unified_tracking": "openptv2.plugins.unified_tracking",
}

LEGACY_ALIASES = {
    "ext_tracker_splitter": "splitter_tracking",
    "fast": "priority_segment_3d",
    "fast_3d": "priority_segment_3d",
    "cython_3d": "cython_3d_tracking",
    "cython_epipolar": "cython_epipolar_tracking",
}

ENTRY_POINT_GROUP = "openptv2.plugins"


class PluginError(RuntimeError):
    """Raised when a plugin cannot be resolved or fails to run."""


def _canonical_name(name: str) -> str:
    return LEGACY_ALIASES.get(name, name)


def _load_builtin(name: str, registry: dict[str, str]) -> ModuleType | None:
    module_path = registry.get(name)
    if module_path is None:
        return None
    return importlib.import_module(module_path)


def _load_entry_point(name: str) -> ModuleType | None:
    from importlib.metadata import entry_points

    for ep in entry_points(group=ENTRY_POINT_GROUP, name=name):
        return cast(ModuleType | None, ep.load())
    return None


def _load_local(name: str, plugins_dir: Path) -> ModuleType | None:
    file_path = plugins_dir / f"{name}.py"
    if not file_path.exists():
        return None
    spec = importlib.util.spec_from_file_location(name, file_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolve_plugin_module(
    name: str, registry: dict[str, str], plugins_dir: Path | None = None
) -> ModuleType:
    """Resolve a plugin name to its module, built-ins first."""
    canonical = _canonical_name(name)
    if registry is BUILTIN_TRACKING_PLUGINS and name in RETIRED_TRACKING_PLUGINS:
        _log.warning(
            "Tracking plugin %r is retired; use 'two_phase' (optionally with track.holistic_rounds), "
            "'fast_3d' or 'trackcorr'.",
            name,
        )
    elif registry is BUILTIN_TRACKING_PLUGINS and (
        name in _DEPRECATED_TRACKING_PLUGINS
        or canonical in _DEPRECATED_TRACKING_PLUGINS
    ):
        _log.info(
            "Tracking plugin %r is deprecated; consider migrating to 'two_phase'.",
            name,
        )

    module = _load_builtin(canonical, registry)
    if module is not None:
        return module

    module = _load_entry_point(canonical)
    if module is not None:
        return module

    if plugins_dir is not None and plugins_dir.exists():
        module = _load_local(name, plugins_dir) or _load_local(canonical, plugins_dir)
        if module is not None:
            return module

    raise PluginError(
        f"Plugin {name!r} not found as a built-in, an 'openptv2.plugins' "
        f"entry point, or in {plugins_dir}"
    )


def run_stage_plugin(
    stage: str, name: str, exp: Any, plugins_dir: Path | None = None, *, source: str = "library"
) -> None:
    """Instantiate and run a ``detection`` or ``correspondence`` plugin.

    ``source`` names who started the run in the run log (``gui``, ``batch``, ``library``)."""
    class_name, method_name, registry = STAGES[stage]
    if plugins_dir is None:
        plugins_dir = Path.cwd() / "plugins"
    module = resolve_plugin_module(name, registry, plugins_dir)
    plugin_cls = getattr(module, class_name, None)
    if plugin_cls is None:
        if hasattr(module, "Sequence"):
            raise PluginError(_old_sequence_message(name))
        raise PluginError(f"{stage.capitalize()} plugin {name!r} has no {class_name} class")

    from openptv2.pipeline import ptv as ptv_module

    with logged_stage(exp, stage, name, source) as run:
        check_plugin_params(exp, plugin_cls, name)
        _refuse_sequence_with_input_store(exp)
        store = _existing_store(exp)
        clear_stale_for_sequence(store, run)
        if stage == "detection" and getattr(plugin_cls, "new_targets", True):
            _clear_matching(exp, store, run)
        elif stage == "correspondence":
            check_inputs(exp, plugin_cls, stage)
        plugin = _construct(plugin_cls, ptv_module, exp)
        started, t0 = _now(), time.perf_counter()
        getattr(plugin, method_name)()
        _note_stage(run, stage, name, module, t0)
        _record_plugin_run(exp, stage, name, name, module, started, t0)
        _check_declared_outputs(exp, stage, name, plugin_cls)


def run_sequence(
    exp: Any, detection: str | None = None, correspondence: str | None = None,
    plugins_dir: Path | None = None, *, source: str = "library",
) -> None:
    """Detection, then correspondence: the methods given, else those the parameters select."""
    if detection is None or correspondence is None:
        from openptv2.config.parameter_models import stage_selection

        try:
            selected = stage_selection(_experiment_params(exp))
        except ValueError as exc:
            raise PluginError(f"{_yaml_name(exp)}: {exc}") from None
        detection, correspondence = detection or selected[0], correspondence or selected[1]
    if plugins_dir is None:
        plugins_dir = Path.cwd() / "plugins"
    names = {"detection": detection, "correspondence": correspondence}
    for stage, name in names.items():  # a name that resolves to nothing runs nothing
        resolve_plugin_module(name, STAGES[stage][2], plugins_dir)
    with logged_stage(exp, names, source=source):  # one run in the log for both
        for stage, name in names.items():
            run_stage_plugin(stage, name, exp, plugins_dir, source=source)


def _old_sequence_message(name: str) -> str:
    from openptv2.config.parameter_models import detection_for_old_sequence

    try:
        detection_for_old_sequence(name, {})
    except ValueError as exc:
        return str(exc)
    return f"{name!r} is an old combined sequence plugin; select detection {detection_for_old_sequence(name, {})!r}"


def _clear_matching(exp: Any, store: Any, run: Any) -> None:
    """New detections make the stored correspondences of the run's frames stale."""
    frames = _run_frames(exp)
    if store is None or not frames or not hasattr(store, "clear_matching"):
        return
    _note_cleared(run, store, store.clear_matching(frames))


def check_inputs(exp: Any, plugin_cls: Any, stage: str) -> None:
    """Stop a correspondence run whose store lacks targets for some of the run's frames."""
    if "targets" not in declared_inputs(plugin_cls, stage):
        return
    from openptv2.pipeline.ptv import require_targets

    frames, store = _run_frames(exp), _existing_store(exp)
    if not frames or store is None or not hasattr(store, "has_targets"):
        return
    num_cams = int(_experiment_params(exp).get("ptv", {}).get("num_cams") or 0) or len(store.target_cameras())
    if num_cams:
        require_targets(store, list(frames), num_cams)


# The three kept trackers and the module that runs each (docs/trackers.md).
TRACKER_MODULES = {
    "two_phase": "openptv2.plugins.two_phase_tracking",
    "trackcorr": "openptv2.plugins.default_tracking",
    "fast_3d": "openptv2.plugins.default_tracking",
}


def _experiment_params(exp: Any) -> dict:
    pm = getattr(exp, "pm", None)
    if pm is None and hasattr(exp, "exp1"):
        pm = getattr(exp.exp1, "pm", None)
    params = getattr(pm, "parameters", None)
    return params if isinstance(params, dict) else {}


def _maybe_align_store_4cam(exp: Any, setup: Any) -> None:
    """Align partial-camera (3-cam) points onto the 4-camera gauge before the tracker runs (opt-in:
    ``track.align_4cam``). The aligned positions are stored beside the measured ones, which stay as they were;
    with the option off, aligned positions left by an earlier run are removed so the run uses the measured ones."""
    try:
        store = _existing_store(exp)  # the YAML's store, not one guessed from the working folder
    except Exception as exc:
        _log.warning("align_4cam: cannot open the run store: %s", exc)
        return
    if store is None:
        return
    if not hasattr(store, "clear_aligned_positions"):
        return
    if not getattr(setup, "align_4cam", False):
        if store.has_aligned_positions():
            store.clear_aligned_positions()
            _log.info("align_4cam is off: removed the aligned positions of an earlier run")
        return
    cals = getattr(exp, "cals", None)
    cpar = getattr(exp, "cpar", None)
    vpar = getattr(exp, "vpar", None)
    if cals is None or cpar is None or vpar is None or len(cals) < 4:
        _log.info("align_4cam: needs 4 or more cameras, skipped")
        return
    spar = getattr(exp, "spar", None)
    if spar is not None and hasattr(spar, "get_first") and hasattr(spar, "get_last"):
        frames = list(range(int(spar.get_first()), int(spar.get_last()) + 1))
    elif hasattr(store, "frames"):
        frames = list(store.frames())
    else:
        return
    if not frames:
        return
    try:
        from openptv2.merge_refine import align_store_correspondences_4cam

        n_aligned = align_store_correspondences_4cam(store, frames, list(cals), cpar, vpar, overlay=True)
        _log.info("align_4cam: aligned %d partial-camera points onto the 4-camera gauge", n_aligned)
    except Exception as exc:
        store.clear_aligned_positions()
        _log.warning("align_4cam failed, the run uses the measured positions: %s", exc)


def run_tracking_plugin(
    name: str, exp: Any, plugins_dir: Path | None = None, *, source: str = "library"
) -> None:
    """Run the tracker for this experiment.

    ``name`` is "default" (the YAML decides: ``track.tracker``, default ``two_phase``), one of
    ``two_phase`` / ``trackcorr`` / ``fast_3d``, an old tracker name (translated, with a
    warning), or the name of a custom plugin. See ``openptv2.tracking_setup``. ``source``: as for
    ``run_stage_plugin``.
    """
    from openptv2.tracking_setup import resolve_tracking_setup

    if plugins_dir is None:
        plugins_dir = Path.cwd() / "plugins"

    params = _experiment_params(exp)
    setup = resolve_tracking_setup(params.get("track", {}), params.get("plugins", {}), name=name)

    if not setup.custom:
        for note in setup.notes:
            _log.warning("Tracking setup: %s", note)
        try:
            exp.tracking_setup = setup
        except AttributeError:
            pass
        module = importlib.import_module(TRACKER_MODULES[setup.tracker])
    else:
        module = resolve_plugin_module(name, BUILTIN_TRACKING_PLUGINS, plugins_dir)
    if not hasattr(module, "Tracking"):
        raise PluginError(f"Tracking plugin {name!r} has no Tracking class")

    from openptv2.pipeline import ptv as ptv_module

    ran = name if setup.custom else setup.tracker
    with logged_stage(exp, "tracking", ran, source) as run:
        check_plugin_params(exp, module.Tracking, ran, tracking=True)
        seeded = _seed_from_input_store(exp)
        if "correspondences" in declared_inputs(module.Tracking, "tracking"):
            check_correspondences(exp, seeded)
        _clear_own_linkage(exp, module.Tracking, run)
        _maybe_align_store_4cam(exp, setup)
        plugin = _construct(module.Tracking, ptv_module, exp)
        started, t0 = _now(), time.perf_counter()
        plugin.do_tracking()
        _note_stage(run, "tracking", ran, module, t0, requested=name)
        _record_plugin_run(exp, "tracking", ran, name, module, started, t0)
        _check_declared_outputs(exp, "tracking", ran, module.Tracking)


def _yaml_name(exp: Any) -> str:
    path = _yaml_of(exp)
    return path.name if path is not None else "the YAML"


def check_plugin_params(exp: Any, plugin_cls: Any, name: str, *, tracking: bool = False) -> None:
    """Refuse to run a plugin whose YAML options break its declared ``Params`` (bounds, types,
    choices), with a message naming the YAML, each key and the problem. Trackers are also checked
    against the search box every tracker uses (``TrackingLimits``)."""
    from openptv2.plugins.params import check_section, params_model, params_section

    params = _experiment_params(exp)
    section = params_section(plugin_cls, name)
    found = check_section(params_model(plugin_cls, name), params.get(section), section)
    if tracking:
        from openptv2.tracking_setup import TrackingLimits

        found = check_section(TrackingLimits, params.get("track"), "track") + found
    if found:
        raise PluginError(f"{_yaml_name(exp)}: " + "; ".join(dict.fromkeys(found)))


def stage_methods(stage: str, plugins_dir: Path | str | None = None) -> dict:
    """The ``detection`` or ``correspondence`` methods to offer, name ->
    :class:`~openptv2.plugins.params.Method`: the standard one first, the other built-ins, then the
    plugins installed as packages and those in the experiment's ``plugins/`` folder. A plugin that
    fails to import is left out with a warning."""
    from openptv2.plugins.params import method

    class_name, _, registry = STAGES[stage]
    found = {}
    for name, module_path in registry.items():
        try:
            found[name] = method(name, getattr(importlib.import_module(module_path), class_name))
        except Exception as exc:  # an optional dependency missing must not hide the others
            _warn_unloadable(f"{name!r}", exc)
    for name, obj in _scan_plugins(plugins_dir):
        if stage in plugin_stages(obj) and name not in found:
            cls = getattr(obj, class_name)
            found[name] = method(name, cls, label=getattr(cls, "label", None) or f"{name} (plugin)")
    return found


def tracking_methods(plugins_dir: Path | str | None = None) -> dict:
    """The trackers to offer, name -> :class:`~openptv2.plugins.params.Method`: the three kept
    trackers (docs/trackers.md), then the plugins installed as packages and those in the
    experiment's ``plugins/`` folder."""
    from openptv2.plugins.params import method
    from openptv2.tracking_setup import TRACKER_DESCRIPTIONS, TRACKER_LABELS

    found = {
        name: method(name, importlib.import_module(path).Tracking,
                     label=TRACKER_LABELS[name], description=TRACKER_DESCRIPTIONS[name])
        for name, path in TRACKER_MODULES.items()
    }
    for name, obj in _scan_plugins(plugins_dir):
        if "tracking" in plugin_stages(obj) and name not in found and name != "default":
            found[name] = method(name, obj.Tracking, label=getattr(obj.Tracking, "label", None) or f"{name} (plugin)")
    return found


def logged_stage(exp: Any, stage: str | dict, plugin: str = "", source: str = "library") -> Any:
    """Log this stage (or the stages of a ``{stage: plugin}`` mapping) as a run in the experiment's run_log.jsonl, or join the run
    already being logged (a batch run). A context manager yielding the run, or
    None for a run that follows no YAML file (a script's in-memory experiment):
    there is nothing to tie it to, so it isn't logged."""
    from contextlib import nullcontext

    from openptv2.pipeline.ptv import run_store_root
    from openptv2.pipeline.run_log import current_run, logged_run

    stages = dict(stage) if isinstance(stage, dict) else {stage: plugin}
    root = Path(run_store_root(exp))
    if not root.is_file() and current_run() is None:
        return nullcontext(None)
    try:
        frames = _run_frames(exp)
    except Exception:  # an experiment without readable frame numbers
        frames = None
    try:
        from openptv2.storage.run_store import store_target

        store: Path | None = store_target(root)
    except Exception:  # an ambiguous folder: the run itself says so
        store = None
    return logged_run(
        root if root.is_file() else None,
        source=source,
        steps=list(stages),
        params=_experiment_params(exp),
        folder=root.parent if root.is_file() else root,
        frames=(frames.start, frames.stop - 1) if frames else None,
        plugins=stages,
        store=store,
    )


def _note_stage(run: Any, stage: str, plugin: str, module: Any, t0: float, requested: str | None = None) -> None:
    """What actually ran, for the run log's closing line."""
    if run is None:
        return
    note = {
        "stage": stage,
        "plugin": plugin,
        "module": getattr(module, "__name__", str(module)),
        "duration_s": round(time.perf_counter() - t0, 3),
    }
    if requested is not None and requested != plugin:
        note["requested"] = requested
    run.stages.append(note)


def _existing_store(exp: Any) -> Any:
    """The experiment's run store if it has one (never creates one), else None."""
    store = getattr(exp, "_store", None)
    if store is not None:
        return store
    from openptv2.pipeline.ptv import run_store_root
    from openptv2.storage import RunStore, find_existing_store

    path = find_existing_store(run_store_root(exp))
    return RunStore(path, mode="a") if path is not None else None


#: What a plugin of each stage writes to the run store for every frame of the
#: run, unless its class declares ``writes`` (checked on test_cavity_small with
#: the default sequence and the three kept trackers).
DEFAULT_WRITES = {
    "detection": ("targets",),
    "correspondence": ("correspondences",),
    "tracking": ("linkage",),
}


#: What a plugin of each stage reads from the run store, unless its class
#: declares ``reads``: a tracker's correspondences must be there for every
#: frame of the run (decision 6); ``reads = ()`` opts out.
DEFAULT_READS = {
    "detection": (),
    "correspondence": ("targets",),
    "tracking": ("correspondences",),
}


def declared_inputs(plugin_cls: Any, stage: str) -> tuple[str, ...]:
    """What a plugin class reads from the run store: its ``reads`` attribute,
    else the stage's default (``DEFAULT_READS``)."""
    reads = getattr(plugin_cls, "reads", None)
    return tuple(reads) if reads is not None else DEFAULT_READS[stage]


def _note_cleared(run: Any, store: Any, cleared: list[str]) -> None:
    if not cleared:
        return
    print(f"Cleared results made stale by this run in {store.store_path}: {', '.join(cleared)}")
    if run is not None:
        run.stages.append({"stage": "clear_stale", "store": str(store.store_path), "cleared": cleared})


def clear_stale_for_sequence(store: Any, run: Any = None) -> list[str]:
    """Before a sequence run: remove the store's tracking results (decision 13),
    once per run -- a parallel run's parent clears before its workers start,
    and the workers, joining its run, don't clear what the others wrote."""
    if store is None or not hasattr(store, "clear_tracking_results"):
        return []
    key = str(Path(store.store_path).resolve())
    if run is not None and key in run.cleared:
        return []
    cleared: list[str] = store.clear_tracking_results()
    if run is not None:
        run.cleared.add(key)
    _note_cleared(run, store, cleared)
    return cleared


def _clear_own_linkage(exp: Any, plugin_cls: Any, run: Any) -> None:
    """Before a tracking run: remove the linkage the tracker writes (decision
    13), so the frames it doesn't reach this time keep no links of an earlier,
    longer run. Other trackers' linkage stays."""
    store = _existing_store(exp)
    if store is None or not hasattr(store, "linkage_names"):
        return
    names = [
        "ptv_is" if out == "linkage" else out.split(":", 1)[1]
        for out in declared_outputs(plugin_cls, "tracking")
        if out == "linkage" or out.startswith("linkage:")
    ]
    present = set(store.linkage_names())
    cleared = []
    for name in names:
        if name in present:
            store.clear_linkage(name)
            cleared.append(f"linkage/{name}")
    _note_cleared(run, store, cleared)


class MissingCorrespondencesError(PluginError):
    """A tracking run's store lacks the correspondences of frames it would track."""


def _yaml_of(exp: Any) -> Path | None:
    from openptv2.pipeline.ptv import run_store_root

    root = Path(run_store_root(exp))
    return root if root.is_file() else None


def _frame_ranges(frames: list[int]) -> str:
    parts, start = [], None
    for i, f in enumerate(frames):
        if start is None:
            start = f
        if i + 1 == len(frames) or frames[i + 1] != f + 1:
            parts.append(str(start) if start == f else f"{start}-{f}")
            start = None
    return ", ".join(parts)


def _refuse_sequence_with_input_store(exp: Any) -> None:
    """A YAML with ``input.store`` tracks another store's sequence results; its
    own sequence run would be replaced by them at the next tracking run."""
    yaml_path = _yaml_of(exp)
    if yaml_path is None:
        return
    from openptv2.storage.run_store import input_store

    source = input_store(yaml_path)
    if source is not None:
        raise PluginError(
            f"{yaml_path.name} reads its sequence results from input.store {source}; run the sequence "
            "step with the YAML whose output.store that is, and only tracking with this one "
            "(batch: --mode tracking)"
        )


def _seed_from_input_store(exp: Any) -> dict | None:
    """For a YAML with ``input.store``: copy that store's sequence results into
    this run's store (replacing it), so every tracking run starts from the same
    correspondences and the input store is never written. None otherwise."""
    yaml_path = _yaml_of(exp)
    if yaml_path is None:
        return None
    from openptv2.storage.run_store import input_store, seed_store, store_target

    source = input_store(yaml_path)
    if source is None:
        return None
    if not source.is_dir():
        raise MissingCorrespondencesError(
            f"input.store {source} of {yaml_path.name} does not exist; run the sequence step with "
            "the YAML that writes it first"
        )
    _check_store_frames(source, exp, f"run the sequence step with the YAML that writes {source.name} first")
    target = store_target(yaml_path)
    seeded = seed_store(source, target)
    print(f"Copied the sequence results of {source} into {target}")
    from openptv2.pipeline.run_log import current_run

    run = current_run()
    if run is not None:
        run.stages.append({"stage": "copy_input_store", "from": str(source), "to": str(target)})
    return seeded


def _check_store_frames(store_path: Path, exp: Any, hint: str) -> None:
    from openptv2.storage import RunStore

    frames = _run_frames(exp)
    if not frames:
        return
    store = RunStore(store_path, mode="r")
    missing = [f for f in frames if not store.has_correspondences(f)]
    if missing:
        raise MissingCorrespondencesError(
            f"store {store_path} has no correspondences for frames {_frame_ranges(missing)}; {hint}"
        )


def check_correspondences(exp: Any, seeded: dict | None = None) -> None:
    """Stop a tracking run whose store has no correspondences for some of the
    run's frames (decision 6): tracking an empty store would only log nothing."""
    try:
        frames = _run_frames(exp)
    except Exception:  # an experiment without readable frame numbers: the tracker says
        return
    if not frames:
        return
    store = _existing_store(exp)
    yaml_path = _yaml_of(exp)
    name = yaml_path.name if yaml_path is not None else "this experiment"
    hint = f"run the sequence step with {name} first"
    if store is None:
        from openptv2.pipeline.ptv import run_store_root
        from openptv2.storage.run_store import store_target

        raise MissingCorrespondencesError(
            f"store {store_target(run_store_root(exp))} does not exist; {hint}"
        )
    if not hasattr(store, "has_correspondences"):
        return
    missing = [f for f in frames if not store.has_correspondences(f)]
    if missing:
        raise MissingCorrespondencesError(
            f"store {store.store_path} has no correspondences for frames {_frame_ranges(missing)}; {hint}"
        )


def declared_outputs(plugin_cls: Any, stage: str) -> tuple[str, ...]:
    """What a plugin class writes to the run store for every frame of a run:
    its ``writes`` attribute, else the stage's default (``DEFAULT_WRITES``).
    Entries: ``"correspondences"``, ``"targets"`` (all cameras), ``"linkage"``
    (``ptv_is``) or ``"linkage:<name>"``; ``()`` declares nothing to check."""
    writes = getattr(plugin_cls, "writes", None)
    return tuple(writes) if writes is not None else DEFAULT_WRITES[stage]


def _run_frames(exp: Any) -> range | None:
    """The frames of this run: the experiment's sequence parameters object
    (a batch run of part of the frames sets it), else the YAML ``sequence``."""
    first = last = None
    spar = getattr(exp, "spar", None) or getattr(exp, "seq_par", None)
    if spar is not None:
        try:
            first, last = spar.get_first(), spar.get_last()
        except Exception:
            first, last = getattr(spar, "first", None), getattr(spar, "last", None)
    if first is None or last is None:
        seq = _experiment_params(exp).get("sequence", {})
        first, last = seq.get("first"), seq.get("last")
    if first is None or last is None or int(last) < int(first):
        return None
    return range(int(first), int(last) + 1)


def _frame_list(frames: list[int], show: int = 8) -> str:
    text = ", ".join(str(f) for f in frames[:show])
    return text + (f", ... ({len(frames) - show} more)" if len(frames) > show else "")


def _check_declared_outputs(exp: Any, stage: str, plugin: str, plugin_cls: Any) -> None:
    """After a successful run, warn if the store lacks what the plugin declares
    it writes, for any frame of the run. An earlier run's output in the store
    hides a plugin that writes nothing over it. Never fails the run."""
    import warnings

    try:
        writes = declared_outputs(plugin_cls, stage)
        store = _existing_store(exp) if writes else None
        frames = _run_frames(exp)
        if store is None or not hasattr(store, "has_correspondences") or not frames:
            return
        num_cams = int(_experiment_params(exp).get("ptv", {}).get("num_cams") or 0)
        if num_cams <= 0:
            num_cams = len(store.target_cameras())
        for out in writes:
            kind, _, name = str(out).partition(":")
            if kind == "correspondences":
                label, has = "correspondences", store.has_correspondences
            elif kind == "targets":
                label = f"targets of all {num_cams} cameras"

                def has(f: int) -> bool:
                    return all(store.has_targets(c, f) for c in range(num_cams))
            elif kind == "linkage":
                link = name or "ptv_is"
                label = f"linkage {link!r}"

                def has(f: int, link: str = link) -> bool:
                    return bool(store.has_linkage(f, link))
            else:
                _log.warning("plugin %r declares an unknown output %r", plugin, out)
                continue
            missing = [f for f in frames if not has(f)]
            if missing:
                warnings.warn(
                    f"plugin {plugin!r} ({stage}) declares it writes {label}, but the run store "
                    f"has none for {len(missing)} of {len(frames)} frames ({_frame_list(missing)})",
                    RuntimeWarning,
                    stacklevel=3,
                )
    except Exception as exc:
        _log.warning("could not check the outputs of plugin %r: %s", plugin, exc)


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    """NumPy scalars and arrays as plain numbers and lists, anything else as text."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _record_plugin_run(
    exp: Any, stage: str, plugin: str, requested: str, module: Any, started: str, t0: float
) -> None:
    """Keep in the run store what produced its results: the plugin and the module
    that ran, the openptv2 version, when, and the experiment's parameters at that
    moment (a copy). Written only into a store that exists; a failure to write it
    is logged and never fails the run, whose results are already written."""
    import json

    from openptv2.version import __version__

    try:
        store = _existing_store(exp)
        record_run = getattr(store, "record_plugin_run", None)
        if record_run is None:  # a wrapper store (reversed or chunked pass): its owner records
            return
        record = {
            "stage": stage,
            "plugin": plugin,
            "module": getattr(module, "__name__", str(module)),
            "openptv2_version": __version__,
            "time": started,
            "duration_s": round(time.perf_counter() - t0, 3),
            "parameters": json.loads(json.dumps(_experiment_params(exp), default=_json_default)),
        }
        if requested != plugin:
            record["requested"] = requested
        # the YAML is the run's only source of truth: name it, with its content
        # hash, and the frames actually run (a batch run of part of the frames
        # changes only those, not the YAML's sequence section)
        pm = getattr(exp, "pm", None) or getattr(getattr(exp, "exp1", None), "pm", None)
        yaml_path = getattr(pm, "yaml_path", None)
        if yaml_path is not None and Path(yaml_path).is_file():
            import hashlib

            from openptv2.pipeline.run_log import yaml_from_store

            record["yaml"] = str(Path(yaml_path).resolve())
            record["yaml_sha256"] = hashlib.sha256(Path(yaml_path).read_bytes()).hexdigest()
            store_path = getattr(store, "store_path", None)
            if store_path is not None:
                record["yaml_from_store"] = yaml_from_store(yaml_path, store_path)
            seeded = store.meta.get("seeded_from") if stage == "tracking" else None
            if seeded:
                record["input_store"] = seeded.get("store")
        frames = _run_frames(exp)
        if frames:
            record["frames"] = [frames.start, frames.stop - 1]
        from openptv2.pipeline.run_log import current_run

        run = current_run()
        if run is not None:  # the run log's id, and the same input hashes
            record["run_id"] = run.run_id
            record["inputs"] = run.inputs
        record_run(record)
    except Exception as exc:
        _log.warning("could not record the %s run of plugin %r in the run store: %s", stage, plugin, exc)


def _construct(plugin_cls: Any, engine: Any, exp: Any) -> Any:
    """Build a plugin with the run engine and the experiment. ADR-002 names the
    engine argument ``pipeline``, older plugins ``ptv``, and some take other
    settings first (``Cython3DTracker(v_max=..., ptv=..., exp=...)``): pass the
    engine by the name the constructor uses, else both arguments by position."""
    import inspect

    try:
        params = inspect.signature(plugin_cls).parameters
    except (TypeError, ValueError):  # no signature to read: the contract's order
        return plugin_cls(engine, exp)
    for name in ("pipeline", "ptv"):
        if name in params:
            return plugin_cls(**{name: engine, "exp": exp})
    return plugin_cls(engine, exp)


def _entry_points() -> list[Any]:
    """The plugins installed as packages (``openptv2.plugins`` entry points)."""
    from importlib.metadata import entry_points

    return list(entry_points(group=ENTRY_POINT_GROUP))


def plugin_stages(obj: Any) -> set[str]:
    """The stages a plugin module implements, by the plugin contract (``openptv2.plugins.base``):
    ``Detection.do_detection``, ``Correspondence.do_correspondence``, ``Tracking.do_tracking``."""
    stages = set()
    for stage, class_name in (("detection", "Detection"), ("correspondence", "Correspondence"),
                              ("tracking", "Tracking")):
        cls = getattr(obj, class_name, None)
        if isinstance(cls, type) and callable(getattr(cls, f"do_{stage}", None)):
            stages.add(stage)
    return stages


def is_old_sequence(obj: Any) -> bool:
    """A plugin of the old combined contract (a ``Sequence`` class and none of the new stages)."""
    cls = getattr(obj, "Sequence", None)
    return isinstance(cls, type) and not plugin_stages(obj) & {"detection", "correspondence"}


def _inspect_local(file_path: Path) -> ModuleType:
    """Import an experiment-local plugin file to see what it is, under a
    private name that is removed again: a file named like a standard module
    (``json.py``) must not replace that module."""
    mod_name = f"_openptv2_discovered_plugin_{file_path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module  # classes defined at import may look themselves up
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)
    return module


def _warn_unloadable(what: str, exc: Exception) -> None:
    import warnings

    warnings.warn(
        f"plugin {what} could not be loaded and is not offered: {type(exc).__name__}: {exc}",
        RuntimeWarning,
        stacklevel=3,
    )


def _scan_plugins(plugins_dir: Path | str | None) -> list[tuple[str, Any]]:
    """(name, module) of every entry-point plugin and experiment-local file that
    imports; those that don't are left out with a warning (``_warn_unloadable``)."""
    found: list[tuple[str, Any]] = []
    try:
        eps = _entry_points()
    except Exception as exc:  # broken package metadata must not stop the GUI
        _warn_unloadable("entry points", exc)
        eps = []
    for ep in eps:
        try:
            found.append((ep.name, ep.load()))
        except Exception as exc:
            _warn_unloadable(f"entry point {ep.name!r}", exc)

    if plugins_dir is not None:
        plugins_dir = Path(plugins_dir)
        if plugins_dir.exists() and plugins_dir.is_dir():
            for entry in sorted(plugins_dir.iterdir()):
                if entry.is_file() and entry.suffix == ".py":
                    try:
                        found.append((entry.stem, _inspect_local(entry)))
                    except Exception as exc:
                        _warn_unloadable(str(entry.name), exc)
    return found


def discover_available_plugins(plugins_dir: Path | str | None = None) -> dict:
    """Return the ``plugins:`` YAML section shape: built-ins, plugins installed
    as packages (entry points), and the plugins in an experiment-local
    ``plugins/`` directory.

    Each entry point and local file is imported and offered for the stages it
    implements (:func:`plugin_stages`), whatever its name; a file that is no
    plugin (a helper module) is left out, one that fails to import is left out
    with a warning, and so is an old combined ``Sequence`` plugin.
    """
    import warnings

    available = {stage: set(registry) for stage, (_, _, registry) in STAGES.items()}
    # "default" = the YAML's `track.tracker`; then the three kept trackers; then custom plugins.
    available["tracking"] = {"default", *TRACKER_MODULES}

    for name, obj in _scan_plugins(plugins_dir):
        if is_old_sequence(obj):
            warnings.warn(_old_sequence_message(name), RuntimeWarning, stacklevel=2)
        for stage in plugin_stages(obj):
            available[stage].add(name)

    return {
        **{f"available_{stage}": sorted(names) for stage, names in available.items()},
        **{f"selected_{stage}": "default" for stage in available},
    }
