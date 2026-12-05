"""Every plugin run records what produced its results.

After a detection, correspondence or tracking plugin runs, the run store holds which plugin
ran (and which module), the openptv2 version, when, and the experiment's
parameters at that moment, as TrackNTrace keeps the options with every
result. docs/plans/2026-12-04-plugin-design-from-trackntrace.md, step 3.
"""

import logging

import pytest

import openptv2
from openptv2.plugins.loader import run_stage_plugin, run_tracking_plugin
from openptv2.storage import RunStore

pytestmark = pytest.mark.ci

PLUGIN = '''
class Tracking:
    writes = ()  # writes nothing to the store (the output check is tested elsewhere)
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_tracking(self):
        self.exp.ran.append("tracking")

class Detection:
    writes = ()
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_detection(self):
        self.exp.ran.append("detection")
'''

FAILING = '''
class Tracking:
    def __init__(self, ptv=None, exp=None):
        pass
    def do_tracking(self):
        raise RuntimeError("tracker crashed")
'''


class _PM:
    def __init__(self, parameters):
        self.parameters = parameters


class _Exp:
    def __init__(self, store, parameters):
        self._store = store
        self.pm = _PM(parameters)
        self.ran = []


PARAMS = {
    "track": {"dvxmin": -3.0, "dvxmax": 3.0, "angle": 100.0},
    "plugins": {"selected_tracking": "my_linker"},
    "ptv": {"num_cams": 4},
}


@pytest.fixture
def setup(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "my_linker.py").write_text(PLUGIN)
    (plugins / "crashing_tracker.py").write_text(FAILING)
    store = RunStore(tmp_path / "res" / "run.zarr", mode="w")
    return plugins, store


def test_store_keeps_plugin_runs_in_order(tmp_path):
    store = RunStore(tmp_path / "run.zarr", mode="w")
    assert store.read_plugin_runs() == []
    store.record_plugin_run({"stage": "sequence", "plugin": "a"})
    store.record_plugin_run({"stage": "tracking", "plugin": "b"})
    runs = RunStore(tmp_path / "run.zarr", mode="r").read_plugin_runs()
    assert [r["plugin"] for r in runs] == ["a", "b"]


def test_a_tracking_run_records_plugin_version_and_parameters(setup):
    plugins, store = setup
    exp = _Exp(store, PARAMS)
    run_tracking_plugin("my_linker", exp, plugins_dir=plugins)

    assert exp.ran == ["tracking"]
    (run,) = store.read_plugin_runs()
    assert run["stage"] == "tracking"
    assert run["plugin"] == "my_linker"
    assert run["module"].endswith("my_linker")
    assert run["openptv2_version"] == openptv2.__version__
    assert run["parameters"]["track"] == PARAMS["track"]
    assert run["time"] and run["duration_s"] >= 0.0


def test_a_detection_run_is_recorded_too(setup):
    plugins, store = setup
    exp = _Exp(store, PARAMS)
    run_stage_plugin("detection", "my_linker", exp, plugins_dir=plugins)
    run_tracking_plugin("my_linker", exp, plugins_dir=plugins)
    assert [r["stage"] for r in store.read_plugin_runs()] == ["detection", "tracking"]


def test_the_record_is_a_snapshot(setup):
    """Changing the parameters after a run doesn't change its record."""
    plugins, store = setup
    params = {"track": {"angle": 100.0}}
    exp = _Exp(store, params)
    run_tracking_plugin("my_linker", exp, plugins_dir=plugins)
    params["track"]["angle"] = 5.0
    assert store.read_plugin_runs()[0]["parameters"]["track"]["angle"] == 100.0


def test_a_failed_run_is_not_recorded(setup):
    plugins, store = setup
    exp = _Exp(store, PARAMS)
    with pytest.raises(RuntimeError, match="tracker crashed"):
        run_tracking_plugin("crashing_tracker", exp, plugins_dir=plugins)
    assert store.read_plugin_runs() == []


def test_recording_never_breaks_a_run(setup, caplog):
    """A store that can't take the record: the run still succeeds, a warning says so."""
    plugins, _ = setup

    class _BadStore:
        def record_plugin_run(self, record):
            raise OSError("disk full")

    exp = _Exp(_BadStore(), PARAMS)
    with caplog.at_level(logging.WARNING):
        run_tracking_plugin("my_linker", exp, plugins_dir=plugins)
    assert exp.ran == ["tracking"]
    assert any("disk full" in r.getMessage() for r in caplog.records)


def test_no_store_is_created_just_for_the_record(tmp_path, monkeypatch):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "my_linker.py").write_text(PLUGIN)
    monkeypatch.chdir(tmp_path)
    exp = _Exp(None, PARAMS)
    exp.exp_path = str(tmp_path)
    run_tracking_plugin("my_linker", exp, plugins_dir=plugins)
    assert exp.ran == ["tracking"]
    assert not (tmp_path / "res" / "run.zarr").exists()


def test_a_wrapper_store_without_records_is_skipped_quietly(setup, caplog):
    plugins, _ = setup
    exp = _Exp(object(), PARAMS)  # no record_plugin_run, like the reversed-pass wrapper
    with caplog.at_level(logging.WARNING):
        run_tracking_plugin("my_linker", exp, plugins_dir=plugins)
    assert exp.ran == ["tracking"]
    assert not [r for r in caplog.records if "could not record" in r.getMessage()]


def test_the_record_names_the_yaml_and_the_frames_run(setup, tmp_path):
    """The YAML is the run's only source of truth: the record names the file and
    its content hash, and the frames actually run (a batch run of part of the
    frames changes only the frame range, not the YAML's sequence section)."""
    import hashlib

    plugins, store = setup
    yaml_file = tmp_path / "parameters_Run7.yaml"
    yaml_file.write_text("track:\n  angle: 100.0\n")
    exp = _Exp(store, {"track": {"angle": 100.0}, "sequence": {"first": 1, "last": 500}})
    exp.pm.yaml_path = yaml_file

    class _Spar:
        def get_first(self):
            return 10

        def get_last(self):
            return 20

    exp.spar = _Spar()
    import numpy as np

    for f in range(10, 21):  # what a tracker reads: a tracking run stops without it
        store.write_correspondences(f, np.zeros((1, 3)), np.zeros((1, 2), int))
    run_tracking_plugin("my_linker", exp, plugins_dir=plugins)
    (run,) = store.read_plugin_runs()
    assert run["yaml"] == str(yaml_file.resolve())
    assert run["yaml_sha256"] == hashlib.sha256(yaml_file.read_bytes()).hexdigest()
    assert run["frames"] == [10, 20]
