"""A plugin declares what it writes; after the run the store is checked.

A detection plugin writes targets, a correspondence plugin correspondences, a tracking plugin writes
linkage, for every frame of the run (checked on test_cavity_small with the
default sequence and the three kept trackers). A plugin class can declare
otherwise with ``writes``. A plugin that writes nothing, or misses frames,
used to pass unnoticed until something downstream found the store empty.
docs/plans/2026-12-04-plugin-design-from-trackntrace.md, step 5.
"""

import functools
import warnings

import pytest

from openptv2.plugins.loader import run_stage_plugin, run_tracking_plugin
from openptv2.storage import RunStore

pytestmark = pytest.mark.ci

run_detection = functools.partial(run_stage_plugin, "detection")

FRAMES = range(101, 106)

TRACKER = '''
import numpy as np

class Tracking:
    {writes}
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_tracking(self):
        for f in {frames}:
            self.exp._store.write_linkage(
                f, np.array([-1]), np.array([-2]), np.zeros((1, 3)), name="{name}"
            )
'''

DETECTION = '''
import numpy as np

class Detection:
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_detection(self):
        for f in range(101, 106):
            {targets}
'''


class _PM:
    def __init__(self, parameters):
        self.parameters = parameters


class _Exp:
    def __init__(self, store):
        self._store = store
        self.pm = _PM({"sequence": {"first": 101, "last": 105}, "ptv": {"num_cams": 2}})


def _plugin(tmp_path, name, source):
    plugins = tmp_path / "plugins"
    plugins.mkdir(exist_ok=True)
    (plugins / f"{name}.py").write_text(source)
    return plugins


def _run(runner, name, plugins, store):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runner(name, _Exp(store), plugins_dir=plugins)
    return [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.fixture
def store(tmp_path):
    import numpy as np

    store = RunStore(tmp_path / "res" / "run.zarr", mode="w")
    for f in FRAMES:  # what a tracker reads: a tracking run stops without it
        store.write_correspondences(f, np.zeros((1, 3)), np.zeros((1, 2), int))
    return store


def test_a_tracker_that_writes_all_frames_passes(tmp_path, store):
    plugins = _plugin(tmp_path, "good", TRACKER.format(writes="", frames="range(101, 106)", name="ptv_is"))
    assert _run(run_tracking_plugin, "good", plugins, store) == []


def test_a_tracker_that_writes_nothing_is_reported(tmp_path, store):
    plugins = _plugin(tmp_path, "lazy", TRACKER.format(writes="", frames="[]", name="ptv_is"))
    (msg,) = _run(run_tracking_plugin, "lazy", plugins, store)
    assert "'lazy'" in msg and "linkage 'ptv_is'" in msg and "5 of 5" in msg


def test_missing_frames_are_named(tmp_path, store):
    plugins = _plugin(tmp_path, "partial", TRACKER.format(writes="", frames="range(101, 104)", name="ptv_is"))
    (msg,) = _run(run_tracking_plugin, "partial", plugins, store)
    assert "2 of 5" in msg and "104" in msg and "105" in msg


def test_a_declared_linkage_name_is_checked(tmp_path, store):
    plugins = _plugin(
        tmp_path, "named",
        TRACKER.format(writes='writes = ("linkage:my_links",)', frames="range(101, 106)", name="my_links"),
    )
    assert _run(run_tracking_plugin, "named", plugins, store) == []


def test_a_plugin_that_declares_no_output_is_not_checked(tmp_path, store):
    plugins = _plugin(tmp_path, "exporter", TRACKER.format(writes="writes = ()", frames="[]", name="x"))
    assert _run(run_tracking_plugin, "exporter", plugins, store) == []


def test_a_detection_step_must_write_targets(tmp_path, store):
    good = DETECTION.format(targets="for c in range(2): self.exp._store.write_targets(c, f, np.zeros((1, 8)))")
    plugins = _plugin(tmp_path, "det_good", good)
    assert _run(run_detection, "det_good", plugins, store) == []

    # a fresh store: the targets written above would hide the missing ones
    fresh = RunStore(tmp_path / "res2" / "run.zarr", mode="w")
    plugins = _plugin(tmp_path, "det_no_targets", DETECTION.format(targets="pass"))
    (msg,) = _run(run_detection, "det_no_targets", plugins, fresh)
    assert "targets" in msg and "5 of 5" in msg


def test_the_range_of_the_run_is_checked_not_the_yaml_one(tmp_path, store):
    """A batch run of part of the frames: exp.spar holds that range."""
    plugins = _plugin(tmp_path, "part", TRACKER.format(writes="", frames="range(101, 103)", name="ptv_is"))

    class _Spar:
        def get_first(self):
            return 101

        def get_last(self):
            return 102

    exp = _Exp(store)
    exp.spar = _Spar()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking_plugin("part", exp, plugins_dir=plugins)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_default_declarations():
    from openptv2.plugins.loader import declared_outputs

    class Detection:
        pass

    class Tracking:
        pass

    class Custom:
        writes = ("linkage:other",)

    assert declared_outputs(Detection, "detection") == ("targets",)
    assert declared_outputs(Detection, "correspondence") == ("correspondences",)
    assert declared_outputs(Tracking, "tracking") == ("linkage",)
    assert declared_outputs(Custom, "tracking") == ("linkage:other",)
