"""Plugin discovery asks each plugin what it is.

A plugin is a module with a ``Sequence`` class (``do_sequence``) and/or a
``Tracking`` class (``do_tracking``) (docs/developer_guide/custom_tracking_plugins.md).
Discovery used to sort experiment-local files by name: a file was a tracker if
its name contained "track". So a tracker in ``my_linker.py`` was never offered,
a helper ``track_utils.py`` was, a broken plugin was listed and failed only when
run, and plugins installed as packages (entry points) were never listed.

docs/plans/2026-12-04-plugin-design-from-trackntrace.md, step 2.
"""

import warnings

import pytest

from openptv2.plugins import loader
from openptv2.plugins.loader import discover_available_plugins

pytestmark = pytest.mark.ci

TRACKING = '''
class Tracking:
    """Links particles by magic."""
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_tracking(self):
        pass
'''

SEQUENCE = '''
class Sequence:
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_sequence(self):
        pass
'''


def _discover(plugins_dir):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = discover_available_plugins(plugins_dir)
    return found, [str(w.message) for w in caught]


def test_a_tracker_is_found_whatever_its_file_name(tmp_path):
    (tmp_path / "my_linker.py").write_text(TRACKING)
    found, _ = _discover(tmp_path)
    assert "my_linker" in found["available_tracking"]
    assert "my_linker" not in found["available_sequence"]


def test_a_file_is_offered_for_the_stages_it_implements(tmp_path):
    (tmp_path / "track_sequence.py").write_text(SEQUENCE)  # name says both
    (tmp_path / "both_stages.py").write_text(SEQUENCE + TRACKING)
    found, _ = _discover(tmp_path)
    assert "track_sequence" in found["available_sequence"]
    assert "track_sequence" not in found["available_tracking"]
    assert "both_stages" in found["available_sequence"]
    assert "both_stages" in found["available_tracking"]


def test_a_helper_module_is_not_offered(tmp_path):
    (tmp_path / "track_utils.py").write_text("def helper():\n    return 1\n")
    found, warned = _discover(tmp_path)
    assert "track_utils" not in found["available_tracking"]
    assert not warned  # not a plugin, nothing wrong with it


def test_a_broken_plugin_warns_and_the_others_load(tmp_path):
    (tmp_path / "broken_tracker.py").write_text("raise RuntimeError('typo in my plugin')\n")
    (tmp_path / "good_tracker.py").write_text(TRACKING)
    found, warned = _discover(tmp_path)
    assert "broken_tracker" not in found["available_tracking"]
    assert "good_tracker" in found["available_tracking"]
    assert any("broken_tracker.py" in w and "typo in my plugin" in w for w in warned)


def test_discovery_leaves_sys_modules_alone(tmp_path):
    """A local plugin named like a standard module must not replace it."""
    import json
    import sys

    (tmp_path / "json.py").write_text(TRACKING)
    _discover(tmp_path)
    assert sys.modules["json"] is json


def test_entry_point_plugins_are_listed(monkeypatch):
    import types

    mod = types.ModuleType("thirdparty_tracker")
    exec(TRACKING, mod.__dict__)

    class EP:
        name = "thirdparty_tracker"

        def load(self):
            return mod

    class BrokenEP:
        name = "broken_ep"

        def load(self):
            raise ImportError("missing dependency")

    monkeypatch.setattr(loader, "_entry_points", lambda: [EP(), BrokenEP()])
    found, warned = _discover(None)
    assert "thirdparty_tracker" in found["available_tracking"]
    assert "broken_ep" not in found["available_tracking"]
    assert any("broken_ep" in w and "missing dependency" in w for w in warned)


def test_built_in_choices_are_unchanged():
    from openptv2.tracking_setup import TRACKERS

    found, _ = _discover(None)
    assert set(found["available_tracking"]) == {"default", *TRACKERS}
    assert set(found["available_sequence"]) == set(loader.BUILTIN_SEQUENCE_PLUGINS)


# --------------------------------------------------------------------------
# Construction: ADR-002 names the first argument `pipeline`; older plugins
# call it `ptv`. The loader passes both arguments by position, so both work.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "first",
    [
        "pipeline",
        "ptv",
        # like Cython3DTracker: settings first, the engine as a later keyword
        "v_max=0.015, ptv",
        "v_max=0.015, pipeline",
    ],
)
def test_plugins_with_either_argument_name_run(tmp_path, first):
    from openptv2.plugins.loader import run_sequence_plugin, run_tracking_plugin

    name = first.split(",")[-1].strip()
    (tmp_path / "either.py").write_text(f"""
class Tracking:
    writes = ()
    def __init__(self, {first}=None, exp=None):
        self.engine, self.exp = {name}, exp
    def do_tracking(self):
        self.exp.got = self.engine

class Sequence:
    writes = ()
    def __init__(self, {first}=None, exp=None):
        self.engine, self.exp = {name}, exp
    def do_sequence(self):
        self.exp.got_seq = self.engine
""")

    class _Exp:
        _store = object()

    exp = _Exp()
    run_tracking_plugin("either", exp, plugins_dir=tmp_path)
    run_sequence_plugin("either", exp, plugins_dir=tmp_path)
    import openptv2.pipeline.ptv as engine

    assert exp.got is engine and exp.got_seq is engine
