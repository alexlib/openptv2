"""The Tracking Parameters dialog offers the experiment's own tracking plugins.

Discovery finds a custom tracker by its ``Tracking`` class (any file name in
``<experiment>/plugins/``), but the dialog's tracker field listed only the
three kept trackers: a YAML that selected a custom tracker showed two_phase,
and pressing OK replaced the selection with two_phase. Now the custom trackers
are listed after the kept ones, labelled with the first line of their
docstring, and a custom selection survives the dialog.
docs/plans/2026-12-04-plugin-design-from-trackntrace.md, step 2.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("traitsui")

from openptv2.gui.parameter_gui import TrackHandler, Tracking_Params  # noqa: E402
from openptv2.tracking_setup import TRACKERS, resolve_tracking_setup  # noqa: E402
from tests.gui.test_gui_tracker_combinations import _experiment, _prepare  # noqa: E402

PLUGIN = '''
class Tracking:
    """Links particles by magic: nearest neighbour in 3D.

    More text that is not shown in the picker.
    """
    def __init__(self, ptv=None, exp=None):
        self.exp = exp
    def do_tracking(self):
        pass
'''


@pytest.fixture
def work(tmp_path):
    work = _prepare(tmp_path, roi=False)
    (work / "plugins").mkdir()
    (work / "plugins" / "my_linker.py").write_text(PLUGIN)
    (work / "plugins" / "helpers.py").write_text("def f():\n    return 1\n")  # not a plugin
    return work


def _ok(exp, **choices):
    dialog = Tracking_Params(exp)
    for name, value in choices.items():
        setattr(dialog, name, value)
    TrackHandler().closed(SimpleNamespace(object=dialog), is_ok=True)


def test_the_picker_offers_the_kept_trackers_then_the_plugins(work):
    dialog = Tracking_Params(_experiment(work))
    options = list(dialog.trait("tracker").handler.values)
    assert options == [*TRACKERS, "my_linker"]
    assert "my_linker" in dialog.tracker_labels["my_linker"]
    # the docstring's first paragraph is shown under the picker
    dialog.tracker = "my_linker"
    assert "Links particles by magic" in dialog.tracker_help
    assert "More text" not in dialog.tracker_help
    # the order prefix keeps the kept trackers first and is stripped for display
    assert sorted(dialog.tracker_labels.values())[0] == dialog.tracker_labels[TRACKERS[0]]


def test_a_custom_tracker_can_be_chosen_and_is_kept(work):
    exp = _experiment(work)
    _ok(exp, tracker="my_linker")
    params = exp.pm.parameters
    setup = resolve_tracking_setup(params["track"], params["plugins"])
    assert setup.custom and setup.tracker == "my_linker"
    assert Tracking_Params(exp).tracker == "my_linker"  # shown again when re-opened


def test_ok_without_changes_keeps_a_custom_selection(work):
    """It used to show two_phase and write it back."""
    exp = _experiment(work)
    exp.pm.parameters["track"]["tracker"] = "my_linker"  # as a hand-edited YAML has it
    exp.pm.parameters.setdefault("plugins", {})["selected_tracking"] = "my_linker"
    _ok(exp)  # open, change nothing, OK
    params = exp.pm.parameters
    assert resolve_tracking_setup(params["track"], params["plugins"]).tracker == "my_linker"


def test_switching_back_to_a_kept_tracker(work):
    exp = _experiment(work)
    _ok(exp, tracker="my_linker")
    _ok(exp, tracker="trackcorr")
    params = exp.pm.parameters
    setup = resolve_tracking_setup(params["track"], params["plugins"])
    assert not setup.custom and setup.tracker == "trackcorr"
