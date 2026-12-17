"""One method picker per stage, with the chosen method's options generated from its declaration.

docs/plans/archive/2026-12-05-method-pickers-and-generated-forms.md. Drives the dialog
models (``Tracking_Params``, ``Main_Params``) and their OK handlers without a
display.
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("traitsui")

from traitsui.api import Group, HGroup, Tabbed  # noqa: E402

from openptv2.config.experiment import Experiment  # noqa: E402
from openptv2.config.parameter_manager import ParameterManager  # noqa: E402
from openptv2.gui import parameter_gui  # noqa: E402
from openptv2.gui.parameter_gui import (  # noqa: E402
    Main_Params,
    ParamHandler,
    TrackHandler,
    Tracking_Params,
)
from openptv2.gui.params_form import ParamsForm  # noqa: E402

pytestmark = pytest.mark.ci

DATA = Path(__file__).resolve().parents[2] / "test_data"
OPTION_KEYS = {"leaf_weight", "max_gap", "vfc_mode", "vfc_radius", "vfc_min_neighbors", "vfc_gate",
               "vfc_post_min_tol", "vfc_bootstrap", "vfc_affine", "epi_weight", "accel_gate",
               "corrective_passes", "corrective_release_ghosts", "corrective_forward"}

LINKER = '''
from pydantic import BaseModel, Field

class Tracking:
    """Links particles by nearest neighbour in 3D.

    Not shown.
    """
    label = "Nearest neighbour"

    class Params(BaseModel):
        radius: float = Field(5.0, gt=0, title="Search radius [mm]")
        both_ways: bool = True

    def __init__(self, ptv=None, exp=None):
        self.exp = exp

    def do_tracking(self):
        pass
'''


def _work(tmp_path: Path, case: str = "test_cavity_small", **sections) -> Path:
    src = DATA / case
    if not src.exists():
        pytest.skip(f"{case} not found")
    work = tmp_path / case
    for part in ("cal", "img", "parameters"):
        if (src / part).exists():
            shutil.copytree(src / part, work / part)
    data = yaml.safe_load((src / "parameters_Run1.yaml").read_text())
    for name, values in sections.items():
        data.setdefault(name, {}).update(values)
    (work / "parameters_Run1.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return work / "parameters_Run1.yaml"


def _exp(y: Path) -> Experiment:
    pm = ParameterManager()
    pm.from_yaml(y)
    return Experiment(pm=pm)


def _ok_tracking(dialog):
    assert TrackHandler().close(SimpleNamespace(object=dialog), True) is True
    TrackHandler().closed(SimpleNamespace(object=dialog), True)


def _ok_main(dialog):
    assert ParamHandler().close(SimpleNamespace(object=dialog), True) is True
    ParamHandler().closed(SimpleNamespace(object=dialog), True)


# --- Tracking parameters ------------------------------------------------------------------------------------------

def test_the_options_on_screen_are_the_chosen_trackers(tmp_path):
    dialog = Tracking_Params(_exp(_work(tmp_path)))
    assert dialog.tracker == "two_phase" and "vfc_radius" in dialog.options.values()
    assert dialog.tracker_help.startswith("Builds 3D candidates")
    dialog.tracker = "fast_3d"
    assert set(dialog.options.values()) == {"postprocess", "epi_weight", "accel_gate", "corrective_passes",
                                            "corrective_release_ghosts", "corrective_forward"}
    assert dialog.tracker_help.startswith("Links the 3D points")


def test_switching_trackers_keeps_what_was_typed_and_ok_saves_only_the_chosen_ones(tmp_path):
    y = _work(tmp_path)
    exp = _exp(y)
    dialog = Tracking_Params(exp)
    dialog.options.vfc_radius = 20.0          # typed for two_phase ...
    dialog.tracker = "fast_3d"
    dialog.options.epi_weight = 0.5
    dialog.tracker = "two_phase"
    assert dialog.options.vfc_radius == 20.0  # ... still there after a detour
    dialog.tracker = "fast_3d"                 # ... but fast_3d is what is chosen on OK
    _ok_tracking(dialog)
    track = yaml.safe_load(y.read_text())["track"]
    assert track["tracker"] == "fast_3d" and track["epi_weight"] == 0.5
    assert "vfc_radius" not in track


def test_ok_adds_no_option_the_yaml_lacks_and_a_second_ok_changes_nothing(tmp_path):
    y = _work(tmp_path)
    original = set(yaml.safe_load(y.read_text())["track"])
    exp = _exp(y)
    for tracker in ("two_phase", "trackcorr", "fast_3d"):
        dialog = Tracking_Params(exp)
        dialog.tracker = tracker
        _ok_tracking(dialog)
        added = set(yaml.safe_load(y.read_text())["track"]) - original
        assert not added & (OPTION_KEYS - {"epi_weight", "accel_gate"}), f"{tracker} added {added & OPTION_KEYS}"
        before = y.read_bytes()
        _ok_tracking(Tracking_Params(exp))
        assert y.read_bytes() == before, f"a second OK with {tracker} rewrote the YAML"


def test_a_bad_value_keeps_the_dialog_open_and_says_which(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(parameter_gui, "_show_problems", lambda title, found: shown.append(found))
    dialog = Tracking_Params(_exp(_work(tmp_path)))
    dialog.options.vfc_radius = -1.0
    dialog.options.max_gap = -2
    assert TrackHandler().close(SimpleNamespace(object=dialog), True) is False
    assert len(shown[0]) == 2
    assert any(text.startswith("Two-phase › Neighbourhood radius [mm]: ") for text in shown[0])
    assert TrackHandler().close(SimpleNamespace(object=dialog), False) is True  # Cancel always closes


def test_a_custom_tracker_gets_a_form_from_its_declaration(tmp_path):
    y = _work(tmp_path)
    (y.parent / "plugins").mkdir()
    (y.parent / "plugins" / "nn_linker.py").write_text(LINKER)
    exp = _exp(y)
    dialog = Tracking_Params(exp)
    assert dialog.tracker_labels["nn_linker"].endswith("Nearest neighbour")
    dialog.tracker = "nn_linker"
    assert dialog.tracker_help == "Links particles by nearest neighbour in 3D."
    assert dialog.options.values() == {"radius": 5.0, "both_ways": True}
    dialog.options.radius = 2.5
    _ok_tracking(dialog)
    data = yaml.safe_load(y.read_text())
    assert data["nn_linker"] == {"radius": 2.5}         # its own section, only what changed
    assert data["track"]["tracker"] == "nn_linker"
    again = Tracking_Params(exp)
    assert again.tracker == "nn_linker" and again.options.radius == 2.5


# --- Main parameters, Sequence tab --------------------------------------------------------------------------------

def test_the_detection_method_and_its_options_are_saved_and_shown_again(tmp_path):
    y = _work(tmp_path)
    exp = _exp(y)
    dialog = Main_Params(exp)
    assert dialog.detection_method == "default" and not dialog.detection_has_options
    assert dialog.correspondence_method == "default"
    assert dialog.detection_help.startswith("Finds the particles in every camera image")
    dialog.detection_method = "bubble"
    assert dialog.detection_has_options and dialog.detection_options.z_thresh == 7.0
    dialog.detection_options.z_thresh = 5.0
    _ok_main(dialog)
    data = yaml.safe_load(y.read_text())
    assert data["plugins"]["selected_detection"] == "bubble"
    assert data["plugins"]["selected_correspondence"] == "default"
    assert data["bubble_detection"] == {"z_thresh": 5.0}
    again = Main_Params(exp)
    assert again.detection_method == "bubble" and again.detection_options.z_thresh == 5.0


def test_an_old_sequence_choice_is_shown_and_saved_as_the_new_keys(tmp_path):
    y = _work(tmp_path, plugins={"selected_sequence": "bubble_sequence"}, pft_version={"Existing_Target": 0})
    dialog = Main_Params(_exp(y))
    assert dialog.detection_method == "bubble"
    _ok_main(dialog)
    data = yaml.safe_load(y.read_text())
    assert data["plugins"]["selected_detection"] == "bubble" and "selected_sequence" not in data["plugins"]
    assert "Existing_Target" not in data["pft_version"] and "bubble_detection" not in data


def test_existing_targets_become_the_keep_detection(tmp_path):
    y = _work(tmp_path, pft_version={"Existing_Target": 1})
    assert Main_Params(_exp(y)).detection_method == "existing"


def test_an_old_custom_sequence_choice_shows_the_standard_ones_which_ok_saves(tmp_path):
    y = _work(tmp_path, plugins={"selected_sequence": "gone_plugin"})
    dialog = Main_Params(_exp(y))
    assert dialog.detection_method == "default"
    _ok_main(dialog)
    plugins = yaml.safe_load(y.read_text())["plugins"]
    assert plugins["selected_detection"] == "default" and "selected_sequence" not in plugins


def test_a_plugin_dropped_in_the_folder_is_offered_when_the_dialog_opens_again(tmp_path):
    y = _work(tmp_path)
    exp = _exp(y)
    assert "spots" not in Main_Params(exp).stage_methods["detection"]
    (y.parent / "plugins").mkdir()
    (y.parent / "plugins" / "spots.py").write_text(
        "class Detection:\n    def __init__(self, ptv=None, exp=None): pass\n    def do_detection(self): pass\n"
    )
    methods = Main_Params(exp).stage_methods
    assert "spots" in methods["detection"] and "spots" not in methods["correspondence"]


# --- the generated form ----------------------------------------------------------------------------------------------

def test_the_form_layout_follows_the_declared_groups_and_rows():
    from openptv2.plugins.two_phase_tracking import TwoPhaseParams
    from openptv2.tracking_setup import TrackingLimits

    tabs = ParamsForm(TwoPhaseParams).default_traits_view().content.content[0]
    assert isinstance(tabs, Tabbed)
    assert [g.label for g in tabs.content] == ["Linking", "Overlapping particles", "Spatial consensus", "Ghost points and confirmation"]
    rows = ParamsForm(TrackingLimits).default_traits_view().content.content[0].content
    assert sum(isinstance(r, HGroup) for r in rows) == 4  # x, y, z, turn
    assert isinstance(ParamsForm(None).default_traits_view().content.content[0], Group)


def test_a_field_named_like_a_form_method_does_not_break_the_form():
    from pydantic import BaseModel

    class Clash(BaseModel):
        values: int = 3
        problems: bool = False

    form = ParamsForm(Clash, {"values": 4})
    assert form.values() == {"values": 4, "problems": False}
    assert form.p_values == 4
