"""Fields that were YAML-only: they load, save only what changed, and refuse bad values.
And the splitter note when the run and the calibration disagree."""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("traitsui")

from openptv2.config.parameter_models import splitter_warning  # noqa: E402
from openptv2.gui.parameter_gui import CalHandler, Calib_Params, Main_Params  # noqa: E402

from .test_parameter_help import _experiment  # noqa: E402

pytestmark = pytest.mark.ci


def _ok(handler, dialog):
    handler.closed(type("Info", (), {"object": dialog})(), True)
    return yaml.safe_load(Path(dialog.experiment.pm.yaml_path).read_text())


def test_main_fields_are_written_only_when_changed(tmp_path):
    from openptv2.gui.parameter_gui import ParamHandler

    exp = _experiment(tmp_path)
    before = yaml.safe_load(Path(exp.pm.yaml_path).read_text())
    saved = _ok(ParamHandler(), Main_Params(exp))
    for section, key in (("criteria", "candidate_limit"), ("ptv", "highpass_size")):
        assert (key in (saved.get(section) or {})) == (key in (before.get(section) or {}))
    assert saved["output"]["store"] == "res/run.zarr"  # saving a YAML always names its store
    dialog = Main_Params(exp)
    dialog.Candidate_Limit, dialog.HighPass_Size, dialog.Result_Store = 0, 31, "res/other.zarr"
    saved = _ok(ParamHandler(), dialog)
    assert saved["criteria"]["candidate_limit"] is None and saved["ptv"]["highpass_size"] == 31
    assert saved["output"]["store"] == "res/other.zarr"
    assert Main_Params(exp).Candidate_Limit == 0


@pytest.mark.parametrize("name, value, word", [("Candidate_Limit", 1, "candidates"), ("HighPass_Size", 0, "filter"),
                                               ("Result_Store", "res/run.h5", "zarr")])
def test_main_refuses_bad_values(tmp_path, name, value, word):
    dialog = Main_Params(_experiment(tmp_path))
    assert dialog.problems() == []
    setattr(dialog, name, value)
    assert word in " ".join(dialog.problems())


def test_the_plane_names_are_saved_with_their_count(tmp_path):
    exp = _experiment(tmp_path)
    dialog = Calib_Params(exp)
    dialog.plane_names = "cal/a_cam, cal/b_cam"
    saved = _ok(CalHandler(), dialog)
    assert saved["multi_planes"] == {"n_planes": 2, "plane_name": ["cal/a_cam", "cal/b_cam"]}
    assert Calib_Params(exp).plane_names == "cal/a_cam, cal/b_cam"


def test_the_dialogs_say_when_the_splitter_switches_disagree(tmp_path):
    assert splitter_warning({}) == ""
    assert splitter_warning({"ptv": {"splitter": True}, "cal_ori": {"cal_splitter": True}}) == ""
    exp = _experiment(tmp_path)
    main, cal = Main_Params(exp), Calib_Params(exp)
    assert main.splitter_note == "" and cal.splitter_note == ""
    main.Splitter, cal._cal_splitter = True, True
    assert "ptv.splitter" in main.splitter_note and "cal_ori.cal_splitter" in cal.splitter_note
