"""Every parameter field explains itself, and the reference page says what the GUI says.

docs/gui-parameters-guide.md, docs/gui-parameter-reference.md: a hover tip on every field
(what it does, when to change it), a note on which search-box limits the chosen tracker
uses, and "Suggest from my data" for the tracker and the overlapping-particle options.
"""

import ast
import contextlib
import importlib.util
import io
import shutil
import warnings
from pathlib import Path

import pytest
import yaml

pytest.importorskip("traitsui")

from traitsui.api import Group, Item, spring  # noqa: E402

from openptv2.config.experiment import Experiment  # noqa: E402
from openptv2.config.parameter_manager import ParameterManager  # noqa: E402
from openptv2.gui.parameter_gui import (  # noqa: E402
    Calib_Params,
    Main_Params,
    TrackHandler,
    Tracking_Params,
)
from openptv2.gui.parameter_tips import CAL_TABS, CAL_TIPS, MAIN_TABS, MAIN_TIPS  # noqa: E402
from openptv2.gui.params_form import ParamsForm  # noqa: E402
from openptv2.plugins.loader import stage_methods, tracking_methods  # noqa: E402
from openptv2.plugins.params import field_specs  # noqa: E402
from openptv2.tracking_setup import TRACKER_LIMITS_NOTES, TRACKERS, TrackingLimits  # noqa: E402

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]
CAVITY = ROOT / "test_data" / "test_cavity_small"


def _items(group) -> list[str]:
    names = []
    for part in group.content:
        if isinstance(part, Item):
            names.append(part.name)
        elif isinstance(part, Group):
            names.extend(_items(part))
    return names


def test_every_field_of_main_parameters_has_a_tip():
    view = Main_Params.class_trait_view("Main_Params_View")
    shown = {n for n in _items(view.content) if n and not n.startswith(("detection_", "correspondence_")) and n != "splitter_note"}
    assert shown == set(MAIN_TIPS), f"no tip: {shown - set(MAIN_TIPS)}; tip for a field not shown: {set(MAIN_TIPS) - shown}"
    assert {n for names in MAIN_TABS.values() for n in names} == set(MAIN_TIPS)
    traits = Main_Params.class_traits()
    for name, (key, _text) in MAIN_TIPS.items():
        assert f"[YAML: {key}]" in " ".join(traits[name].tooltip.split()), name


def test_every_field_of_calibration_parameters_has_a_tip():
    view = Calib_Params.class_trait_view("Calib_Params_View")
    shown = {n for n in _items(view.content) if n and n not in (spring.name, "splitter_note")}
    assert shown == set(CAL_TIPS), f"no tip: {shown - set(CAL_TIPS)}; tip for a field not shown: {set(CAL_TIPS) - shown}"
    assert [n for names in CAL_TABS.values() for n in names] == list(dict.fromkeys(
        n for names in CAL_TABS.values() for n in names))
    assert {n for names in CAL_TABS.values() for n in names} == set(CAL_TIPS)
    traits = Calib_Params.class_traits()
    for name, (key, _text) in CAL_TIPS.items():
        assert f"[YAML: {key}]" in " ".join(traits[name].tooltip.split()), name


def test_the_pickers_have_tips():
    view = Tracking_Params.class_trait_view("Tracking_Params_View")

    def items(group):
        for part in group.content:
            if isinstance(part, Item):
                yield part
            elif isinstance(part, Group):
                yield from items(part)

    tips = {i.name: i.tooltip for i in items(view.content)}
    assert "track.tracker" in tips["tracker"] and "track.direction" in tips["direction"]
    main = {i.name: i.tooltip for i in items(Main_Params.class_trait_view("Main_Params_View").content)}
    for stage in ("detection", "correspondence"):
        assert f"plugins.selected_{stage}" in " ".join(main[f"{stage}_method"].split())


def test_the_calibration_splitter_switch_is_saved_from_the_dialog(tmp_path):
    from openptv2.gui.parameter_gui import CalHandler

    exp = _experiment(tmp_path)
    dialog = Calib_Params(exp)
    dialog._cal_splitter = True
    CalHandler().closed(type("Info", (), {"object": dialog})(), True)
    assert exp.pm.parameters["cal_ori"]["cal_splitter"] is True


def _all_models():
    models = [("search box", TrackingLimits)]
    models += [(n, m.model) for n, m in tracking_methods(None).items() if m.model is not None]
    models += [(n, m.model) for stage in ("detection", "correspondence")
               for n, m in stage_methods(stage, None).items() if m.model is not None]
    return models


@pytest.mark.parametrize("name, model", _all_models(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_declared_option_has_a_label_and_a_description(name, model):
    for spec in field_specs(model):
        assert spec.label != spec.name, f"{name}.{spec.name}: no title"
        assert len(spec.help) > 20, f"{name}.{spec.name}: no description"


def test_the_hover_text_of_an_option_gives_its_default_bounds_and_key():
    from openptv2.plugins.two_phase_tracking import TwoPhaseParams

    form = ParamsForm(TwoPhaseParams)
    tip = form.trait("vfc_radius").tooltip
    assert "Default: 10.0." in tip and "Allowed: > 0." in tip and "[YAML key: vfc_radius]" in tip
    assert "Default: 0.0 (off)." in form.trait("vfc_gate").tooltip


def test_each_tracker_says_which_limits_it_uses(tmp_path):
    exp = _experiment(tmp_path)
    dialog = Tracking_Params(exp)
    for tracker in TRACKERS:
        dialog.tracker = tracker
        assert " ".join(dialog.limits_note.split()) == TRACKER_LIMITS_NOTES[tracker]


def test_the_reference_page_is_up_to_date():
    spec = importlib.util.spec_from_file_location("gui_reference", ROOT / "scripts" / "gui_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0, "run: uv run python scripts/gui_reference.py"


def _experiment(tmp_path: Path, sequence: bool = False) -> Experiment:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    y = work / "parameters_Run1.yaml"
    if sequence:
        from openptv2.batch.pyptv_batch import run_batch

        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            run_batch(y, 10000, 10004, mode="sequence")
    pm = ParameterManager()
    pm.from_yaml(y)
    return Experiment(pm=pm)


def test_suggest_needs_the_sequence_results_first(tmp_path):
    dialog = Tracking_Params(_experiment(tmp_path))
    assert dialog.suggest_from_data().startswith("Run the sequence step first")


def test_suggest_measures_the_points_and_fills_the_dialog(tmp_path, monkeypatch):
    exp = _experiment(tmp_path, sequence=True)
    monkeypatch.chdir(Path(exp.pm.yaml_path).parent)
    dialog = Tracking_Params(exp)
    dialog.tracker = "trackcorr"
    text = dialog.suggest_from_data()
    assert "shared-blob flag" in text and "Typical step" in text and "Measured on 5 frames only" in text
    # test_cavity_small: noisy, about half the points in shared blobs -> two_phase with both extras
    assert dialog.tracker == "two_phase" and dialog.options.shared_correction is True
    TrackHandler().closed(type("Info", (), {"object": dialog})(), True)
    saved = yaml.safe_load(Path(exp.pm.yaml_path).read_text())
    assert saved["track"]["tracker"] == "two_phase" and saved["track"]["shared_correction"] is True
    assert saved["ptv"]["shared_pass"] is True


def _track_keys_read(path: Path) -> set[str]:
    """Keys a module reads from its ``track_cfg``."""
    keys = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        var = key = None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args \
                and isinstance(n.args[0], ast.Constant):
            var, key = ast.unparse(n.func.value), n.args[0].value
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
            var, key = ast.unparse(n.value), n.slice.value
        elif isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant) \
                and isinstance(n.ops[0], (ast.In, ast.NotIn)):
            var, key = ast.unparse(n.comparators[0]), n.left.value
        if var == "track_cfg" and isinstance(key, str):
            keys.add(key)
    return keys


def test_every_key_an_offered_tracker_reads_has_a_field_or_is_listed():
    from openptv2.config.parameter_models import section_models
    from openptv2.plugins.yaml_only import YAML_ONLY

    shown = set(section_models()["track"].model_fields)
    for m in tracking_methods(None).values():
        shown |= {s.name for s in field_specs(m.model)}
    listed = {k.split(".", 1)[1] for k in YAML_ONLY}
    src = ROOT / "src" / "openptv2"
    read = set()
    for name in ("plugins/two_phase_tracking.py", "plugins/default_tracking.py", "track_assisted.py", "holistic.py"):
        read |= _track_keys_read(src / name)
    read -= {"bidirectional"}  # set by the plugin from track.direction
    assert not read - shown - listed, f"add a field, or list in plugins/yaml_only.py: {sorted(read - shown - listed)}"
    assert not listed & shown, f"has a field now, remove from yaml_only: {sorted(listed & shown)}"
    assert not listed - read, f"no longer read: {sorted(listed - read)}"
