"""The marimo renderer draws the same declarations and saves by the same rules as the Qt dialogs."""

import contextlib
import io
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import yaml

mo = pytest.importorskip("marimo")

from openptv2.choices import (  # noqa: E402
    apply_stage_choices,
    apply_tracking_choices,
    tracker_section,
)
from openptv2.config.parameter_manager import ParameterManager  # noqa: E402
from openptv2.gui import params_marimo  # noqa: E402
from openptv2.plugins.loader import stage_methods, tracking_methods  # noqa: E402
from openptv2.plugins.params import field_specs, shown_values  # noqa: E402
from openptv2.tracking_setup import TrackingLimits  # noqa: E402

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "src" / "openptv2" / "gui" / "parameters_nb.py"
CAVITY = ROOT / "test_data" / "test_cavity_small"


def _models():
    models = [("search box", TrackingLimits)]
    models += [(n, m.model) for n, m in tracking_methods(None).items()]
    models += [(n, m.model) for n, m in stage_methods("detection", None).items() if m.model is not None]
    return models


@pytest.mark.parametrize("name, model", _models(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_declared_option_is_drawn_and_reads_back(name, model):
    form = params_marimo.form(mo, model, {})
    assert set(form.value) == {s.name for s in field_specs(model)}
    values = params_marimo.form_values(model, form.value)
    assert values == shown_values(model, {})
    assert params_marimo.form_problems(model, values) == []
    params_marimo.layout(mo, model, form)


def test_a_value_outside_the_bounds_opens_and_is_reported():
    model = tracking_methods(None)["two_phase"].model
    form = params_marimo.form(mo, model, {"vfc_radius": -1.0})
    values = params_marimo.form_values(model, form.value)
    (problem,) = params_marimo.form_problems(model, values, "Two-phase")
    assert problem.startswith("Two-phase › ") and "greater than 0" in problem


@pytest.fixture
def work(tmp_path):
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    folder = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, folder / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", folder / "parameters_Run1.yaml")
    return folder / "parameters_Run1.yaml"


def test_saving_the_same_choices_as_the_qt_dialogs_gives_the_same_file(work, tmp_path):
    pytest.importorskip("traitsui")
    from openptv2.config.experiment import Experiment
    from openptv2.gui.parameter_gui import (
        Main_Params,
        ParamHandler,
        TrackHandler,
        Tracking_Params,
    )

    other = tmp_path / "notebook"
    shutil.copytree(work.parent, other)

    def load(path):
        pm = ParameterManager()
        with contextlib.redirect_stdout(io.StringIO()):
            pm.from_yaml(path)
        return pm

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        exp = Experiment(pm=load(work))
        main = Main_Params(exp)
        main.detection_method = "bubble"
        main.detection_options.z_thresh = 5.0
        ParamHandler().closed(type("I", (), {"object": main})(), True)
        track = Tracking_Params(exp)
        track.tracker = "fast_3d"
        track.options.epi_weight = 0.5
        TrackHandler().closed(type("I", (), {"object": track})(), True)

        pm = load(other / work.name)
        methods = {"detection": stage_methods("detection", None), "correspondence": stage_methods("correspondence", None)}
        bubble = methods["detection"]["bubble"]
        apply_stage_choices(pm.parameters, {
            "detection": (bubble, {**shown_values(bubble.model, {}), "z_thresh": 5.0}),
            "correspondence": (methods["correspondence"]["default"], {}),
        }, {"detection": "default", "correspondence": "default"})
        fast = tracking_methods(None)["fast_3d"]
        apply_tracking_choices(
            pm.parameters, fast, direction=track.direction, align_4cam=track.align_4cam,
            limits=shown_values(TrackingLimits, pm.parameters["track"]),
            values={**shown_values(fast.model, tracker_section(pm.parameters, fast)), "epi_weight": 0.5})
        pm.to_yaml(other / work.name)

    qt, notebook = (yaml.safe_load(p.read_text()) for p in (work, other / work.name))
    for key in ("plugins", "track", "bubble_detection"):
        assert qt[key] == notebook[key], key


def test_the_notebook_runs_every_cell(work, tmp_path):
    before = work.read_bytes()
    out = tmp_path / "out.html"
    done = subprocess.run(
        [sys.executable, "-m", "marimo", "export", "html", str(NOTEBOOK), "-o", str(out), "--", "--yaml", str(work)],
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    page = out.read_text()
    assert "Detection method" in page and "How far a particle can move" in page
    assert "Traceback" not in done.stderr
    assert work.read_bytes() == before  # nothing is saved without the button
