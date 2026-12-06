"""Preview on a few frames reruns only the stages a change affects, and never touches the experiment
(openptv2.batch.preview)."""

import contextlib
import io
import shutil
import warnings
from pathlib import Path

import pytest
import yaml

from openptv2.batch.preview import preview

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


@pytest.fixture
def work(tmp_path):
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    folder = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, folder / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", folder / "parameters_Run1.yaml")
    return folder / "parameters_Run1.yaml"


def _preview(y, **kw):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        return preview(y, frames=3, **kw)


def _ran(result):
    return [s.stage for s in result.stages if not s.reused]


def _params(y, section, **values):
    data = yaml.safe_load(y.read_text())
    data.setdefault(section, {}).update(values)
    return data


def test_only_what_a_change_affects_runs_again(work):
    first = _preview(work)
    assert _ran(first) == ["detection", "correspondence", "tracking"]
    assert len(first.particles) == 4 and min(first.particles) > 0 and first.points > 0
    assert first.linked is not None and 0 <= first.linked <= 1
    assert _ran(_preview(work)) == []
    assert _ran(_preview(work, parameters=_params(work, "track", dvxmax=9.0))) == ["tracking"]
    assert _ran(_preview(work, parameters=_params(work, "criteria", eps0=0.08))) == ["correspondence", "tracking"]
    assert _ran(_preview(work, parameters=_params(work, "ptv", triangulation="pairs"))) == [
        "correspondence", "tracking"]
    changed = _preview(work, parameters=_params(work, "targ_rec", sumg_min=400))
    assert _ran(changed) == ["detection", "correspondence", "tracking"]
    assert sum(changed.particles) < sum(first.particles)


def test_a_reused_result_equals_a_fresh_one(work):
    _preview(work)
    changed = _params(work, "track", dvxmax=2.0, dvxmin=-2.0, dvymax=2.0, dvymin=-2.0, dvzmax=2.0, dvzmin=-2.0)
    reused = _preview(work, parameters=changed)
    fresh = _preview(work, parameters=changed, fresh=True)
    assert (reused.points, reused.linked, reused.step_median) == (fresh.points, fresh.linked, fresh.step_median)


def test_a_tracker_that_rewrites_the_matching_gets_a_fresh_one(work):
    corrected = _params(work, "track", tracker="two_phase", shared_correction=True)
    _preview(work, parameters=corrected)
    again = dict(corrected, track={**corrected["track"], "max_gap": 3})
    assert _ran(_preview(work, parameters=again)) == ["correspondence", "tracking"]


def test_the_experiment_is_not_touched(work):
    before = sorted(p.relative_to(work.parent) for p in work.parent.rglob("*") if ".preview" not in p.parts)
    text = work.read_bytes()
    result = _preview(work)
    after = sorted(p.relative_to(work.parent) for p in work.parent.rglob("*") if ".preview" not in p.parts)
    assert after == before and work.read_bytes() == text
    assert result.workspace == work.parent / ".preview" / "parameters_Run1"
    assert "Points that continue into the next frame" in result.text()


def test_the_tracking_dialog_previews_its_unsaved_values(work):
    pytest.importorskip("traitsui")
    from openptv2.config.experiment import Experiment
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.gui.parameter_gui import Tracking_Params

    pm = ParameterManager()
    pm.from_yaml(work)
    dialog = Tracking_Params(Experiment(pm=pm))
    dialog.preview_frames = 3
    saved = work.read_bytes()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        first = dialog.preview_with_these_values()
        dialog.limits.dvxmax = 9.0
        second = dialog.preview_with_these_values()
    assert "detection (default): run in" in first
    assert "detection (default): kept" in second and "tracking" in second and "run in" in second
    assert work.read_bytes() == saved
