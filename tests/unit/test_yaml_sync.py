"""The GUI saves the YAML before every run, and never silently reverts a change on disk.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 11 and 12:

- Before every run the GUI saves the active YAML, so memory and file agree
  and the run log's hash is the hash of what ran.
- Before saving, the file's hash is compared with the one loaded (or last
  saved); if the file changed on disk (a batch run wrote its overrides, the
  calibration GUI wrote orientation results) the GUI asks: overwrite, reload,
  or neither. Without someone to ask (a script), the save is refused.

The checks are toolkit-free (``ParameterManager``, ``Experiment``); the GUI
only supplies the question (``Experiment.on_yaml_changed``).
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openptv2.config.experiment import Experiment, YamlChangedOnDiskError
from openptv2.config.parameter_manager import ParameterManager

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


@pytest.fixture
def yaml_file(tmp_path) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    y = tmp_path / "parameters_Run1.yaml"
    shutil.copy(CAVITY / "parameters_Run1.yaml", y)
    return y


def _experiment(y: Path) -> Experiment:
    pm = ParameterManager()
    pm.from_yaml(y)
    return Experiment(pm=pm)


def _edit_on_disk(y: Path, last: int) -> None:
    data = yaml.safe_load(y.read_text())
    data["sequence"]["last"] = last
    y.write_text(yaml.safe_dump(data, sort_keys=False))


def test_the_manager_knows_when_its_file_changed_on_disk(yaml_file):
    pm = ParameterManager()
    pm.from_yaml(yaml_file)
    assert not pm.changed_on_disk()
    _edit_on_disk(yaml_file, 10002)
    assert pm.changed_on_disk()
    pm.from_yaml(yaml_file)
    assert not pm.changed_on_disk()


def test_saving_its_own_file_keeps_it_in_step(yaml_file):
    pm = ParameterManager()
    pm.from_yaml(yaml_file)
    pm.parameters["sequence"]["last"] = 10003
    pm.to_yaml(yaml_file)
    assert not pm.changed_on_disk()
    # saving what the file already says doesn't rewrite it
    stamp = yaml_file.stat().st_mtime_ns
    pm.to_yaml(yaml_file)
    assert yaml_file.stat().st_mtime_ns == stamp


def test_a_file_changed_on_disk_is_not_overwritten_without_asking(yaml_file):
    exp = _experiment(yaml_file)
    exp.pm.parameters["sequence"]["last"] = 10003
    _edit_on_disk(yaml_file, 10002)
    before = yaml_file.read_bytes()
    with pytest.raises(YamlChangedOnDiskError, match="parameters_Run1.yaml"):
        exp.save_active()
    assert yaml_file.read_bytes() == before


@pytest.mark.parametrize("choice, saved, last_in_memory, last_on_disk", [
    ("overwrite", True, 10003, 10003),
    ("reload", False, 10002, 10002),
    ("cancel", False, 10003, 10002),
])
def test_the_question_decides(yaml_file, choice, saved, last_in_memory, last_on_disk):
    exp = _experiment(yaml_file)
    asked = []
    exp.on_yaml_changed = lambda path: asked.append(Path(path).name) or choice
    exp.pm.parameters["sequence"]["last"] = 10003
    _edit_on_disk(yaml_file, 10002)
    assert exp.save_active() is saved
    assert asked == ["parameters_Run1.yaml"]
    assert exp.pm.parameters["sequence"]["last"] == last_in_memory
    assert yaml.safe_load(yaml_file.read_text())["sequence"]["last"] == last_on_disk
    # nothing changed on disk since: no question
    asked.clear()
    exp.save_active()
    assert asked == [] or choice == "cancel"


def _main_gui(exp: Experiment) -> SimpleNamespace:
    return SimpleNamespace(exp1=exp, pm=exp.pm)


def test_the_gui_saves_before_a_run(yaml_file, monkeypatch):
    import openptv2.plugins as plugins
    from openptv2.pipeline import ptv

    seen = []
    monkeypatch.setattr(plugins, "run_sequence",
                        lambda exp, *names, **kw: seen.append(yaml.safe_load(yaml_file.read_text())))
    exp = _experiment(yaml_file)
    exp.pm.parameters["sequence"]["last"] = 10003  # changed in a dialog, not saved
    ptv.run_sequence_plugin(_main_gui(exp))
    assert [d["sequence"]["last"] for d in seen] == [10003]


def test_a_run_whose_save_is_declined_does_not_start(yaml_file, monkeypatch):
    import openptv2.plugins as plugins
    from openptv2.pipeline import ptv

    seen = []
    monkeypatch.setattr(plugins, "run_tracking_plugin", lambda name, exp, **kw: seen.append(name))
    data = yaml.safe_load(yaml_file.read_text())
    data.setdefault("plugins", {})["selected_tracking"] = "trackcorr"  # the run reads its choice from the YAML
    yaml_file.write_text(yaml.safe_dump(data, sort_keys=False))
    exp = _experiment(yaml_file)
    exp.on_yaml_changed = lambda path: "cancel"
    _edit_on_disk(yaml_file, 10002)
    main = _main_gui(exp)
    ptv.run_tracking_plugin(main)
    assert seen == []
    exp.on_yaml_changed = lambda path: "reload"  # reloaded: run again to use it
    ptv.run_tracking_plugin(main)
    assert seen == []
    ptv.run_tracking_plugin(main)
    assert seen == ["trackcorr"]
