import builtins
import importlib
import sys
import tomllib
from pathlib import Path


def test_experiment_imports_without_traits(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "traits.api" or name.startswith("traits."):
            raise ModuleNotFoundError("No module named 'traits'")
        return real_import(name, globals, locals, fromlist, level)

    for name in list(sys.modules):
        if name == "openptv2.gui" or name.startswith("openptv2.gui."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    experiment = importlib.import_module("openptv2.gui.experiment")

    paramset = experiment.Paramset(name="Run1", yaml_path=Path("parameters_Run1.yaml"))
    exp = experiment.Experiment()

    assert paramset.name == "Run1"
    assert paramset.yaml_path == Path("parameters_Run1.yaml")
    assert exp.paramsets == []
    assert exp.active_params is None


def test_the_model_never_imports_traits(monkeypatch):
    """The experiment model (openptv2.config.experiment) is toolkit-free: it
    imports with traits blocked, and its objects are plain, not traits."""
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "traits" or name.startswith("traits."):
            raise ModuleNotFoundError("No module named 'traits'")
        return real_import(name, globals, locals, fromlist, level)

    for name in list(sys.modules):
        if name.startswith("openptv2.config") or name.startswith("openptv2.gui"):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    model = importlib.import_module("openptv2.config.experiment")
    exp = model.Experiment()
    exp.paramsets.append(model.Paramset(name="Run1", yaml_path=Path("p.yaml")))
    assert type(exp).__mro__[1:] == (object,)
    assert exp.paramsets[0].name == "Run1"


def test_traits_is_gui_only_dependency():
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))

    dependencies = data["project"]["dependencies"]
    gui_dependencies = data["project"]["optional-dependencies"]["gui"]

    assert not any(dep.startswith("traits") for dep in dependencies)
    assert any(dep.startswith("traits") for dep in gui_dependencies)
