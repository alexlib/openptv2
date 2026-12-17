"""A plugin declares its options once (pydantic ``Params``); GUIs draw them, runs check them.

docs/plans/archive/2026-12-05-method-pickers-and-generated-forms.md. This file covers the
toolkit-free part: what a declaration turns into (``FieldSpec``), what a form shows
and saves, how bad values are reported, the run-time check, the method lists, and
that the declared defaults are the ones the plugins' code uses.
"""

import ast
import contextlib
import io
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Literal

import pytest
import yaml
from pydantic import BaseModel, Field

from openptv2.config.parameter_models import migrate_sequence_selection, stage_selection
from openptv2.plugins import loader
from openptv2.plugins.params import (
    check_section,
    field_specs,
    method,
    params_model,
    params_section,
    problems,
    shown_values,
    values_to_write,
)

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]
CAVITY = ROOT / "test_data" / "test_cavity_small"


class Example(BaseModel):
    radius: float = Field(5.0, gt=0, le=50, title="Search radius [mm]", description="How far to look.",
                          json_schema_extra={"group": "Linking", "row": "r"})
    tries: int = Field(3, ge=1, title="Tries", json_schema_extra={"group": "Linking", "row": "r"})
    mode: Literal["a", "b"] = Field("a", json_schema_extra={"choices": {"a": "Mode A"}})
    gate: float | None = Field(None, ge=0, json_schema_extra={"none_as": 0.0})
    order: list[int] = Field(default_factory=lambda: [0, 1])
    name: str = "x"
    on: bool = False


def test_a_declaration_becomes_fields_a_gui_can_draw():
    specs = {s.name: s for s in field_specs(Example)}
    assert [s.name for s in field_specs(Example)] == ["radius", "tries", "mode", "gate", "order", "name", "on"]
    r = specs["radius"]
    assert (r.kind, r.label, r.help, r.default) == ("float", "Search radius [mm]", "How far to look.", 5.0)
    assert (r.minimum, r.exclusive_minimum, r.maximum, r.group, r.row) == (0, True, 50, "Linking", "r")
    assert specs["tries"].kind == "int" and specs["tries"].minimum == 1
    assert specs["mode"].kind == "choice" and specs["mode"].choices == (("a", "Mode A"), ("b", "b"))
    assert specs["gate"].kind == "float" and specs["gate"].none_as == 0.0 and specs["gate"].optional
    assert specs["order"].kind == "text" and specs["order"].yaml_text and specs["order"].default == [0, 1]
    assert specs["name"].kind == "text" and not specs["name"].yaml_text
    assert specs["on"].kind == "bool" and specs["name"].label == "name"  # no title: the key


def test_what_a_form_shows_and_gives_back():
    specs = {s.name: s for s in field_specs(Example)}
    assert specs["gate"].show(None) == 0.0 and specs["gate"].value(0.0) is None and specs["gate"].value(0.4) == 0.4
    assert specs["order"].show([0, 1, 3, 2]) == "[0, 1, 3, 2]"
    assert specs["order"].value("[0, 1, 3, 2]") == [0, 1, 3, 2]


def test_an_option_without_a_default_is_refused():
    class NoDefault(BaseModel):
        radius: float

    with pytest.raises(TypeError, match="NoDefault.radius: a plugin option needs a default"):
        field_specs(NoDefault)


def test_shown_is_the_yaml_else_the_default_and_saved_is_what_the_yaml_has_or_what_changed():
    section = {"radius": 7.0, "unrelated": 1}
    shown = shown_values(Example, section)
    assert shown["radius"] == 7.0 and shown["tries"] == 3
    # nothing changed: only the key the YAML has comes back (with its value)
    assert values_to_write(Example, section, shown) == {"radius": 7.0}
    # a changed option the YAML lacks is written; unchanged ones are not
    assert values_to_write(Example, section, {**shown, "tries": 4}) == {"radius": 7.0, "tries": 4}


def test_bad_values_are_named_by_label_in_a_form_and_by_key_in_a_run():
    found = problems(Example, {"radius": -1.0, "mode": "c"})
    assert [key for key, _ in found] == ["radius", "mode"]
    assert found[0][1].startswith("Search radius [mm]: Input should be greater than 0")
    assert check_section(Example, {"radius": -1.0, "other_trackers_key": "x"}, "track") == [
        "track.radius: Input should be greater than 0 (got -1.0)"
    ]
    assert check_section(Example, {"radius": 2}, "track") == []
    assert check_section(None, {"radius": -1}, "track") == []


def test_what_a_plugin_class_declares():
    class One:
        """Links by magic.

        More text."""

        Params = Example

    class Several:
        label = "Shared runner"
        description = "Runs a and b."
        params_section = "track"
        Params = {"a": Example}

    m = method("my_linker", One)
    assert (m.label, m.description, m.model, m.section) == ("my_linker", "Links by magic.", Example, "my_linker")
    assert params_model(Several, "a") is Example and params_model(Several, "b") is None
    assert params_section(Several, "a") == "track"
    assert method("a", Several).label == "Shared runner" and method("a", Several).description == "Runs a and b."


def test_the_methods_offered_for_each_stage(tmp_path):
    (tmp_path / "my_detector.py").write_text(
        "from pydantic import BaseModel\n"
        "class Detection:\n"
        "    '''Finds spots by magic.'''\n"
        "    class Params(BaseModel):\n"
        "        size: int = 3\n"
        "    def __init__(self, ptv=None, exp=None): pass\n"
        "    def do_detection(self): pass\n"
    )
    det = loader.stage_methods("detection", tmp_path)
    assert list(det)[0] == "default" and "existing" in det
    assert det["bubble"].section == "bubble_detection" and det["bubble"].model is not None
    assert det["my_detector"].label == "my_detector (plugin)"
    assert det["my_detector"].section == "my_detector" and det["my_detector"].description == "Finds spots by magic."
    assert list(loader.stage_methods("correspondence", tmp_path)) == ["default"]
    trk = loader.tracking_methods(None)
    assert list(trk) == ["two_phase", "trackcorr", "fast_3d"]
    assert all(m.section == "track" and m.model is not None and m.description for m in trk.values())


@pytest.mark.parametrize("name, detection", [
    ("splitter_sequence", "default"), ("ext_sequence_splitter", "default"), ("bubble", "bubble"),
    ("bubble_sequence", "bubble"), ("ext_sequence_bubble", "bubble"), ("rembg_sequence", "rembg"),
])
def test_old_sequence_names_are_translated(name, detection):
    params = {"ptv": {"splitter": True}, "plugins": {"selected_sequence": name}}
    assert stage_selection(params) == (detection, "default")
    migrate_sequence_selection(params)
    assert params["plugins"] == {"selected_detection": detection, "selected_correspondence": "default"}


def test_an_old_custom_sequence_name_is_refused():
    params = {"plugins": {"selected_sequence": "my_plugin"}}
    migrate_sequence_selection(params)
    assert params["plugins"] == {"selected_sequence": "my_plugin"}  # kept, so the run can name it
    with pytest.raises(ValueError, match="old combined sequence plugin"):
        stage_selection(params)


# --- the declared defaults are the ones the code uses -----------------------------------------------------------

def _code_defaults(path: Path, keys: set[str]) -> dict[str, list]:
    """``<dict>.get("key", <constant>)`` calls in a source file, for the declared keys: key -> defaults."""
    found: dict[str, list] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and len(node.args) == 2 and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in keys and isinstance(node.args[1], ast.Constant)):
            found.setdefault(node.args[0].value, []).append(node.args[1].value)
    return found


def _models():
    from openptv2.plugins.bubble_detection import BubbleParams
    from openptv2.plugins.default_tracking import Fast3DParams, TrackcorrParams
    from openptv2.plugins.two_phase_tracking import TwoPhaseParams

    src = ROOT / "src" / "openptv2"
    return [
        (TwoPhaseParams, [src / "plugins" / "two_phase_tracking.py", src / "tracking_setup.py"]),
        (TrackcorrParams, [src / "track_assisted.py", src / "tracking_setup.py"]),
        (Fast3DParams, [src / "track_assisted.py", src / "tracking_setup.py"]),
        (BubbleParams, [src / "plugins" / "bubble_detection.py"]),
    ]


#: (file, key, default) that are not the option's default, and why
NOT_DEFAULTS = {
    # translating the old `trackcorr_engine: 3d_hybrid`, which meant fast_3d with the penalty on
    ("tracking_setup.py", "epi_weight", 1.0),
}


@pytest.mark.parametrize("model, files", _models(), ids=lambda v: getattr(v, "__name__", ""))
def test_the_declared_defaults_are_the_ones_the_code_uses(model, files):
    keys = set(model.model_fields)
    declared = {s.name: s.default for s in field_specs(model)}
    checked = set()
    for path in files:
        for key, defaults in _code_defaults(path, keys).items():
            checked.add(key)
            wrong = [d for d in defaults if d != declared[key] and (path.name, key, d) not in NOT_DEFAULTS]
            assert not wrong, f"{path.name}: {key} defaults {wrong}, declared {declared[key]}"
    assert checked, "no default of the model was found in the code"


def test_declarations_import_no_gui_toolkit():
    code = (
        "import sys\n"
        "import openptv2.plugins.params, openptv2.plugins.loader, openptv2.tracking_setup\n"
        "for m in ('default_detection', 'existing_detection', 'bubble_detection', 'soap_bubble_detection',\n"
        "          'contour_detection',\n"
        "          'rembg_detection', 'rembg_contour_detection', 'default_correspondence', 'two_phase_tracking',\n"
        "          'default_tracking'):\n"
        "    __import__('openptv2.plugins.' + m)\n"
        "bad = sorted(n for n in sys.modules if n.split('.')[0] in ('traitsui', 'pyface', 'PySide6', 'enable', 'chaco'))\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


# --- a run refuses a bad value before it starts ------------------------------------------------------------------

def _cavity(tmp_path: Path, **sections) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    data = yaml.safe_load((CAVITY / "parameters_Run1.yaml").read_text())
    for name, values in sections.items():
        data.setdefault(name, {}).update(values)
    (work / "parameters_Run1.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return work / "parameters_Run1.yaml"


def _batch(y: Path, **kw):
    from openptv2.batch.pyptv_batch import run_batch

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        run_batch(y, 10000, 10001, **kw)


def test_a_tracking_run_with_a_bad_option_stops_naming_the_key(tmp_path):
    y = _cavity(tmp_path, track={"tracker": "two_phase", "vfc_radius": -1.0})
    with pytest.raises(Exception, match=r"parameters_Run1.yaml: track.vfc_radius: Input should be greater than 0"):
        _batch(y, mode="tracking")


def test_a_sequence_run_with_a_bad_option_stops_naming_the_key(tmp_path):
    y = _cavity(tmp_path, bubble_detection={"z_thresh": "high"}, plugins={"selected_sequence": "bubble_sequence"})
    with pytest.raises(Exception, match=r"bubble_detection.z_thresh: Input should be a valid number"):
        _batch(y, mode="sequence")


def test_the_retired_splitter_name_needs_the_splitter_on(tmp_path):
    y = _cavity(tmp_path, plugins={"selected_sequence": "splitter_sequence"})
    with pytest.raises(Exception, match="ptv.splitter is off"):
        _batch(y, mode="sequence")
