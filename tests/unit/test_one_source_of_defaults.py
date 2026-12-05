"""One source of defaults, and a strict YAML.

openptv2.config.parameter_models: a key in a section's ``run_requires`` is never assumed; every
other key has exactly one default, declared there. No code may fall back to its own value.
"""

import ast
from pathlib import Path

import pytest
import yaml

from openptv2.config.parameter_manager import ParameterManager
from openptv2.config.parameter_models import (
    InvalidParameters,
    MissingParameters,
    default,
    require,
    section_models,
)
from openptv2.tracking_setup import apply_tracking_setup, resolve_tracking_setup

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "openptv2"

#: (file, key): the same name as a model key, but not that YAML key
OTHER_KEYS = {
    ("plugins/bubble_detection.py", "nnmin"),  # bubble_detection.nnmin
    ("plugins/bubble_detection.py", "nnmax"),
    ("calibration_consistency.py", "first"),  # a function's own options dict
    # the options dict of a segmentation batch task, not the targ_rec section
    ("algorithms/segmentation.py", "gvthres"),
    ("algorithms/segmentation.py", "nnmin"),
    ("algorithms/segmentation.py", "nnmax"),
    ("algorithms/segmentation.py", "nxmin"),
    ("algorithms/segmentation.py", "nxmax"),
    ("algorithms/segmentation.py", "nymin"),
    ("algorithms/segmentation.py", "nymax"),
    ("algorithms/segmentation.py", "sumg_min"),
}


def _model_keys():
    """key -> (is it required in a section, its declared defaults)."""
    keys: dict[str, tuple[bool, list]] = {}
    for model in section_models().values():
        for name, field in model.model_fields.items():
            required, defaults = keys.get(name, (False, []))
            keys[name] = (required or name in model.run_requires,
                          [*defaults, field.get_default(call_default_factory=True)])
    return keys


def _literal(node):
    try:
        return True, ast.literal_eval(node)
    except ValueError:
        return False, None


def _fallbacks(tree):
    """(line, key, fallback) for ``x.get("key", literal)`` and ``x.get("key") or literal``."""
    for n in ast.walk(tree):
        call = value = None
        if isinstance(n, ast.Call) and len(n.args) == 2:
            call, value = n, n.args[1]
        elif isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or) and isinstance(n.values[0], ast.Call) \
                and len(n.values[0].args) == 1:
            call, value = n.values[0], n.values[-1]
        if call is None or not (isinstance(call.func, ast.Attribute) and call.func.attr == "get"):
            continue
        ok_key, key = _literal(call.args[0])
        ok_value, fallback = _literal(value)
        # None, and empty containers or strings, mean "not there", not a value
        if ok_key and ok_value and isinstance(key, str) and fallback not in (None, "", [], {}):
            yield n.lineno, key, fallback


def test_no_code_has_its_own_default_for_a_yaml_key():
    keys = _model_keys()
    wrong = []
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(SRC).as_posix()
        for line, key, fallback in _fallbacks(ast.parse(path.read_text(encoding="utf-8"))):
            if key not in keys or (name, key) in OTHER_KEYS:
                continue
            required, defaults = keys[key]
            if required:
                wrong.append(f"{name}:{line}: {key} is required in the YAML, but falls back to {fallback!r}")
            elif fallback not in defaults:
                wrong.append(f"{name}:{line}: {key} falls back to {fallback!r}, declared {defaults}")
    assert not wrong, "\n".join(wrong)


def test_there_is_no_second_defaults_module():
    assert not (SRC / "config" / "parameter_defaults.py").exists()
    assert not (SRC / "gui" / "parameter_defaults.py").exists()


def test_a_required_key_is_never_assumed():
    with pytest.raises(MissingParameters, match="track.dvxmin, track.dvxmax"):
        require("track", {})
    with pytest.raises(KeyError, match="required"):
        default("track", "dvxmin")
    assert default("track", "tracker") == "two_phase"


def _write(tmp_path: Path, data: dict) -> Path:
    y = tmp_path / "parameters.yaml"
    y.write_text(yaml.safe_dump(data))
    return y


def test_a_wrong_value_stops_the_load_and_names_the_key(tmp_path):
    data = {"num_cams": 4, "ptv": {"imx": "wide"}}
    with pytest.raises(InvalidParameters, match="ptv.imx"):
        ParameterManager().from_yaml(_write(tmp_path, data))


@pytest.mark.parametrize("tracker", ["two_phase", "trackcorr", "fast_3d"])
def test_choosing_a_tracker_writes_no_hidden_engine_flags(tracker):
    track = {"tracker": tracker, "flagNewParticles": False, "track_mode": 1}
    out, _ = apply_tracking_setup(resolve_tracking_setup({"tracker": tracker}, {}), track, {})
    assert out["flagNewParticles"] is False  # the user's value, not one derived from the tracker
    assert "track_mode" not in out


def test_the_run_uses_the_add_particles_flag_of_the_yaml():
    from openptv2.pipeline.ptv import _populate_track_par

    box = dict(dvxmin=-1, dvxmax=1, dvymin=-1, dvymax=1, dvzmin=-1, dvzmax=1, angle=100, dacc=1)
    assert _populate_track_par({**box, "flagNewParticles": False}).get_add() == 0
    assert _populate_track_par(box).get_add() == 1
    del box["dacc"]
    with pytest.raises(ValueError, match="track.dacc"):
        _populate_track_par(box)


def test_two_phase_searches_the_largest_bound_of_the_box():
    from openptv2.plugins.two_phase_tracking import search_radius

    box = dict(dvxmin=-2, dvxmax=3, dvymin=-4, dvymax=1, dvzmin=-9, dvzmax=5)
    assert search_radius(box) == 9.0
    assert search_radius({**box, "v_max": 1.5}) == 1.5
    with pytest.raises(ValueError, match="track.dvzmax"):
        search_radius({k: v for k, v in box.items() if k != "dvzmax"})
