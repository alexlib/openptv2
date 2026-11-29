"""scripts/vfc_gate_advice.py: the deviation of a link from its neighbours' displacement."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from openptv2.storage import RunStore

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "vfc_gate_advice.py"


def _module():
    spec = importlib.util.spec_from_file_location("vfc_gate_advice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _store(tmp_path, wrong_step):
    """Two frames of a 10 x 10 x 3 grid moving by (0.1, 0, 0) mm per frame; link 0 moves by ``wrong_step`` instead."""
    grid = np.array([[x, y, z] for x in range(10) for y in range(10) for z in range(3)], float) * 2.0
    step = np.tile([0.1, 0.0, 0.0], (len(grid), 1))
    step[0] = wrong_step
    st = RunStore(tmp_path / "run.zarr", mode="w")
    n = len(grid)
    st.write_linkage(1, np.full(n, -1), np.arange(n), grid)
    st.write_linkage(2, np.arange(n), np.full(n, -1), grid + step)
    return st


def test_a_wrong_link_deviates_from_the_flow_of_its_neighbours(tmp_path):
    mod = _module()
    st = _store(tmp_path, wrong_step=[0.1, 0.6, 0.0])
    steps, devs = mod.deviations(st, [1], radius=5.0)
    assert len(steps) == 300 and len(devs) == 300           # every point has at least 3 neighbours within 5 mm
    assert devs.max() == pytest.approx(0.6)                 # the wrong link: 0.6 mm per frame off the 0.0 of the flow
    assert np.median(devs) == pytest.approx(0.0, abs=1e-9)   # a uniform flow: the others agree with their neighbours
    assert np.median(steps) == pytest.approx(0.1)


def test_a_uniform_flow_gives_no_deviation(tmp_path):
    mod = _module()
    st = _store(tmp_path, wrong_step=[0.1, 0.0, 0.0])
    _, devs = mod.deviations(st, [1], radius=5.0)
    assert devs.max() == pytest.approx(0.0, abs=1e-9)


def test_the_script_prints_a_gate(tmp_path, capsys):
    mod = _module()
    _store(tmp_path, wrong_step=[0.1, 0.6, 0.0])
    mod.main([str(tmp_path), "--first", "1", "--last", "2", "--radius", "5"])
    out = capsys.readouterr().out
    assert "median step 0.100" in out and "suggested start: vfc_gate" in out
