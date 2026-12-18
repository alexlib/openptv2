"""bench/two_rig_selfcal.py --rescale-pitch: scaling the cameras keeps every pixel and scales the scene.

A 6 x 7 plate (dot id - 1 = 6 iy + ix) seen by the four test_cavity cameras, in air (all refractive indices 1, as on
the two-rig setup; through glass and water the scaling is not exact, the glass thickness stays): its pitch is measured
back from the pixels, and after ``scale_cameras(cals, s)`` the same pixels give a plate ``s`` times larger.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

from two_rig_selfcal import ref_pitch, scale_cameras  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def cavity():
    from openptv2.recorrespond import load_parameters

    cpar, vpar, cals, _ = load_parameters(ROOT / "test_data/test_cavity/parameters_Run1.yaml")
    cpar.mm.set_layers([1.0], [cpar.mm.d[0]])
    cpar.mm.set_n3(1.0)
    return cpar, vpar, list(cals)


def _plate_pixels(cals, cpar, pitch_mm):
    from openptv2.loco import project_pixels

    iy, ix = np.divmod(np.arange(42), 6)
    block = np.stack([(ix - 2.5) * pitch_mm, (iy - 3.0) * pitch_mm, np.full(42, 5.0)], 1)
    return np.stack([project_pixels(block, cal, cpar) for cal in cals], 1), block


def test_pitch_is_measured_from_the_pixels(cavity):
    cpar, vpar, cals = cavity
    px, _ = _plate_pixels(cals, cpar, 5.0)
    assert ref_pitch(cals, px, cpar, vpar) == pytest.approx(5.0, abs=1e-3)


def test_scaled_cameras_keep_pixels_and_scale_the_scene(cavity):
    from openptv2.loco import project_pixels

    cpar, vpar, cals = cavity
    px, block = _plate_pixels(cals, cpar, 5.0)
    before = [np.array(c.get_pos(), float) for c in cals]
    big = scale_cameras(cals, 1.2)
    for cal, new in zip(cals, big, strict=True):
        assert np.allclose(project_pixels(1.2 * block, new, cpar), project_pixels(block, cal, cpar), atol=1e-6)
        assert np.allclose(new.get_angles(), cal.get_angles())
    assert ref_pitch(big, px, cpar, vpar) == pytest.approx(6.0, abs=1e-3)
    assert all(np.array_equal(c.get_pos(), b) for c, b in zip(cals, before, strict=True)), "input cameras changed"
