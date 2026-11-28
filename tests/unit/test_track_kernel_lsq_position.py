"""The tracker's own 3D position (``_point_position_out``) must agree with
``point_position_batch(method="lsq")``, the method the matching step uses, and keep
the pairwise-miss distance that the ray-convergence gates are written for."""

from pathlib import Path

import numpy as np
import pytest

from openptv2.algorithms.orientation import point_position_batch
from openptv2.algorithms.track_kernels import pack_cal_array
from openptv2.algorithms.track_kernels_position import _point_position_out
from openptv2.loco import pixels_to_flat, project_pixels
from openptv2.recorrespond import load_parameters

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity" / "parameters_Run1.yaml"
UNUSED = -1e10

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def rig():
    cpar, _vpar, cals, _p = load_parameters(CAVITY)
    cal_arr = np.ascontiguousarray([pack_cal_array(c, cpar.mm) for c in cals], dtype=np.float64)
    return cpar, cals, cal_arr


def _flat_targets(rig, n=200, noise_px=0.3, seed=0):
    cpar, cals, _ = rig
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-15, -15, -15], [15, 15, 15], (n, 3))
    flat = np.empty((n, len(cals), 2))
    for c, cal in enumerate(cals):
        px = project_pixels(pts, cal, cpar) + rng.normal(0, noise_px, (n, 2))
        flat[:, c] = pixels_to_flat(px, cal, cpar)
    return flat


@pytest.mark.parametrize("cams", [(0, 1, 2, 3), (0, 1, 2), (1, 2, 3), (0, 2)])
def test_inlined_position_matches_lsq(rig, cams):
    cpar, cals, cal_arr = rig
    flat = _flat_targets(rig)
    keep = np.full(len(cals), False)
    keep[list(cams)] = True
    flat[:, ~keep] = UNUSED
    ref_pos, ref_dist = point_position_batch(flat, len(cals), cpar.mm, cals, "lsq")
    out = np.zeros(3)
    scratch = np.zeros(6)
    for i in range(len(flat)):
        d = _point_position_out(np.ascontiguousarray(flat[i]), len(cals), cal_arr, out, scratch)
        np.testing.assert_allclose(out, ref_pos[i], atol=1e-6)
        assert d == pytest.approx(ref_dist[i], rel=1e-9, abs=1e-9)


def test_inlined_position_two_cameras_equals_pairs(rig):
    cpar, cals, cal_arr = rig
    flat = _flat_targets(rig, n=20)
    flat[:, 2:] = UNUSED
    ref_pos, _ = point_position_batch(flat, len(cals), cpar.mm, cals, "pairs")
    out = np.zeros(3)
    scratch = np.zeros(6)
    for i in range(len(flat)):
        _point_position_out(np.ascontiguousarray(flat[i]), len(cals), cal_arr, out, scratch)
        np.testing.assert_allclose(out, ref_pos[i], atol=1e-6)
