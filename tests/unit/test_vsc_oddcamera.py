"""Twist 2: the left-out camera of a four-camera match with one wrong blob."""

import numpy as np
import pytest

from openptv2.vsc import benchmark as bench
from openptv2.vsc.oddcamera import odd_camera

pytestmark = pytest.mark.unit


def test_a_wrong_blob_is_found_and_the_rest_is_kept():
    setup = bench.cavity_setup()
    points = bench.volume_points(setup, 20, seed=5)
    obs = setup.rig.project(points)
    obs = obs[np.isfinite(obs).all(axis=(1, 2))]
    points = points[np.isfinite(setup.rig.project(points)).all(axis=(1, 2))]
    obs[0, 2] += [4.0, 3.0]
    pos, cam = odd_camera(obs, setup.rig.cals, setup.rig.cpar, setup.vpar, sigma_px=0.2)
    assert cam[0] == 2 and (cam[1:] == -1).all()
    assert np.linalg.norm(pos - points, axis=1).max() < 0.02
