"""Twist 4: the ray-space correction field."""

import numpy as np
import pytest

from openptv2.vsc import benchmark as bench
from openptv2.vsc.rayfield import RayField, block, fit_ray_field

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def scene():
    setup = bench.cavity_setup()
    points = bench.volume_points(setup, 600, seed=4)
    obs = setup.rig.project(points)
    ok = np.isfinite(obs).all(axis=(1, 2))
    return setup, points[ok], obs[ok]


def _error(field, points, obs):
    return float(np.sqrt(np.mean(np.sum((field.triangulate(obs) - points) ** 2, axis=1))))


def test_without_a_correction_it_is_the_camera_model(scene):
    setup, points, obs = scene
    plain = RayField(setup.rig.cals, setup.rig.cpar, 0, np.zeros((len(setup.rig.cals), 4, 1)))
    assert _error(plain, points, obs) < 0.01


def test_a_camera_drift_is_removed_with_the_help_of_known_points(scene):
    setup, points, obs = scene
    wrong = bench._drifted(setup.rig.cals, 2.0, seed=3)
    anchors = block(setup, setup.rig, [-30, 0, 30], noise_px=0.0)
    plain = RayField(wrong, setup.rig.cpar, 0, np.zeros((len(wrong), 4, 1)))
    field = fit_ray_field(wrong, setup.rig.cpar, obs, anchors, degree=1)
    assert _error(field, points, obs) < 0.2 * _error(plain, points, obs)
