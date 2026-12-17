"""Twist 3: fitting a trajectory to the image points."""

import numpy as np
import pytest

from openptv2.vsc import benchmark as bench
from openptv2.vsc.trajfit import fit_images, fit_points, observe, truth_trajectories

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def scene():
    setup = bench.cavity_setup(step_mm=0.5, noise_px=0.1)
    path, v, a = truth_trajectories(setup, 40, 7)
    return setup, path


def _fit(setup, obs, path, huber):
    # start from the true points disturbed, as a triangulation would give them
    start = fit_points(path + np.random.default_rng(0).normal(0, 0.1, path.shape), np.ones(path.shape[:2], bool), 2)
    return fit_images(obs, start, setup.rig.cals, setup.rig.cpar, setup.noise_px, huber=huber, iterations=4)


def test_image_fit_finds_the_path_with_cameras_missing(scene):
    setup, path = scene
    obs = observe(setup, setup.rig, path, detect_prob=0.7, wrong=0.0)
    coef = _fit(setup, obs, path, 0.0)
    assert np.nanmedian(np.linalg.norm(coef[:, 0] - path[:, 3], axis=1)) < 0.05


def test_robust_fit_ignores_a_wrong_blob(scene):
    setup, path = scene
    obs = observe(setup, setup.rig, path, detect_prob=1.0, wrong=0.0)
    bad = obs.copy()
    bad[:, 3, 1] += [6.0, -5.0]
    plain = np.nanmedian(np.linalg.norm(_fit(setup, bad, path, 0.0)[:, 0] - path[:, 3], axis=1))
    robust = np.nanmedian(np.linalg.norm(_fit(setup, bad, path, 2.0)[:, 0] - path[:, 3], axis=1))
    assert robust < 0.5 * plain
