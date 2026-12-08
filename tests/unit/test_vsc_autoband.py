"""Twist 5: the epipolar band measured from the matches."""

import numpy as np
import pytest

from openptv2.vsc import benchmark as bench
from openptv2.vsc.autoband import band_from, epipolar_distances

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def scene():
    setup = bench.cavity_setup()
    points = bench.volume_points(setup, 300, seed=2)
    quads = setup.rig.project(points)
    return setup, quads[np.isfinite(quads).all(axis=(1, 2))]


def test_exact_matches_lie_on_their_epipolar_lines(scene):
    setup, quads = scene
    d = epipolar_distances(quads, setup.rig.cals, setup.rig.cpar, setup.vpar)
    assert d.shape == (len(quads), 6) and np.median(d) < 0.1


def test_the_band_grows_with_the_noise(scene):
    setup, quads = scene
    rng = np.random.default_rng(0)
    small, large = (band_from(quads + rng.normal(0, s, quads.shape), setup.rig.cals, setup.rig.cpar, setup.vpar)
                    for s in (0.1, 0.3))
    assert 0.2 < small < large and 2.0 < large / small < 3.5
