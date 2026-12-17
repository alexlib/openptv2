"""The incompressibility check (openptv2.divergence_check) on velocity fields whose divergence is known."""

import numpy as np
import pytest

from openptv2 import divergence_check as dc

pytestmark = pytest.mark.unit


def sample(field, n=200_000, noise=0.002, seed=0, tracks=4000):
    """Points of a field in a 40 mm box, as trajectory_fit.npz would hold them (velocities with noise)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-20, 20, (n, 3))
    vel = field(pos) + rng.normal(0, noise, (n, 3))
    traj = rng.integers(0, tracks, n)
    order = np.argsort(traj, kind="stable")
    return dict(traj=traj[order], frame=np.arange(n), row=np.zeros(n, int), pos=pos[order], vel=vel[order],
                flag=np.zeros(n, np.int8))


def vortex(x):
    """Divergence-free: a swirl about z plus a shear."""
    return 0.01 * np.c_[-x[:, 1] + 0.3 * np.sin(x[:, 2] / 6), x[:, 0], 0.2 * np.cos(x[:, 0] / 8)]


def test_a_divergence_free_field_shows_only_its_noise():
    r = dc.check(sample(vortex), cell=5.0, bootstrap=10)
    assert r.ratio < 0.15 and r.noise_share > 0.6


def test_a_compressible_field_is_seen():
    squeezed = lambda x: vortex(x) + 0.003 * np.c_[x[:, 0], np.zeros(len(x)), np.zeros(len(x))]  # noqa: E731
    clean, bad = dc.check(sample(vortex), cell=5.0, bootstrap=10), dc.check(sample(squeezed), cell=5.0, bootstrap=10)
    assert bad.ratio > 2 * clean.ratio


def test_the_comparison_sees_a_large_camera_error_and_says_when_it_cannot_decide():
    data = sample(vortex)
    same = dict(data, vel=data["vel"] + np.random.default_rng(1).normal(0, 1e-5, data["vel"].shape))
    r = dc.check(data, cell=5.0, other=same, bootstrap=10)
    assert abs(r.compare[1]) <= 2 * r.compare[2] + 1e-4  # no real difference: not resolved
    wrong = dict(data, vel=data["vel"] + dc.smooth_error(data["pos"], data["vel"], 0.3, 20.0, seed=4))
    r = dc.check(data, cell=5.0, other=wrong, bootstrap=10)
    assert r.compare[1] > 2 * r.compare[2]  # the field with the camera error is less incompressible
    assert r.sensitivity[0.3][0] > 2 * r.sensitivity[0.3][1]


def test_a_local_source_is_marked_for_post_filtering():
    def source(x):
        bump = np.exp(-np.sum((x - [8.0, 0.0, 0.0]) ** 2, axis=1) / 50.0)[:, None]  # a source 5 mm across
        return vortex(x) + 0.002 * bump * (x - [8.0, 0.0, 0.0])
    data = sample(source, noise=0.001)
    r = dc.check(data, cell=4.0, bootstrap=5)
    r_c = np.linalg.norm(data["pos"] - [8.0, 0.0, 0.0], axis=1)  # its divergence is largest within 5 mm
    assert r.suspect[r_c < 5].mean() > 0.5 and r.suspect[r_c > 14].mean() < 0.1


def test_fits_of_different_tracks_are_refused():
    a, b = sample(vortex, seed=0), sample(vortex, seed=1)
    with pytest.raises(ValueError, match="same tracks"):
        dc.check(a, other=b)
