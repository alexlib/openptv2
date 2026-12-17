"""Tests for the shared bundle-adjustment core (openptv2.bundle).

The property that matters (see docs/plans/archive/2026-12-11-unified-bundle-adjustment.md):
a sparsity pattern must never miss a true Jacobian dependency — missing
entries silently corrupt gradients while the solver still "converges".
"""

import numpy as np
import pytest

from openptv2.bundle import observation_sparsity, run_bundle

pytestmark = pytest.mark.unit


def test_observation_sparsity_hand_pattern():
    # cam 1 is held: no camera columns. pt=-1: no point columns (gauge frame).
    pattern = observation_sparsity(
        obs_cam=[0, 1, 0],
        obs_pt=[0, 0, -1],
        cam_cols=[list(range(6)), []],
        pt_offset=12,
        extra_rows=[[0], [12, 13]],
        n_params=18,
    )
    dense = np.asarray(pattern.todense()) != 0
    expected = np.zeros((8, 18), bool)
    expected[0:2, [0, 1, 2, 3, 4, 5, 12, 13, 14]] = True
    expected[2:4, [12, 13, 14]] = True
    expected[4:6, [0, 1, 2, 3, 4, 5]] = True
    expected[6, 0] = True
    expected[7, [12, 13]] = True
    assert dense.shape == (8, 18)
    np.testing.assert_array_equal(dense, expected)


def test_observation_sparsity_covers_numeric_jacobian():
    rng = np.random.default_rng(3)
    n_cams, n_pts = 3, 6
    cam_cols = [list(range(c * 6, c * 6 + 6)) for c in range(n_cams)]  # cam 2 held below
    cam_cols[2] = []
    pt_offset = 18
    obs = [(0, 0), (1, 0), (2, 1), (0, 2), (1, 3), (2, 3), (0, 4), (1, 5), (2, 5), (0, 5)]
    obs_cam = np.array([o[0] for o in obs])
    obs_pt = np.array([o[1] for o in obs])
    x0 = rng.normal(size=pt_offset + 3 * n_pts)

    def resid(x):
        out = []
        for c, p in obs:
            cam = x[c * 6:(c + 1) * 6] if cam_cols[c] else np.zeros(6)
            pt = x[pt_offset + 3 * p: pt_offset + 3 * p + 3]
            d = pt + cam[:3]
            out.append(np.sin(d[0] + cam[3]) + d[1] * cam[4] + 0.01 * d[2] ** 2 + cam[5])
            out.append(np.cos(d[1] - cam[3]) + pt[2] * cam[4] - d[0] * cam[5])
        out.append(x[0] - 1.0)  # one extra prior-like row on column 0
        return np.array(out)

    pattern = observation_sparsity(
        obs_cam, obs_pt, cam_cols,
        pt_offset=pt_offset, extra_rows=[[0]], n_params=len(x0),
    )
    # numeric support by central differences
    jac = np.zeros((len(resid(x0)), len(x0)))
    for j in range(len(x0)):
        h = 1e-6 * (abs(x0[j]) + 1.0)
        xp = x0.copy()
        xp[j] += h
        xm = x0.copy()
        xm[j] -= h
        jac[:, j] = (resid(xp) - resid(xm)) / (2 * h)
    numeric = np.abs(jac) > 1e-7
    dense = np.asarray(pattern.todense()) != 0
    assert dense.shape == numeric.shape
    # no missing dependencies (the dangerous direction for gradients)
    assert not np.any(numeric & ~dense)
    # and this construction is exact: no structural extras either
    held_cols = set(range(12, 18))
    assert not np.any(dense[:, list(held_cols)] & numeric[:, list(held_cols)])


def test_observation_sparsity_interleaved_extra_rows():
    # extra row (length-like) inserted before observation 2, one appended at end
    pattern = observation_sparsity(
        obs_cam=[0, 0, 0],
        obs_pt=[0, 1, 2],
        cam_cols=[[0, 1, 2]],
        pt_offset=3,
        extra_rows=[(2, [3, 4, 5, 6, 7, 8]), [0]],
        n_params=12,
    )
    dense = np.asarray(pattern.todense()) != 0
    expected = np.zeros((8, 12), bool)
    expected[0:2, [0, 1, 2, 3, 4, 5]] = True       # obs 0 (pt 0)
    expected[2:4, [0, 1, 2, 6, 7, 8]] = True       # obs 1 (pt 1)
    expected[4, [3, 4, 5, 6, 7, 8]] = True         # interleaved extra before obs 2
    expected[5:7, [0, 1, 2, 9, 10, 11]] = True     # obs 2 (pt 2)
    expected[7, 0] = True                          # appended extra
    np.testing.assert_array_equal(dense, expected)


def test_run_bundle_recovers_toy_solution_and_catches_errors():
    target = np.array([1.5, -2.0, 0.25])

    def resid(x):
        return np.array([x[0] ** 2 - target[0] ** 2, x[1] - target[1], x[2] * 3 - target[2] * 3])

    sol = run_bundle(resid, np.array([1.0, 0.0, 0.0]), catch_errors=False)
    np.testing.assert_allclose(np.abs(sol.x[:1]), [1.5], atol=1e-6)
    np.testing.assert_allclose(sol.x[1:], target[1:], atol=1e-6)

    def boom(x):
        raise ValueError("nope")

    assert run_bundle(boom, np.zeros(3), catch_errors=True) is None
    with pytest.raises(ValueError):
        run_bundle(boom, np.zeros(3), catch_errors=False)
