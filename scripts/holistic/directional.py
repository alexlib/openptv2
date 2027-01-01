"""Experimental alternatives for proposals beyond the standard motion gate."""

import numpy as np

from .motion_stereo import jacobian


def test_displacement(delta, j, limit, mode, px=0.35):
    """J in pixels/mm. Limit and delta in mm. px is a tolerance, not fitted noise."""
    info = j.swapaxes(1, 2) @ j
    norm2 = (delta**2).sum(1)
    if mode == "covariance":
        # (I + px^2/limit^2 * inv(info))^-1 via a regularized solve.
        w = np.linalg.solve(info + (px / limit) ** 2 * np.eye(3), delta[..., None])
        q = (delta * (info @ w)[..., 0]).sum(1)
        return q < limit**2
    if mode == "guard":
        # Allow more displacement only along well measured directions.
        penalty = np.linalg.solve(info + 1e-10 * np.eye(3), delta[..., None])[..., 0]
        return norm2 + (px / limit) ** 2 * (delta * penalty).sum(1) < (1.5 * limit) ** 2
    raise ValueError(mode)


def directional_gate(fit, pred, ids, cs, cp, limit, mode):
    j = jacobian(fit, cs, cp)
    j[ids < 0] = 0
    return test_displacement(fit - pred, j.reshape(len(j), -1, 3), limit, mode)


def confirm(fit, current, steps, u, uv, cs, cp, min_views):
    """Require unambiguous nearby detections one more frame outward, without claiming them."""
    from scipy.spatial import cKDTree

    from .motion_stereo import project

    accepted = np.zeros(len(fit), bool)
    for d in (-1, 1):
        if not 0 <= u + d < len(uv):
            continue
        rows = np.flatnonzero(steps == d)
        if not len(rows):
            continue
        px = project(2 * fit[rows] - current[rows], cs, cp)
        support = np.zeros(len(rows), int)
        for c, data in enumerate(uv[u + d]):
            dist, idx = cKDTree(data).query(px[:, c], k=2, distance_upper_bound=1.0)
            count = np.bincount(idx[:, 0], minlength=len(data) + 1)
            support += (
                np.isfinite(dist[:, 0])
                & ~np.isfinite(dist[:, 1])
                & (count[idx[:, 0]] == 1)
            )
        accepted[rows] = support >= min_views
    return accepted
