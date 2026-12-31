"""Five-frame joint localization with a local linear camera model."""

import numpy as np

from .motion_stereo import jacobian, project

time = np.arange(-2.0, 3.0)
B = np.stack([np.ones(5), time, time**2 / 2], 1)
Q = np.linalg.pinv(B)


def fit(x, jac, residual, scale, relative=False):
    """x [N,5,3], jac [N,5,C,2,3], residual [N,5,C,K,2] for K candidate centers."""
    beta = Q @ x
    design = (jac[..., None, :] * B[None, :, None, None, :, None]).reshape(
        len(x), 5, -1, 2, 9
    )
    for _ in range(5):
        shift = (B @ beta - x)[:, :, None, :, None]
        e = residual - (jac @ shift)[..., 0][:, :, :, None, :]
        innovation = e - np.median(e, axis=1, keepdims=True) if relative else e
        weights = 1 / (1 + (innovation**2).sum(-1) / scale**2)
        # Sum the Cauchy losses over candidates for a camera, normalize by count.
        w = weights.mean(-1)
        rhs = (weights[..., None] * e).mean(-2)
        a = design.reshape(len(x), -1, 9)
        h = a.swapaxes(1, 2) @ (design * w[..., None, None]).reshape(a.shape)
        b = a.swapaxes(1, 2) @ rhs.reshape(len(x), -1, 1)
        beta = beta + np.linalg.solve(h + 1e-10 * np.eye(9), b).reshape(-1, 3, 3)
    return beta


def center(x, uv, cs, cp, index, scale, relative=False):
    rows = np.unique(index)
    j = jacobian(x[rows], cs, cp)
    e = uv[rows] - project(x[rows], cs, cp)[:, :, None, :]
    k = np.searchsorted(rows, index)
    return fit(x[index], j[k], e[k], scale, relative)
