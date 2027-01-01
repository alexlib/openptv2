"""Fit local paths to compact target observations with directional information."""

import numpy as np

from .motion_stereo import jacobian, project


def observations(paths, targets, cs, cp):
    flat = paths.reshape(-1, 3)
    p = project(flat, cs, cp).reshape(targets.shape)
    j = jacobian(flat, cs, cp).reshape((*targets.shape, 3))
    valid = np.isfinite(targets).all(-1)
    j[~valid] = 0
    return j, np.where(valid[..., None], targets - p, 0.0), valid


def design(degree):
    t = np.arange(-4, 5) / 4
    return np.stack([t**i for i in range(degree + 1)], 1)


def fit(paths, j, res, valid, floor, mode="ray", degree=2, iterations=5):
    """Linearize projections at measured positions. Coordinates in mm, residuals in px."""
    if floor <= 0 or degree not in (1, 2, 3) or iterations < 0:
        raise ValueError("Invalid fit settings")
    d = design(degree)
    center = paths[:, 4:5]
    a = (j[..., None, :] * d[None, :, None, None, :, None]).reshape(
        len(paths), -1, d.shape[1] * 3
    )
    y = (j @ (paths - center)[:, :, None, :, None])[..., 0]
    fast = mode == "fast"
    if fast:
        mode = "bounded"
    if mode in ("offset", "bounded"):
        evidence = np.clip(res, -2 * floor, 2 * floor) if mode == "bounded" else res
        bias = evidence.sum(axis=1, keepdims=True) / (
            2 + valid.sum(axis=1, keepdims=True)[..., None]
        )
        res = res - bias * valid[..., None]
        mode = "ray"
    if mode == "ray":
        y = y + res
    elif mode not in ("geometry", "residual"):
        raise ValueError(mode)
    scale = np.maximum(
        floor, np.sqrt((res**2).sum((2, 3)) / np.maximum(1, 2 * valid.sum(2) - 3))
    )
    weight = valid.astype(float)
    if mode == "residual":
        weight = weight / scale[:, :, None] ** 2
    if fast:
        weight = valid / (1 + (res**2).sum(-1) / (2 * floor) ** 2)
    for k in range(iterations + 1 if mode == "ray" else 1):
        at = a.transpose(0, 2, 1) * np.repeat(
            weight.reshape(len(paths), 1, -1), 2, axis=2
        )
        coef = np.linalg.solve(at @ a, at @ y.reshape(len(paths), -1, 1))
        if mode == "ray" and k < iterations:
            error = np.linalg.norm((a @ coef).reshape(y.shape) - y, axis=-1)
            if fast:
                weight = valid / (1 + (error / (1.5 * floor)) ** 2)
                continue
            s = np.maximum(
                floor, np.nanmedian(np.where(valid, error, np.nan), axis=(1, 2))
            )
            weight = valid / (1 + (error / (1.5 * s[:, None, None])) ** 2)
    coef = coef.reshape(len(paths), -1, 3)
    acc = (
        np.repeat(coef[:, 2:3] / 8, 3, axis=1)
        if degree >= 2
        else np.zeros((len(paths), 3, 3))
    )
    if degree == 3:
        acc += 6 * np.arange(-1, 2)[None, :, None] * coef[:, 3:4] / 64
    return center + d @ coef, acc


def uncertainty(j, res, valid, floor):
    """Local isotropic pixel-noise model. Return covariance in mm²."""
    info = np.einsum("ntcij,ntcik->ntjk", j, j)
    variance = np.maximum(
        floor**2, (res**2).sum((2, 3)) / np.maximum(1, 2 * valid.sum(2) - 3)
    )
    return np.linalg.inv(info) * variance[..., None, None]


def adaptive_fit(paths, j, res, valid, floor, mode="bounded"):
    """Shrink the cubic correction when the camera displacements are small."""
    iterations = 2 if mode == "fast" else 5
    base, acc0 = fit(paths, j, res, valid, floor, mode, 2, iterations)
    full, acc1 = fit(paths, j, res, valid, floor, mode, 3, iterations)
    move = (j @ (full - base)[:, :, None, :, None])[..., 0]
    power = (move**2).sum((1, 2, 3))
    w = (power / (power + 6 * floor**2))[:, None, None]
    return base + w * (full - base), acc0 + w * (acc1 - acc0)
