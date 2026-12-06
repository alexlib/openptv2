"""Correct the cameras from particle observations without moving the volume (correction A of the plan).

The 3D positions are held fixed while each camera is fitted to its own observations of them, then
triangulated again with the new cameras, and so on (Wieneke 2008; MyPTV ``calibrate_with_particles``
and OpenLPT do the same with fixed points). With the points held fixed, a change of the cameras that
would move or deform the whole volume (the changes the disparity cannot see, see ``vsc.frame``) has
nothing to gain, so the volume stays where the starting calibration put it. The 3D accuracy is then
the starting calibration's: this corrects consistency, not the frame.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from openptv2.vsc.frame import _PARAMS, MODELS, _project, _triangulate

DEFAULT_FREE = MODELS["exterior + interior + lens (openptv2 selfcal)"]


@dataclass
class Correction:
    cals: list
    rounds: list = field(default_factory=list)  # per round: RMS reprojection residual of the points used [px]
    n_points: int = 0


def _camera_fit(cal: Any, cpar: Any, points: np.ndarray, observed: np.ndarray, free: tuple, loss: str,
                weights: np.ndarray | None = None) -> Any:
    """One camera fitted to fixed 3D points: its ``free`` parameters, robust loss, no priors. ``weights``:
    a weight per point (the residual of a point is scaled by its square root)."""
    root_w = np.ones(len(points)) if weights is None else np.sqrt(np.asarray(weights, float))
    trial = copy.deepcopy(cal)
    getters = [_PARAMS[n][0] for n in free]
    setters = [_PARAMS[n][1] for n in free]
    scale = np.array([_PARAMS[n][2] for n in free]) * 100.0
    start = np.array([g(trial) for g in getters], float)

    def apply(x: np.ndarray) -> None:
        for s, v in zip(setters, start + x * scale):
            s(trial, float(v))
        trial.invalidate_mmlut()

    def residual(x: np.ndarray) -> np.ndarray:
        apply(x)
        r = (_project(points, [trial], cpar)[:, 0] - observed) * root_w[:, None]
        return np.asarray(np.nan_to_num(r.ravel(), nan=50.0))

    sol = least_squares(residual, np.zeros(len(free)), loss=loss, f_scale=0.5, max_nfev=200, x_scale=1.0)
    apply(sol.x)
    return trial


def _with_anchors(points: np.ndarray, observed: np.ndarray, anchors: list | None, cam: int,
                  share: float) -> tuple:
    """(points, observed, weights) of one camera with its anchors appended; every particle weighs 1."""
    if not anchors or len(anchors[cam][0]) == 0:
        return points, observed, None
    xyz, px = (np.asarray(a, float) for a in anchors[cam])
    each = share / max(1.0 - share, 1e-9) * len(points) / len(xyz)
    return (np.concatenate([points, xyz]), np.concatenate([observed, px]),
            np.concatenate([np.ones(len(points)), np.full(len(xyz), each)]))


def fit_to_anchors(cals: list, cpar: Any, anchors: list, *, free: tuple = DEFAULT_FREE, loss: str = "soft_l1") -> list:
    """Each camera fitted to its known points alone (a calibration from the target, for comparison)."""
    return [_camera_fit(cals[c], cpar, np.asarray(anchors[c][0], float), np.asarray(anchors[c][1], float), free, loss)
            for c in range(len(cals))]


def correct_with_fixed_points(
    cals: list, cpar: Any, vpar: Any, observed: np.ndarray, *, free: tuple = DEFAULT_FREE, rounds: int = 4,
    loss: str = "soft_l1", max_points: int = 6000, inlier_px: float = 1.5, seed: int = 0,
    anchors: list | None = None, anchor_share: float = 0.5,
) -> Correction:
    """``observed``: (N, n_cams, 2) pixels of points seen by every camera (matched with ``cals``).
    Each round: triangulate with the current cameras, keep the points whose cameras agree, fit every
    camera alone to those fixed points.

    ``anchors``: per camera ``(xyz, pixels)`` of points whose 3D position is *known* (a calibration
    target) and their detected pixels, fitted together with the particles and never triangulated:
    they keep the cameras tied to the physical frame where the target is. ``anchor_share`` is the
    share of each camera's total weight the anchors carry (0.5: as much as all the particles)."""
    cals = [copy.deepcopy(c) for c in cals]
    observed = np.asarray(observed, float)
    if len(observed) > max_points:
        observed = observed[np.random.default_rng(seed).permutation(len(observed))[:max_points]]
    history = []
    used = 0
    for _ in range(rounds):
        points = _triangulate(observed, cals, cpar, vpar)
        residual = np.sqrt(np.mean(np.sum((_project(points, cals, cpar) - observed) ** 2, axis=2), axis=1))
        keep = np.isfinite(residual) & (residual <= max(inlier_px, 3 * np.nanmedian(residual)))
        history.append(float(np.sqrt(np.mean(residual[keep] ** 2))))
        used = int(keep.sum())
        fitted = []
        for c in range(len(cals)):
            pts, obs, weights = _with_anchors(points[keep], observed[keep, c], anchors, c, anchor_share)
            fitted.append(_camera_fit(cals[c], cpar, pts, obs, free, loss, weights))
        cals = fitted
    points = _triangulate(observed, cals, cpar, vpar)
    residual = np.sqrt(np.mean(np.sum((_project(points, cals, cpar) - observed) ** 2, axis=2), axis=1))
    history.append(float(np.sqrt(np.nanmean(np.where(residual <= inlier_px, residual, np.nan) ** 2))))
    return Correction(cals, history, used)
