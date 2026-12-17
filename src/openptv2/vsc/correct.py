"""Correct the cameras from particle observations: :func:`correct` (jointly when there are known points, else with
the particle points held fixed).

With a calibration block (``anchors``) all cameras and all particle positions are fitted together
(:func:`correct_jointly`): the block says where the volume is, so the fit may move it back there. Holding the points
fixed then hardly repairs the 3D error: a camera drift of 1 px left 249 um of 276 um, the joint fit 43 um
(docs/plans/archive/2026-12-08-twist4-results.md).

Without known points the particles cannot say where the volume is, and :func:`correct_with_fixed_points` is used:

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


#: the calibration block's share of each camera's weight in a joint fit. 5 % ties the volume to the block and still
#: lets the cameras agree with the particles; 1-50 % give nearly the same 3D error (docs/vsc-applicability.md).
ANCHOR_SHARE = 0.05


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


def correct_jointly(
    cals: list, cpar: Any, vpar: Any, observed: np.ndarray, *, anchors: list, free: tuple = DEFAULT_FREE,
    anchor_share: float = ANCHOR_SHARE, max_points: int = 3000, iterations: int = 20, f_scale: float = 0.5,
    inlier_px: float = 1.5, prior_px: float = 100.0, seed: int = 0,
) -> Correction:
    """All cameras and all particle positions fitted together to the blobs ``observed`` (N, n_cams, 2), with the points
    of known position ``anchors`` (per camera ``(xyz, pixels)``) tying them to the world: a bundle adjustment.

    Gauss-Newton with damping; the particle positions are eliminated from the equations (Schur complement), so the cost
    grows only linearly with their number. Residuals are robust (soft L1 with ``f_scale`` px). ``anchor_share`` as in
    :func:`correct_with_fixed_points`. A weak prior (a change that moves the pixels by ``prior_px``) holds the
    directions that neither blobs nor anchors see."""
    if not 0.0 < anchor_share < 1.0:
        raise ValueError("the block's share must lie between 0 and 1: with none of its weight the particles cannot say "
                         "where the volume is, and it floats away (use no anchors instead)")
    cals = [copy.deepcopy(c) for c in cals]
    observed = np.asarray(observed, float)
    if len(observed) > max_points:
        observed = observed[np.random.default_rng(seed).permutation(len(observed))[:max_points]]
    if np.isnan(observed).any():  # some cameras do not see some points: triangulate from those that do
        from openptv2.vsc.dumbbell import triangulate

        points = triangulate(observed, cals, cpar, vpar)
    else:
        points = _triangulate(observed, cals, cpar, vpar)
    miss = np.sqrt(np.nanmean(np.sum((_project(points, cals, cpar) - observed) ** 2, axis=2), axis=1))
    keep = np.isfinite(miss) & (miss <= max(inlier_px, 3 * np.nanmedian(miss)))
    observed, points = observed[keep], points[keep]
    n, n_cams, n_free = len(observed), len(cals), len(free)
    known = [(np.asarray(a, float), np.asarray(b, float)) for a, b in anchors]
    weight = [anchor_share / max(1.0 - anchor_share, 1e-9) * n / max(len(a), 1) for a, _ in known]
    steps = np.array([_PARAMS[name][2] for name in free], float)
    start = np.array([[float(_PARAMS[name][0](c)) for name in free] for c in cals])

    def camera(c: int, x: np.ndarray) -> Any:
        cal = copy.deepcopy(cals[c])
        for name, value in zip(free, start[c] + x * steps, strict=True):
            _PARAMS[name][1](cal, float(value))
        cal.invalidate_mmlut()
        return cal

    def pixels(cal: Any, xyz: np.ndarray) -> np.ndarray:
        return np.asarray(_project(xyz, [cal], cpar)[:, 0], float)

    def rho(r: np.ndarray) -> tuple:
        """Soft-L1 cost and weight of the residual vectors ``r`` (M, 2)."""
        z = np.sum(r**2, axis=1) / f_scale**2
        return 2 * f_scale**2 * (np.sqrt(1 + z) - 1), 1 / np.sqrt(1 + z)

    prior = np.zeros(n_cams * n_free)

    def cost(x: np.ndarray, xyz: np.ndarray) -> float:
        total = float(np.sum(prior * x.ravel() ** 2))
        for c in range(n_cams):
            cal = camera(c, x[c])
            total += float(np.sum(rho(np.nan_to_num(observed[:, c] - pixels(cal, xyz), nan=50.0))[0]))
            if len(known[c][0]):
                total += weight[c] * float(np.sum(rho(np.nan_to_num(known[c][1] - pixels(cal, known[c][0]), nan=50.0))[0]))
        return total

    x = np.zeros((n_cams, n_free))
    damping, current, history = 1e-4, None, []
    for iteration in range(iterations):
        h_cc = np.zeros((n_cams * n_free, n_cams * n_free))
        g_c = np.zeros(n_cams * n_free)
        h_cx = np.zeros((n, n_cams * n_free, 3))
        h_xx = np.zeros((n, 3, 3))
        g_x = np.zeros((n, 3))
        squares = []
        for c in range(n_cams):
            at = slice(c * n_free, (c + 1) * n_free)
            cal = camera(c, x[c])
            shifted = [camera(c, x[c] + e) for e in np.eye(n_free)]
            for block, (xyz, px, factor) in enumerate(((points, observed[:, c], 1.0), (*known[c], weight[c]))):
                if not len(xyz):
                    continue
                base = pixels(cal, xyz)
                r = np.nan_to_num(px - base)
                w = factor * rho(r)[1] * np.isfinite(px - base).all(axis=1)
                jc = np.nan_to_num(np.stack([pixels(s, xyz) - base for s in shifted], axis=2))  # per scaled step
                h_cc[at, at] += np.einsum("m,mdp,mdq->pq", w, jc, jc)
                g_c[at] += np.einsum("m,mdp,md->p", w, jc, r)
                if block == 0:
                    squares.append(np.sum(r**2, axis=1))
                    jx = np.nan_to_num(np.stack([(pixels(cal, xyz + d) - base) / 0.01 for d in np.eye(3) * 0.01], axis=2))
                    h_xx += np.einsum("m,mdi,mdj->mij", w, jx, jx)
                    g_x += np.einsum("m,mdi,md->mi", w, jx, r)
                    h_cx[:, at] += np.einsum("m,mdp,mdi->mpi", w, jc, jx)
        history.append(float(np.sqrt(np.median(np.mean(np.stack(squares), axis=0)))))
        if iteration == 0:
            prior = np.diag(h_cc) / max(n, 1) / prior_px**2
        h_xx += 1e-6 * np.eye(3)
        inverse = np.linalg.inv(h_xx)
        gain = h_cx @ inverse  # (n, C p, 3)
        s_mat = h_cc + np.diag(prior) - np.einsum("mpi,mqi->pq", gain, h_cx, optimize=True)
        rhs = g_c - prior * x.ravel() - np.einsum("mpi,mi->p", gain, g_x)
        current = cost(x, points) if current is None else current
        for _ in range(8):
            dc = np.linalg.solve(s_mat + damping * np.diag(np.abs(np.diag(s_mat)) + 1e-9), rhs)
            dx = np.einsum("mij,mj->mi", inverse, g_x - np.einsum("mpi,p->mi", h_cx, dc))
            trial_x, trial_points = x + dc.reshape(n_cams, n_free), points + dx
            trial = cost(trial_x, trial_points)
            if trial < current:
                break
            damping *= 10
        else:
            break
        improvement = (current - trial) / max(current, 1e-12)
        x, points, current, damping = trial_x, trial_points, trial, max(damping / 10, 1e-7)
        if improvement < 1e-4:
            break
    return Correction([camera(c, x[c]) for c in range(n_cams)], history, n)


def correct(cals: list, cpar: Any, vpar: Any, observed: np.ndarray, *, free: tuple = DEFAULT_FREE,
            anchors: list | None = None, anchor_share: float = ANCHOR_SHARE, max_points: int = 6000) -> Correction:
    """The correction to use: :func:`correct_jointly` when there are known points, else
    :func:`correct_with_fixed_points`."""
    if anchors is not None and any(len(a[0]) for a in anchors):
        return correct_jointly(cals, cpar, vpar, observed, anchors=anchors, free=free, anchor_share=anchor_share,
                               max_points=min(max_points, 3000))
    return correct_with_fixed_points(cals, cpar, vpar, observed, free=free, max_points=max_points)
