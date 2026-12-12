"""Positions, velocities and accelerations of the linked trajectories, fitted to the blob centres of all cameras.

Run after tracking. For every linked point, a polynomial in time (a cubic by default) over ``--length`` frames around
it is fitted to the blob centres in all cameras, not to the triangulated positions: a frame seen by three or two
cameras counts for what those cameras constrain, and a blob far from the curve (wrong or badly centred) counts less
(Huber, 2 sigma, with sigma measured from the recording). With the same cameras in every frame and no wrong blobs this
is the usual fit to the 3D points. Blobs much larger than usual (often two particles merged) are given the weight of
their own measured error: on wp2 blobs of 12 pixels or more are 0.36-0.40 px off, those of 5-8 pixels 0.19 px.

Written to ``--out`` (the run store is only read): ``trajectory_fit.npz`` and ``trajectory_fit.md``. Per point: the
trajectory, frame and row it came from; position [mm], velocity [mm/frame], acceleration [mm/frame^2]; their standard
errors from the centroid error, with how fast it fades along a track measured from the recording (on wp1/wp2 a blob's
error is still 62 % the same after 4 frames and 32 % after 64; what does not fade stays in the positions, what fades
slowly reaches the velocities and accelerations); **not** included: the calibration error that all cameras agree on;
and neighbouring points share frames, so their errors are not independent); the cameras that saw the point; the window's
residual [px]; and flags:

* ``END``: the window could not be centred on the point (first or last frames); larger errors;
* ``SHORT``: no fit (track shorter than ``order + 2`` frames, or too few blobs): the stored position, no velocity;
* ``POOR``: many of the window's blobs are far from the curve compared with the rest of the recording (a wrong link,
  or motion the polynomial cannot follow). A jump to a neighbour closer than a few centroid noises is not seen;
* ``STILL``: the whole track does not move sideways (median sideways speed under ``STILL_FACTOR`` times its standard
  error, over ``STILL_FRAMES`` frames or more): a particle stuck on a wall, or a fixed bright spot. Kept, only flagged:
  a very slow fluid particle near a wall looks the same, so the choice to drop them is the user's.

If the polynomial does not follow the motion in general (window too long for the flow), the report says so, from two
tests: the blobs are further from the curves than from single-frame positions, or the accelerations of a sample change
with the window length by more than the noise explains.

    uv run python -m openptv2.trajectory_fit <parameters.yaml> --out <folder> [--length 9] [--order 3] [--cameras <folder>]

``--cameras``: fit the same linked tracks with other camera files (e.g. the output of ``vsc.run``), to compare camera
sets point by point (``divergence_check --compare``) without matching and tracking again.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.loco import project_pixels

END, SHORT, POOR, STILL = 1, 2, 4, 8
HUBER = 2.0  # residuals beyond HUBER * sigma count linearly
POOR_FACTOR = 2.0  # a window whose 75th-percentile blob distance is this many times the recording's is flagged
#: a track of STILL_FRAMES or more whose median sideways speed is under STILL_FACTOR times the recording's median
#: sideways velocity standard error is flagged STILL. On wp1/wp2 the sideways speeds of 20+ frame tracks have a peak
#: at 2-4 um/frame and a gap at 6-8 before the flow (standard error 5.6, limit 7.8); the still ones sit by the pipe.
STILL_FACTOR = 1.4
STILL_FRAMES = 15
MOVING_PX = 0.5  # blobs moving at least this much per frame estimate the centroid error (stuck ones excluded)
#: the window fit's noise over the single-frame fit's noise; 1 when the polynomial follows the motion
MODEL_RATIO_LIMIT = 1.25
#: how much the accelerations change with a window two frames shorter, over what noise explains; 1 without bias
WINDOW_CHANGE_LIMIT = 1.4
#: blob size classes [pixels] whose centroid error is measured separately and used as the blob's weight
SIZE_BINS = (0, 3, 5, 8, 12, 20, np.inf)
_RAYLEIGH = 1.1774  # median length of a 2D Gaussian residual with unit sigma per axis
_BATCH = 50_000


@dataclass
class Tracks:
    """All linked points, ordered by trajectory then frame."""

    traj: np.ndarray  # (N,) trajectory number
    frame: np.ndarray  # (N,)
    row: np.ndarray  # (N,) row in the linkage and correspondences of that frame
    pos: np.ndarray  # (N, 3) stored position [mm]
    obs: np.ndarray  # (N, C, 2) blob centres [px], NaN where a camera has none
    size: np.ndarray | None = None  # (N, C) blob sizes [pixels], NaN where a camera has none; None: unknown


@dataclass
class Fit:
    pos: np.ndarray  # (N, 3) mm
    vel: np.ndarray  # mm / frame
    acc: np.ndarray  # mm / frame^2
    sigma_pos: np.ndarray  # (N, 3) standard errors from the centroid noise
    sigma_vel: np.ndarray
    sigma_acc: np.ndarray
    cameras: np.ndarray  # (N,) cameras with a blob at this point
    residual_px: np.ndarray  # (N,) median blob-to-curve distance of the window
    flag: np.ndarray  # (N,) bits END, SHORT, POOR, STILL
    noise_px: float  # centroid noise per axis used for the weights and errors
    model_ratio: float  # window noise / single-frame noise
    window_change: float = float("nan")  # change of the accelerations with the window, over what noise explains
    persists: float = 0.0  # share of the centroid error that is the same in the next frame
    correlation: np.ndarray | None = None  # the same after 0, 1, 2, ... frames
    size_factor: dict | None = None  # blob size class -> its centroid error over the typical one

    def warnings(self) -> list:
        out = []
        if self.model_ratio > MODEL_RATIO_LIMIT:
            out.append(f"The polynomial does not follow the motion over this window: the blobs are {self.model_ratio:.2f} times "
                       "further from the track's curve than from single-frame positions. Use a shorter --length (or a higher "
                       "--order); do not use these velocities and accelerations as they are.")
        if self.window_change > WINDOW_CHANGE_LIMIT:
            out.append(f"The accelerations depend on the window length: two frames shorter, they change {self.window_change:.1f} "
                       "times as much as the noise explains. The accelerations are biased (the window smooths the motion): "
                       "try a shorter --length and compare.")
        return out


def read_tracks(store: Any, frames: list, n_cams: int, name: str = "ptv_is") -> Tracks:
    """The linked trajectories of ``frames``, with the blob of every camera. Raises ValueError when the linkage and the
    correspondences of a frame do not have the same rows (the blobs of a point are then unknown)."""
    traj, frame, row, pos, obs, size = [], [], [], [], [], []
    before: tuple = (None, None, None)  # (frame, next-links, trajectory numbers) of the previous frame
    count = 0
    for f in frames:
        prev, nxt, xyz = (np.asarray(a) for a in store.read_linkage(f, name))
        _, ids = store.read_correspondences(f)
        if len(ids) != len(xyz):
            raise ValueError(f"frame {f}: {len(xyz)} linked points but {len(ids)} correspondences; run correspondences "
                             "and tracking again with the same settings")
        number = np.full(len(xyz), -1)
        if before[0] == f - 1 and len(before[2]):
            j = prev.astype(int)
            linked = (j >= 0) & (j < len(before[2]))
            linked[linked] = before[1][j[linked]] == np.flatnonzero(linked)
            number[linked] = before[2][j[linked]]
        new = number < 0
        number[new] = np.arange(count, count + int(new.sum()))
        count += int(new.sum())
        blobs = np.full((len(xyz), n_cams, 2), np.nan)
        pixels = np.full((len(xyz), n_cams), np.nan)
        for c in range(n_cams):
            seen = np.asarray(ids)[:, c] >= 0 if len(xyz) else np.zeros(0, bool)
            if seen.any():
                targets = np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"])
                blobs[seen, c] = targets[np.asarray(ids)[seen, c], 1:3]
                pixels[seen, c] = targets[np.asarray(ids)[seen, c], 3]
        traj.append(number)
        frame.append(np.full(len(xyz), f))
        row.append(np.arange(len(xyz)))
        pos.append(xyz.reshape(-1, 3))
        obs.append(blobs)
        size.append(pixels)
        before = (f, nxt.astype(int), number)
    t, fr = np.concatenate(traj), np.concatenate(frame)
    order = np.lexsort((fr, t))
    return Tracks(t[order], fr[order], np.concatenate(row)[order], np.concatenate(pos)[order], np.concatenate(obs)[order],
                  np.concatenate(size)[order])


def _linearise(pos: np.ndarray, obs: np.ndarray, cals: list, cpar: Any, step: float = 0.01) -> tuple:
    """Per point and camera: the blob's offset from the projection of ``pos`` and the projection's derivative. A track's
    curve stays within a fraction of a millimetre of the stored points, where the projection is linear."""
    n, n_cams = obs.shape[:2]
    r0 = np.zeros((n, n_cams, 2))
    jac = np.zeros((n, n_cams, 2, 3))
    for a in range(0, n, _BATCH):
        part = slice(a, min(a + _BATCH, n))
        for c in range(n_cams):
            base = project_pixels(pos[part], cals[c], cpar)
            r0[part, c] = obs[part, c] - base
            for k in range(3):
                shifted = pos[part] + step * np.eye(3)[k]
                jac[part, c, :, k] = (project_pixels(shifted, cals[c], cpar) - base) / step
    seen = np.isfinite(r0).all(axis=2) & np.isfinite(jac).all(axis=(2, 3))
    r0[~seen] = 0.0
    jac[~seen] = 0.0
    return r0, jac, seen


def _solve(idx: np.ndarray, t: np.ndarray, pos: np.ndarray, centre: np.ndarray, r0: np.ndarray, jac: np.ndarray,
           seen: np.ndarray, order: int, noise_px: float, iterations: int, factor: np.ndarray) -> tuple:
    """Windows ``idx`` (M, W) with times ``t`` relative to their point ``centre``: coefficients (M, K, 3) relative to
    the stored position of that point, the inverse of the normal matrix, the blob distances (M, W, C) and the final
    weights (M, W, C). ``factor`` (N, C): each blob's centroid error over ``noise_px``."""
    k = order + 1
    phi = np.stack([t.astype(float) ** p for p in range(k)], axis=2)  # (M, W, K)
    j = jac[idx]  # (M, W, C, 2, 3)
    y = r0[idx] + np.einsum("mwcdi,mwi->mwcd", j, pos[idx] - pos[centre][:, None])
    mask = seen[idx]
    own = factor[idx]
    base = mask / own**2
    weight = base
    for it in range(iterations):
        info = np.einsum("mwc,mwcdi,mwcdj->mwij", weight, j, j)
        grad = np.einsum("mwc,mwcdi,mwcd->mwi", weight, j, y)
        h = np.einsum("mwij,mwk,mwl->mkilj", info, phi, phi, optimize=True).reshape(len(idx), 3 * k, 3 * k)
        g = np.einsum("mwi,mwk->mki", grad, phi).reshape(len(idx), 3 * k)
        inverse = np.linalg.pinv(h, hermitian=True)
        coef = np.einsum("mab,mb->ma", inverse, g).reshape(len(idx), k, 3)
        curve = np.einsum("mwk,mki->mwi", phi, coef)
        dist = np.linalg.norm(y - np.einsum("mwcdi,mwi->mwcd", j, curve), axis=3)
        if it + 1 < iterations:
            weight = base / np.maximum(dist / (HUBER * noise_px * own), 1.0)
    return coef, inverse, np.where(mask, dist, np.nan), weight


def _standard_errors(idx: np.ndarray, phi: np.ndarray, jac: np.ndarray, weight: np.ndarray, factor: np.ndarray,
                     inverse: np.ndarray, noise_px: float, rho: np.ndarray, chunk: int = 10_000) -> np.ndarray:
    """(M, 3 K) variances of the coefficients of windows ``idx`` whose blob errors (per camera, axis) are correlated
    along the window as ``rho[lag]``: the least-squares estimate is a weighted sum of the blobs, so its covariance is
    inverse * (sum over frame pairs of rho * what each blob contributes) * inverse. With rho = (1, 0, 0, ...) and the
    weights of the noise this is noise^2 * inverse."""
    width = idx.shape[1]
    lags = np.abs(np.arange(width)[:, None] - np.arange(width)[None, :])
    r = np.asarray(rho)[np.minimum(lags, len(rho) - 1)]
    out = np.zeros((len(idx), inverse.shape[1]))
    for a in range(0, len(idx), chunk):
        s = slice(a, a + chunk)
        scale = weight[s] * factor[idx[s]] * noise_px  # (m, W, C)
        contrib = np.einsum("mwc,mwk,mwcdi->mwckid", scale, phi[s], jac[idx[s]]).reshape(*scale.shape, -1, 2)
        through = np.einsum("mab,mwcbd->mwcad", inverse[s], contrib)
        out[s] = np.einsum("mwcad,wv,mvcad->ma", through, r, through, optimize=True)
    return out


def _windows(traj: np.ndarray, length: int, order: int) -> dict:
    """{window size: (points, first index of each point's window)}; tracks shorter than ``order + 2`` have none."""
    starts = np.flatnonzero(np.r_[True, traj[1:] != traj[:-1]])
    sizes = np.diff(np.r_[starts, len(traj)])
    first = np.repeat(starts, sizes)
    size = np.repeat(sizes, sizes)
    point = np.arange(len(traj))
    width = np.minimum(size, length)
    begin = first + np.clip(point - first - width // 2, 0, size - width)
    return {int(w): (point[width == w], begin[width == w]) for w in np.unique(width) if w >= order + 2}


def _single_frame(r0: np.ndarray, jac: np.ndarray, seen: np.ndarray, factor: np.ndarray | None = None) -> tuple:
    """Each frame on its own, for points of three cameras or more (NaN elsewhere), weighted by ``factor`` (N, C) (each
    blob's error over the typical one): the blobs' residual vectors (N, C, 2) from the frame's best position, and their
    lengths scaled up for how much each blob pulled that position towards itself (so that, divided by its factor, the
    median over sqrt(2 ln 2) is the typical centroid error per axis), the variance factor of the position (N, 3), and the position's offset from ``pos`` (N, 3) [mm]."""
    residual = np.full((*seen.shape, 2), np.nan)
    length = np.full(seen.shape, np.nan)
    variance = np.full((len(seen), 3), np.nan)
    offset = np.full((len(seen), 3), np.nan)
    use = seen.sum(axis=1) >= 2
    if use.any():
        j, y, mask = jac[use], r0[use], seen[use]
        w = mask / (np.ones(mask.shape) if factor is None else factor[use]) ** 2
        inverse = np.linalg.pinv(np.einsum("nc,ncdi,ncdj->nij", w, j, j), hermitian=True)
        step = np.einsum("nij,nj->ni", inverse, np.einsum("nc,ncdi,ncd->ni", w, j, y))
        left = y - np.einsum("ncdi,ni->ncd", j, step)
        variance[use] = np.einsum("nii->ni", inverse)
        offset[use] = step
        pull = w * np.einsum("ncdi,nij,ncdj->nc", j, inverse, j) / 2  # share of its own error a blob absorbs
        three = (mask.sum(axis=1) >= 3)[:, None] & mask & (pull < 0.95)
        residual[use] = np.where(three[..., None], left, np.nan)
        length[use] = np.where(three, np.linalg.norm(left, axis=2) / np.sqrt(np.clip(1 - pull, 0.05, 1)), np.nan)
    return residual, length, variance, offset


def _correlation(traj: np.ndarray, residual: np.ndarray, noise_px: float, max_lag: int) -> np.ndarray:
    """(max_lag + 1,) how much of the centroid error is the same ``lag`` frames later along a track (1 at lag 0, 0 for
    independent noise): the correlation of a blob's residual with the same particle's and camera's later one. What does
    not fade comes from the cameras, the optics, the lighting or the place in the volume; what fades over a few frames
    from the blob's shape. Lags without enough pairs repeat the last measured value."""
    rho = np.zeros(max_lag + 1)
    rho[0] = 1.0
    for lag in range(1, max_lag + 1):
        same = traj[lag:] == traj[:-lag]
        a, b = residual[:-lag][same], residual[lag:][same]
        ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) < 5 * noise_px) & (np.abs(b) < 5 * noise_px)
        if ok.sum() < 200:
            rho[lag] = rho[lag - 1]
            continue
        rho[lag] = np.clip(np.sum(a[ok] * b[ok]) / np.sqrt(np.sum(a[ok] ** 2) * np.sum(b[ok] ** 2)), 0.0, 0.98)
    return rho


def _size_factor(r0: np.ndarray, jac: np.ndarray, seen: np.ndarray, size: np.ndarray | None, tracked: np.ndarray,
                 rounds: int = 3) -> tuple:
    """((N, C) each blob's centroid error over the typical one, {size class: factor}), from the single-frame residuals
    of the blobs of each size class (classes with fewer than 200 blobs keep 1). Refined over ``rounds``: a noisy blob
    pulls an unweighted position towards itself and looks better than it is."""
    factor = np.ones(seen.shape)
    if size is None:
        return factor, {}
    classes: dict = {}
    for _ in range(rounds):
        _, single, _, _ = _single_frame(r0, jac, seen, factor)
        use = tracked[:, None] & np.isfinite(single) & np.isfinite(size)
        if use.sum() < 1000:
            return np.ones(seen.shape), {}
        scaled = single / factor
        typical = float(np.median(scaled[use]))
        new = np.ones(seen.shape)
        classes = {}
        for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:], strict=True):
            mine = (size >= lo) & (size < hi)
            if (use & mine).sum() >= 200:
                value = float(np.clip(np.median(single[use & mine]) / typical, 0.7, 4.0))
                new[mine] = value
                classes[(lo, hi)] = value
        norm = float(np.median(new[use]))  # the typical blob keeps 1
        factor = new / norm
        classes = {k: v / norm for k, v in classes.items()}
    return factor, classes


def fit_tracks(tracks: Tracks, cals: list, cpar: Any, *, length: int = 9, order: int = 3, iterations: int = 4) -> Fit:
    if length < order + 2:
        raise ValueError(f"a window of {length} frames cannot hold a polynomial of order {order}: use {order + 2} or more")
    if len(cals) < 2:
        raise ValueError("need two cameras or more")
    n = len(tracks.traj)
    r0, jac, seen = _linearise(tracks.pos, tracks.obs, cals, cpar)
    away = np.linalg.norm(r0, axis=2)[seen]
    if len(away) and np.median(away) > 5.0:
        raise ValueError(f"the stored positions are {np.median(away):.0f} px from their blobs: these cameras are not the "
                         "ones the recording was tracked with")
    windows = _windows(tracks.traj, length, order)
    left, single, _, _ = _single_frame(r0, jac, seen)  # unweighted first: which points move
    tracked = np.zeros(n, bool)  # the noise of the points that are fitted: short tracks and ghosts are noisier
    for points, _ in windows.values():
        tracked[points] = True
    same = np.r_[tracks.traj[1:] == tracks.traj[:-1], False]
    step = np.full(n, np.nan)
    with warnings.catch_warnings():  # a point with no camera in common with the next one: NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        step[same] = np.nanmedian(np.linalg.norm(tracks.obs[1:][same[:-1]] - tracks.obs[:-1][same[:-1]], axis=2), axis=1)
    moving = tracked & (step >= MOVING_PX)  # stuck particles and fixed spots repeat their error and would bias both
    if np.isfinite(single[moving]).sum() >= 200:
        tracked = moving
    factor, classes = _size_factor(r0, jac, seen, tracks.size, tracked)
    if classes:
        left, single, _, _ = _single_frame(r0, jac, seen, factor)
    scaled = single / factor
    values = scaled[tracked] if np.isfinite(scaled[tracked]).any() else scaled
    noise = float(np.nanmedian(values) / _RAYLEIGH) if np.isfinite(values).any() else 0.2
    noise = noise if noise > 0 else 0.2
    rho = _correlation(tracks.traj, np.where(tracked[:, None, None], left / factor[..., None], np.nan), noise, length - 1)
    nan3 = np.full((n, 3), np.nan)
    pos, vel, acc = tracks.pos.astype(float).copy(), nan3.copy(), nan3.copy()
    sigma = [nan3.copy(), nan3.copy(), nan3.copy()]
    residual = np.full(n, np.nan)
    spread = np.full(n, np.nan)  # 75th percentile of the window's blob distances, over what the fit takes up
    same_blobs = np.full((n, 2), np.nan)  # per window: its fit's noise and the single-frame noise, on the same blobs
    flag = np.full(n, SHORT, dtype=np.int8)
    k = order + 1
    for width, (points, begin) in windows.items():
        for a in range(0, len(points), _BATCH):
            p, b = points[a : a + _BATCH], begin[a : a + _BATCH]
            idx = b[:, None] + np.arange(width)
            n_obs = seen[idx].sum(axis=(1, 2))
            enough = (2 * n_obs >= 3 * k + 3) & (seen[idx].any(axis=2).sum(axis=1) >= order + 2)
            p, b, idx, n_obs = p[enough], b[enough], idx[enough], n_obs[enough]
            if not len(p):
                continue
            t = tracks.frame[idx] - tracks.frame[p][:, None]
            coef, inverse, dist, weight = _solve(idx, t, tracks.pos, p, r0, jac, seen, order, noise, iterations, factor)
            pos[p] = tracks.pos[p] + coef[:, 0]
            vel[p] = coef[:, 1]
            acc[p] = 2 * coef[:, 2] if order >= 2 else 0.0
            phi = np.stack([t.astype(float) ** e for e in range(k)], axis=2)
            var = _standard_errors(idx, phi, jac, weight, factor, inverse, noise, rho).reshape(len(p), k, 3)
            sigma[0][p] = np.sqrt(var[:, 0])
            sigma[1][p] = np.sqrt(var[:, 1])
            sigma[2][p] = 2 * np.sqrt(var[:, 2]) if order >= 2 else 0.0
            residual[p] = np.nanmedian(dist.reshape(len(p), -1), axis=1)
            dof = np.sqrt(1 - 3 * k / (2 * n_obs))
            spread[p] = np.nanpercentile(dist.reshape(len(p), -1), 75, axis=1) / dof
            own = single[idx].reshape(len(p), -1)
            fitted_same = np.where(np.isfinite(own), dist.reshape(len(p), -1), np.nan)
            same_blobs[p] = np.c_[np.nanmedian(fitted_same, axis=1) / dof, np.nanmedian(own, axis=1)]
            flag[p] = np.where(p - b == width // 2, 0, END)
    fitted = np.isfinite(residual)
    both = np.isfinite(same_blobs).all(axis=1)
    ratio = float(np.median(same_blobs[both, 0]) / np.median(same_blobs[both, 1])) if both.any() else float("nan")
    if fitted.any():
        flag[fitted & (spread > POOR_FACTOR * np.median(spread[fitted]))] |= POOR
    flag[_still(tracks.traj, vel, sigma[1], flag)] |= STILL
    return Fit(pos, vel, acc, sigma[0], sigma[1], sigma[2], seen.sum(axis=1), residual, flag, noise, ratio,
               persists=float(rho[1]) if len(rho) > 1 else 0.0, correlation=rho, size_factor=classes)


def _still(traj: np.ndarray, vel: np.ndarray, sigma_vel: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """(N,) True for the points of tracks that do not move sideways (see ``STILL``)."""
    fitted = (flag & SHORT) == 0
    if not fitted.any():
        return np.zeros(len(traj), bool)
    limit = STILL_FACTOR * float(np.median(np.linalg.norm(sigma_vel[fitted, :2], axis=1)))
    starts = np.flatnonzero(np.r_[True, traj[1:] != traj[:-1]])
    number = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(traj)]))
    speed = np.where(fitted, np.linalg.norm(vel[:, :2], axis=1), np.nan)
    order = np.lexsort((speed, number))  # NaN last within a track
    count = np.bincount(number[fitted], minlength=len(starts))
    first = np.r_[0, np.cumsum(np.bincount(number, minlength=len(starts)))[:-1]]
    middle = np.full(len(starts), np.inf)
    ok = count > 0
    lo = speed[order][first[ok] + (count[ok] - 1) // 2]
    hi = speed[order][first[ok] + count[ok] // 2]
    middle[ok] = 0.5 * (lo + hi)
    return ((count >= STILL_FRAMES) & (middle < limit))[number]


def window_change(tracks: Tracks, cals: list, cpar: Any, *, length: int = 9, order: int = 3, sample: int = 3000) -> float:
    """Fit a sample of the long trajectories with ``length`` and with two frames less, and compare the accelerations at
    the points where both windows are centred: the median difference over the one that the noise alone would give
    (1 when neither window biases them). NaN where it cannot be asked (a short window, no long trajectories)."""
    short = length - 2
    if short < order + 2 or order < 2:
        return float("nan")
    numbers, sizes = np.unique(tracks.traj, return_counts=True)
    long = numbers[sizes >= length]
    if len(long) > sample:
        long = np.random.default_rng(0).choice(long, sample, replace=False)
    if len(long) < 20:
        return float("nan")
    keep = np.isin(tracks.traj, long)
    sub = Tracks(tracks.traj[keep], tracks.frame[keep], tracks.row[keep], tracks.pos[keep], tracks.obs[keep],
                 None if tracks.size is None else tracks.size[keep])
    a = fit_tracks(sub, cals, cpar, length=length, order=order)
    b = fit_tracks(sub, cals, cpar, length=short, order=order)
    both = ((a.flag & (END | SHORT | POOR | STILL)) == 0) & ((b.flag & (END | SHORT | POOR | STILL)) == 0)
    variance = b.sigma_acc[both] ** 2 - a.sigma_acc[both] ** 2  # of the difference of nested least-squares estimates
    # (only the part of the noise that changes from frame to frame enters the accelerations' errors)
    use = variance > 0
    if use.sum() < 100:
        return float("nan")
    z = np.abs(a.acc[both] - b.acc[both])[use] / np.sqrt(variance[use])
    return float(np.median(z) / 0.6745)




def window_sweep(tracks: Tracks, cals: list, cpar: Any, *, lengths: tuple = (5, 7, 9, 11, 13, 15, 17, 21), order: int = 3,
                 sample: int = 3000) -> tuple:
    """((length, rms acceleration, rms of the real acceleration, acceleration standard error, smoothing error, total
    error) for each length [mm/frame^2], the recommended length). The same points (centred in the longest window) for
    every length. The measured acceleration is the real one plus noise: rms^2 = real^2 + error^2 (the error from the
    standard errors). Longer windows lower the noise and, once they are long enough to bend the path, the real
    acceleration too; that loss, sqrt(most real^2 - real^2), is the smoothing error. The recommended window has the
    smallest total error sqrt(noise^2 + smoothing^2). (While the real acceleration stays the same over several
    lengths, the standard errors are right; the idea of choosing the window where the noise is gone and the motion
    not yet smoothed is that of Voth et al. 2002 and Mordant et al. 2004.)"""
    numbers, sizes = np.unique(tracks.traj, return_counts=True)
    longest = max(lengths)
    long = numbers[sizes >= longest]
    if len(long) < 20:
        long = numbers[sizes >= 9]
        lengths = tuple(L for L in lengths if L <= 9)
        longest = 9
    if len(long) < 20 or len(lengths) < 2:
        return [], None
    if len(long) > sample:
        long = np.random.default_rng(0).choice(long, sample, replace=False)
    keep = np.isin(tracks.traj, long)
    sub = Tracks(tracks.traj[keep], tracks.frame[keep], tracks.row[keep], tracks.pos[keep], tracks.obs[keep],
                 None if tracks.size is None else tracks.size[keep])
    starts = np.flatnonzero(np.r_[True, sub.traj[1:] != sub.traj[:-1]])
    index = np.arange(len(sub.traj)) - np.repeat(starts, np.diff(np.r_[starts, len(sub.traj)]))
    size = np.repeat(np.diff(np.r_[starts, len(sub.traj)]), np.diff(np.r_[starts, len(sub.traj)]))
    centred = (index >= longest // 2) & (index < size - longest // 2)
    rows: list = []
    for L in lengths:
        f = fit_tracks(sub, cals, cpar, length=L, order=order)
        use = centred & ((f.flag & (SHORT | POOR | STILL)) == 0)
        for other in rows:  # the same points for every length
            use &= other[4]
        rows.append([L, f.acc, f.vel, f.sigma_acc, use])
    common = rows[-1][4]
    for r in rows:
        common &= r[4]
    if common.sum() < 50:
        return [], None
    measured = np.array([np.sqrt(np.mean(np.sum(a[common] ** 2, axis=1))) for _, a, _, _, _ in rows])
    noise = np.array([np.sqrt(np.mean(np.sum(s[common] ** 2, axis=1))) for _, _, _, s, _ in rows])
    real = np.sqrt(np.maximum(measured**2 - noise**2, 0.0))
    smoothing = np.sqrt(np.maximum(real.max() ** 2 - real**2, 0.0))
    total = np.sqrt(noise**2 + smoothing**2)
    table = [(r[0], float(m), float(re), float(n), float(sm), float(t))
             for r, m, re, n, sm, t in zip(rows, measured, real, noise, smoothing, total, strict=True)]
    return table, int(rows[int(np.argmin(total))][0])


def report(tracks: Tracks, fit: Fit, length: int, order: int) -> str:
    n = len(fit.flag)
    fitted = (fit.flag & SHORT) == 0
    good = fitted & (fit.flag == 0)  # STILL points are left out of the statistics below too
    rho = fit.correlation if fit.correlation is not None else np.ones(1)
    fading = ", ".join(f"{lag} frame{'s' if lag > 1 else ''}: {100 * rho[lag]:.0f} %"
                       for lag in sorted({1, 2, 4, len(rho) - 1}) if 0 < lag < len(rho))
    lines = ["# Trajectory fit to the image points", "",
             f"{n} linked points in {len(np.unique(tracks.traj))} trajectories; polynomial of order {order} over {length} frames.",
             f"Centroid error measured from the recording: {fit.noise_px:.3f} px per axis (typical blob). The same error "
             f"is still there along a track after {fading} (what does not fade stays in the positions; the standard errors "
             "below include it).",
             *([("Blob size classes and their centroid error over the typical one: " + ", ".join(
                 f"{lo:g}-{hi:g} px {v:.2f}" for (lo, hi), v in fit.size_factor.items()) + " (used as weights).")]
               if fit.size_factor else []),
             f"Window noise over single-frame "
             f"noise: {fit.model_ratio:.2f} (1 when the polynomial follows the motion). Change of the accelerations with a "
             f"shorter window over what noise explains: {fit.window_change:.2f} (1 when the window does not bias them).", ""]
    lines += [f"**Warning:** {w}" for w in fit.warnings()]
    lines += ["", "| points | share |", "|---|---|",
              f"| fitted, window centred, no flag | {100 * good.mean():.1f} % |",
              f"| fitted at a track's end | {100 * (fitted & ((fit.flag & END) > 0)).mean():.1f} % |",
              f"| fitted, poor window | {100 * ((fit.flag & POOR) > 0).mean():.1f} % |",
              f"| not fitted (short track or too few blobs) | {100 * (~fitted).mean():.1f} % |",
              f"| on a track that does not move (stuck on a wall?), flagged STILL | {100 * ((fit.flag & STILL) > 0).mean():.1f} % |"]
    if good.any():
        lines += ["", "Median standard error from the centroid error, unflagged points (x, y, z):", "",
                  "| quantity | x | y | z |", "|---|---|---|---|"]
        for name, values, unit in (("position", fit.sigma_pos, "um"), ("velocity", fit.sigma_vel, "um/frame"),
                                   ("acceleration", fit.sigma_acc, "um/frame^2")):
            m = 1e3 * np.median(values[good], axis=0)
            lines.append(f"| {name} [{unit}] | {m[0]:.1f} | {m[1]:.1f} | {m[2]:.1f} |")
    lines += ["", "The standard errors leave out the part of the calibration's error that all cameras agree on (a shift, "
                  "scale or bend of the volume), which no residual shows."]
    return "\n".join(lines)


def cameras_from(folder: str | Path, yaml_file: str | Path, n_cams: int) -> list:
    """The ``.ori``/``.addpar`` files of ``folder``, named as the experiment names its cameras."""
    from openptv2.algorithms.calibration import Calibration
    from openptv2.autocalibration import cam_files

    base = Path(yaml_file).resolve().parent
    out = []
    for c in range(n_cams):
        _img, ori, addpar = cam_files(base, c)
        found = Path(folder) / ori.name, Path(folder) / addpar.name
        if not found[0].exists():
            raise ValueError(f"{found[0]} does not exist")
        out.append(Calibration.from_file(str(found[0]), str(found[1]) if found[1].exists() else None))
    return out


def with_cameras(tracks: Tracks, cals: list, cpar: Any, vpar: Any) -> Tracks:
    """``tracks`` with the positions triangulated again from their blobs with ``cals``."""
    from openptv2.vsc.dumbbell import triangulate

    xyz = triangulate(tracks.obs, cals, cpar, vpar)
    return Tracks(tracks.traj, tracks.frame, tracks.row, np.where(np.isfinite(xyz), xyz, tracks.pos), tracks.obs, tracks.size)


def main(argv: list[str] | None = None) -> None:
    from openptv2.vsc.heldout import load

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--out", required=True, help="folder for trajectory_fit.npz and the report")
    parser.add_argument("--length", type=int, default=9, help="frames of the window")
    parser.add_argument("--order", type=int, default=3, help="order of the polynomial in time")
    parser.add_argument("--first", type=int, help="first frame (default: all linked frames)")
    parser.add_argument("--last", type=int, help="last frame")
    parser.add_argument("--cameras", help="folder of other .ori/.addpar files to fit the same tracks with")
    parser.add_argument("--window-sweep", action="store_true",
                        help="fit a sample with windows of 5-21 frames and recommend the length (before the full fit)")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    s = load(args.yaml_file)
    frames = [f for f in s.store.linkage_frames()
              if (args.first is None or f >= args.first) and (args.last is None or f <= args.last)]
    if not frames:
        raise SystemExit("no linked frames: run tracking first")
    try:
        tracks = read_tracks(s.store, frames, len(s.cals))
        cals = s.cals
        if args.cameras:
            cals = cameras_from(args.cameras, args.yaml_file, len(s.cals))
            tracks = with_cameras(tracks, cals, s.cpar, s.vpar)
        sweep_lines: list = []
        if args.window_sweep:
            table, best = window_sweep(tracks, cals, s.cpar, order=args.order)
            sweep_lines = ["## Window length", "", "Accelerations of the same points with each window, um/frame^2 (rms over "
                           "the points; real = sqrt(measured^2 - noise^2)):", "",
                           "| frames | measured | real | noise | smoothing | total error |", "|---|---|---|---|---|---|"]
            sweep_lines += [f"| {L} | {1e3 * m:.2f} | {1e3 * re:.2f} | {1e3 * n:.2f} | {1e3 * sm:.2f} | {1e3 * t:.2f} |"
                            for L, m, re, n, sm, t in table]
            sweep_lines += ["", (f"Recommended for accelerations: --length {best} (smallest total error). The real acceleration "
                                 "should stay about the same over the lengths where the noise is estimated right; where it falls, "
                                 "the window smooths the motion.") if best else "Not enough long tracks for a sweep.", ""]
        fit = fit_tracks(tracks, cals, s.cpar, length=args.length, order=args.order)
        fit.window_change = window_change(tracks, cals, s.cpar, length=args.length, order=args.order)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trajectory_fit.npz", traj=tracks.traj, frame=tracks.frame, row=tracks.row, pos=fit.pos,
                        vel=fit.vel, acc=fit.acc, sigma_pos=fit.sigma_pos, sigma_vel=fit.sigma_vel,
                        sigma_acc=fit.sigma_acc, cameras=fit.cameras, residual_px=fit.residual_px, flag=fit.flag)
    text = report(tracks, fit, args.length, args.order)
    if sweep_lines:
        text += "\n\n" + "\n".join(sweep_lines)
    (out / "trajectory_fit.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
