"""Reopen a supported center using only its surrounding measurements for the fit."""

import numpy as np

from .motion_stereo import project
from .predictive import match
from .ray_fit import adaptive_fit, observations
from .skip_track import intersect
from .stream_replay import segments


def hidden_fit(paths, peaks, cs, cp, floor):
    paths = paths.copy()
    peaks = peaks.copy()
    paths[:, 4] = (paths[:, 3] + paths[:, 5]) / 2
    peaks[:, 4] = np.nan
    j, res, valid = observations(paths, peaks, cs, cp)
    fit, _ = adaptive_fit(paths, j, res, valid, floor, "fast")
    px = project(fit.reshape(-1, 3), cs, cp).reshape(peaks.shape)
    err = np.linalg.norm(np.where(valid[..., None], px - peaks, 0), axis=-1)
    scale = np.sqrt(
        ((np.minimum(err, 3 * floor) ** 2).sum(1) + 2 * floor**2) / (valid.sum(1) + 2)
    )
    return fit[:, 4], px[:, 4], np.maximum(floor, scale)


def reopen(x, links, uv, used, cs, cp, radius, floor):
    bins = [[] for _ in x]
    for g in segments(links):
        for k in range(3, len(g) - 3):
            t, i = g[k]
            if t % 2:
                bins[t].append([r for _, r in g[k - 3 : k + 4]])
    updates = {}
    examined = 0
    for t, rows in enumerate(bins):
        if not rows:
            continue
        a = np.array(sorted(rows, key=lambda row: row[3]))
        idx = a[:, 3]
        # Triage by leave-anchor midpoint discrepancy or inconsistent reprojection.
        xyz = x[t][idx]
        mid = (x[t - 1][a[:, 2]] + x[t + 1][a[:, 4]]) / 2
        old = used[t][idx]
        obs = np.full((len(a), len(cs), 2), np.nan)
        for c in range(len(cs)):
            m = old[:, c] >= 0
            obs[m, c] = uv[t][c][old[m, c]]
        err = np.nanmax(np.linalg.norm(project(xyz, cs, cp) - obs, axis=2), axis=1)
        suspect = (err > 2 * floor) | (
            np.linalg.norm(xyz - mid, axis=1) > 0.025 * radius
        )
        a = a[suspect]
        if not len(a):
            continue
        idx = a[:, 3]
        examined += len(a)
        paths = np.zeros((len(a), 9, 3))
        pixels = np.full((len(a), 9, len(cs), 2), np.nan)
        for k in [0, 1, 2, 4, 5, 6]:
            u = t + k - 3
            paths[:, k + 1] = x[u][a[:, k]]
            for c in range(len(cs)):
                v = used[u][a[:, k], c]
                m = v >= 0
                pixels[m, k + 1, c] = uv[u][c][v[m]]
        paths[:, 0] = paths[:, 1]
        paths[:, 8] = paths[:, 7]
        pred, px, sigma = hidden_fit(paths, pixels, cs, cp, floor)
        # Only release targets of this group. Revert the entire group if an
        # accepted alternative would steal from an unchanged participant.
        old = used[t][idx]
        ids = np.full_like(old, -1)
        cost = np.full_like(ids, np.inf, dtype=float)
        before = np.full_like(cost, np.inf)
        for c, data in enumerate(uv[t]):
            free = np.ones(len(data), bool)
            lock = used[t][:, c].copy()
            lock[idx] = -1
            free[lock[lock >= 0]] = False
            ix = np.flatnonzero(free)
            hit = match(px[:, c], data[ix], sigma[:, c])
            m = hit >= 0
            ids[m, c] = ix[hit[m]]
            for v, dist in [(old, before), (ids, cost)]:
                m = v[:, c] >= 0
                dist[m, c] = (
                    np.linalg.norm(px[m, c] - data[v[m, c]], axis=1) / sigma[m, c]
                )
        limit = np.maximum(4.0, 2 * np.partition(cost, 1, axis=1)[:, 1])
        ids[cost > limit[:, None]] = -1

        def loss(d):
            return np.minimum(d**2, 36).sum(axis=1)

        improve = (loss(before) - loss(np.where(ids >= 0, cost, np.inf)) > 1.0) | (
            (ids < 0) & (old >= 0) & (before > limit[:, None])
        ).any(1)
        take = ((ids >= 0).sum(1) >= 2) & (ids != old).any(1) & improve
        fit = np.zeros_like(pred)
        if take.any():
            fit[take] = intersect(ids[take], uv[t], cs, cp)
        take &= np.linalg.norm(fit - pred, axis=1) < 0.08 * radius
        while take.any():
            original = take.copy()
            for c in range(len(cs)):
                locked = old[~take, c]
                take &= ~np.isin(ids[:, c], locked[locked >= 0])
            if np.array_equal(original, take):
                break
        if take.any():
            updates[t] = (idx[take], fit[take], ids[take])
    return updates, examined
