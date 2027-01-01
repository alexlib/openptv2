"""Predict missing observations from flanks, then match unowned camera peaks."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from .delay_bridge import proposals
from .motion_stereo import project
from .ray_fit import adaptive_fit, observations
from .skip_track import intersect


def parabolic(x, links, radius, floor):
    """Estimate constant acceleration from the two external velocities."""
    prev = {(u, j): i for t, i, u, j in links if u % 2 == 0}
    nxt = {(t, i): j for t, i, u, j in links if t % 2 == 0}
    # Gather anchors four time steps apart, plus their outer two-step neighbors.
    before = {(u, j): i for t, i, u, j in links if t % 2 == 0}
    after = {(t, i): j for t, i, u, j in links if u % 2 == 0}
    keys = []
    pred = []
    for t, a, b, linear in proposals(x, links, radius):
        left = x[t - 2][[before[t - 1, prev[t, i]] for i in a]]
        right = x[t + 6][[after[t + 5, nxt[t + 4, j]] for j in b]]
        acc = ((right - x[t + 4][b]) - (x[t][a] - left)) / 12
        keys.extend((t, i, j) for i, j in zip(a, b, strict=True))
        pred.append(linear - acc[:, None, :] * np.array([1.5, 2.0, 1.5])[None, :, None])
    if not keys:
        return [], None, None
    return keys, np.concatenate(pred), np.full((len(keys), 1), floor)


def predict(x, links, uv, used, cs, cp, radius, floor, skip=None):
    groups = list(proposals(x, links, radius))
    if not groups:
        return [], None, None
    keys = [(t, i, j) for t, a, b, _ in groups for i, j in zip(a, b, strict=True)]
    linear = np.concatenate([g[3] for g in groups])
    if skip:
        mask = np.array([key not in skip for key in keys])
        if not mask.any():
            return [], None, None
        keys = [k for k, m in zip(keys, mask, strict=True) if m]
        linear = linear[mask]
    paths = np.zeros((len(keys), 9, 3))
    paths[:, 3:6] = linear
    pix = np.full((len(keys), 9, len(cs), 2), np.nan)
    prev = {(u, j): i for t, i, u, j in links}
    nxt = {(t, i): j for t, i, u, j in links}
    for n, (t, i, j) in enumerate(keys):
        l = prev[t, i]
        r = nxt[t + 4, j]
        for k, row in [
            (0, prev[t - 1, l]),
            (1, l),
            (2, i),
            (6, j),
            (7, r),
            (8, nxt[t + 5, r]),
        ]:
            u = t - 2 + k
            paths[n, k] = x[u][row]
            for c, v in enumerate(used[u][row]):
                if v >= 0:
                    pix[n, k, c] = uv[u][c][v]
    jac, res, valid = observations(paths, pix, cs, cp)
    fitted, _ = adaptive_fit(paths, jac, res, valid, floor, "fast")
    fitted_px = project(fitted.reshape(-1, 3), cs, cp).reshape(pix.shape)
    # Robust per-camera scale, pooled with two pseudo-observations at the floor.
    errors = np.linalg.norm(np.where(valid[..., None], pix - fitted_px, 0), axis=-1)
    sigma = np.sqrt(
        ((np.minimum(errors, 3 * floor) ** 2).sum(1) + 2 * floor**2)
        / (valid.sum(1) + 2)
    )
    return keys, fitted[:, 3:6], np.maximum(floor, sigma)


def match(pred, peaks, scale, gate=1.5):
    """One-to-one assignment with an individual no-match option per row."""
    out = np.full(len(pred), -1, int)
    if not len(peaks) or not len(pred):
        return out
    order = np.lexsort(pred.T)
    p = pred[order]
    # Indistinguishable predictions abstain.
    same = np.all(p[1:] == p[:-1], 1)
    order = order[~(np.r_[False, same] | np.r_[same, False])]
    if not len(order):
        return out
    pairs = cKDTree(pred[order]).sparse_distance_matrix(
        cKDTree(peaks), gate, output_type="coo_matrix"
    )
    a, b = pairs.row, pairs.col
    if not len(a):
        return out
    col, idx = np.unique(b, return_inverse=True)
    n = len(order)
    cost = 1 + (pairs.data / scale[order[a]]) ** 2
    dummy = 1 + (gate / scale[order]) ** 2
    graph = csr_matrix(
        (
            np.r_[cost, dummy],
            (np.r_[a, np.arange(n)], np.r_[idx, len(col) + np.arange(n)]),
        ),
        shape=(n, len(col) + n),
    )
    i, j = min_weight_full_bipartite_matching(graph)
    m = j < len(col)
    out[order[i[m]]] = col[j[m]]
    return out


def assign(model, uv, used, cs, cp, radius, trim=None):
    keys, fit, sigma = model
    if not keys:
        return []
    pred = fit.reshape(-1, 3)
    px = project(pred, cs, cp)
    times = (np.array([t for t, i, j in keys])[:, None] + [1, 2, 3]).ravel()
    ids = np.full(px.shape[:2], -1, int)
    scale = np.broadcast_to(np.repeat(sigma, 3, axis=0), ids.shape)
    for t in np.unique(times):
        rows = np.flatnonzero(times == t)
        for c, data in enumerate(uv[t]):
            free = np.ones(len(data), bool)
            v = used[t][:, c]
            free[v[v >= 0]] = False
            ix = np.flatnonzero(free)
            hit = match(px[rows, c], data[ix], scale[rows, c])
            m = hit >= 0
            ids[rows[m], c] = ix[hit[m]]
    if trim is not None:
        # Permit removal of a discordant view only with two other witnesses.
        d = np.full(ids.shape, np.inf)
        for t in np.unique(times):
            for c, data in enumerate(uv[t]):
                m = (times == t) & (ids[:, c] >= 0)
                d[m, c] = (
                    np.linalg.norm(px[m, c] - data[ids[m, c]], axis=1) / scale[m, c]
                )
        limit = np.maximum(trim, 2 * np.partition(d, 1, axis=1)[:, 1])
        ids[d > limit[:, None]] = -1
    xyz = np.zeros_like(pred)
    good = ((ids >= 0).sum(1) >= 2).reshape(-1, 3).all(1)
    for t in np.unique(times):
        m = (times == t) & np.repeat(good, 3)
        if m.any():
            xyz[m] = intersect(ids[m], uv[t], cs, cp)
    good &= np.linalg.norm(xyz - pred, axis=1).reshape(-1, 3).max(1) < 0.08 * radius
    return [
        (keys[i], xyz[3 * i : 3 * i + 3], ids[3 * i : 3 * i + 3])
        for i in np.flatnonzero(good)
    ]


def retry(base, x, links, uv, used, cs, cp, radius, floor):
    """Revisit only rejected proposals. Freeze all earlier measurements."""
    skip = {k for k, _, _ in base}
    model = predict(x, links, uv, used, cs, cp, radius, floor, skip)
    extra = [[] for _ in used]
    for (t, _, _), _, ids in base:
        for u, v in enumerate(ids, t + 1):
            extra[u].append(v)
    reserved = [
        np.vstack([a, *b]) if b else a for a, b in zip(used, extra, strict=True)
    ]
    return base + assign(model, uv, reserved, cs, cp, radius, 4.0)
