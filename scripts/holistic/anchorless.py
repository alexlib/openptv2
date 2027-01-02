"""Joint constant-velocity hypotheses from unclaimed camera triples."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from openptv2.loco import observation_rays

from .motion_stereo import project
from .skip_track import intersect


def available(uv, own):
    out = []
    for frame, ids in zip(uv, own, strict=True):
        trees = []
        for c, v in enumerate(frame):
            free = np.ones(len(v), bool)
            taken = ids[:, c]
            free[taken[taken >= 0]] = False
            trees.append((cKDTree(v[free]), np.r_[np.flatnonzero(free), -1]))
        out.append(trees)
    return out


def triples(trees):
    (a, ia), (b, ib), (d, id_) = trees
    pairs = a.sparse_distance_matrix(d, 14, output_type="coo_matrix")
    i, j = pairs.row, pairs.col
    dist, k = b.query((a.data[i] + d.data[j]) / 2, distance_upper_bound=0.6)
    ok = np.isfinite(dist)
    return np.stack([ia[i[ok]], ib[k[ok]], id_[j[ok]]], 1)


def fit(o, d):
    """Joint least squares over six rays, axes (case, time, camera, xyz)."""
    p = np.eye(3) - d[..., None] * d[..., None, :]
    h = p.sum(2)
    b = (p @ o[..., None]).sum(2)
    side = h[:, 0] + h[:, 2]
    delta = h[:, 2] - h[:, 0]
    mat = np.block([[side + h[:, 1], delta], [delta, side]])
    rhs = np.concatenate([b[:, 0] + b[:, 2] + b[:, 1], b[:, 2] - b[:, 0]], 1)
    try:
        sol = np.linalg.solve(mat, rhs)[..., 0]
    except np.linalg.LinAlgError:
        sol = (np.linalg.pinv(mat) @ rhs)[..., 0]
    return sol[:, :3], sol[:, 3:]


def hypotheses(a, b, r, prune=False):
    o, d = a
    u, v = b
    # Plucker incidence, padded for non-orthogonal rays. Limit memory per batch.
    for start in range(0, len(o), 512):
        sl = slice(start, start + 512)
        dist = (
            np.cross(o[sl, 1], d[sl, 1]) @ v[:, 1].T
            + d[sl, 1] @ np.cross(u[:, 1], v[:, 1]).T
        )
        i, j = np.nonzero(np.abs(dist) < 0.08 * r)
        i += start
        if not len(i):
            continue
        good = np.abs((d[i, 1] * v[j, 1]).sum(1)) < 0.98
        if prune:
            # Each fitted point must be within 0.045 R of both lines.
            # Their separation therefore cannot exceed 0.09 R.
            for k in (0, 2):
                normal = np.cross(d[i, k], v[j, k])
                sep = np.abs(((o[i, k] - u[j, k]) * normal).sum(1))
                good &= sep <= 0.09 * r * np.linalg.norm(normal, axis=1) + 1e-10
        i, j = i[good], j[good]
        if not len(i):
            continue
        origin = np.stack([o[i], u[j]], 2)
        direction = np.stack([d[i], v[j]], 2)
        center, vel = fit(origin, direction)
        e = (
            center[:, None, None, :]
            + np.arange(-1, 2)[None, :, None, None] * vel[:, None, None, :]
            - origin
        )
        residual = np.linalg.norm(np.cross(e, direction), axis=-1)
        ok = (residual.max((1, 2)) < 0.045 * r) & (np.linalg.norm(vel, axis=1) < r / 2)
        if ok.any():
            yield center[ok], vel[ok]


def windows(x, uv, own, cs, cp, r, prune=False):
    trees = available(uv, own)
    cloud = [cKDTree(p) for p in x]
    for t in range(2, len(x) - 2):
        rays = []
        for c, cam in enumerate(cs):
            idx = triples([v[c] for v in trees[t - 1 : t + 2]])
            if not len(idx):
                continue
            pts = np.stack([uv[t + k][c][idx[:, k + 1]] for k in (-1, 0, 1)], 1)
            rays.append(
                tuple(
                    a.reshape(-1, 3, 3)
                    for a in observation_rays(pts.reshape(-1, 2), cam, cp)
                )
            )
        parts = [
            p for a, b in combinations(rays, 2) for p in hypotheses(a, b, r, prune)
        ]
        if not parts:
            continue
        center, vel = map(np.vstack, zip(*parts, strict=True))
        pred = center[:, None] + np.arange(-2, 3)[None, :, None] * vel[:, None]
        pix = project(pred.reshape(-1, 3), cs, cp).reshape(len(pred), 5, len(cs), 2)
        ids = np.full(pix.shape[:-1], -1, int)
        for k in range(5):
            for c, (tree, lookup) in enumerate(trees[t + k - 2]):
                ids[:, k, c] = lookup[
                    tree.query(pix[:, k, c], distance_upper_bound=1.0)[1]
                ]
        ids = np.unique(ids[((ids >= 0).sum(2) >= 2).all(1)], axis=0)
        if not len(ids):
            continue
        pos = np.stack(
            [intersect(ids[:, k], uv[t + k - 2], cs, cp) for k in range(5)], 1
        )
        ok = (np.linalg.norm(np.diff(pos, axis=1), axis=-1) < r / 2).all(1)
        ok &= (np.linalg.norm(np.diff(pos, n=2, axis=1), axis=-1) < 0.06 * r).all(1)
        for k in range(5):
            ok &= cloud[t + k - 2].query(pos[:, k])[0] > 0.05 * r
        for i in np.flatnonzero(ok):
            yield t - 2, ids[i], pos[i]


def paths(proposals, views):
    """Join compatible overlaps. Reject conflicting detections and branches."""
    from collections import defaultdict

    claims = defaultdict(set)
    prev = defaultdict(set)
    nxt = defaultdict(set)
    points = {}
    for first, ids, pos in proposals:
        if ((ids >= 0).sum(1) >= 3).sum() < views:
            continue
        nodes = []
        for k, row in enumerate(ids):
            node = (first + k, tuple(row))
            points[node] = pos[k]
            nodes.append(node)
            for c, j in enumerate(row):
                if j >= 0:
                    claims[first + k, c, j].add(node)
        for a, b in zip(nodes, nodes[1:]):
            nxt[a].add(b)
            prev[b].add(a)
    bad = {p for group in claims.values() if len(group) > 1 for p in group}
    good = {p for p in points if len(nxt[p]) <= 1 and len(prev[p]) <= 1} - bad
    for start in sorted(good):
        if prev[start] & good:
            continue
        chain = [start]
        while nxt[chain[-1]] & good:
            chain.append(next(iter(nxt[chain[-1]])))
        if len(chain) >= 5:
            yield [(t, ids, points[t, ids]) for t, ids in chain]


def add(x, g, chains):
    extra = [[] for _ in x]
    links = list(g)
    for chain in chains:
        last = None
        for t, _, p in chain:
            node = t, len(x[t]) + len(extra[t])
            extra[t].append(p)
            if last is not None:
                links.append((*last, *node))
            last = node
    return [
        np.vstack([a, *b]) if b else a for a, b in zip(x, extra, strict=True)
    ], links


def screen(proposals, uv, cs, cp, zmin, zmax, limit=0.45, *, pixels=None):
    """Require every measured ray to agree with its per-frame reconstruction."""
    if not proposals:
        return []
    start, ids, pos = map(np.asarray, zip(*proposals, strict=True))
    px = project(pos.reshape(-1, 3), cs, cp).reshape(*ids.shape, 2)
    ok = ((pos[:, :, 2] >= zmin) & (pos[:, :, 2] <= zmax)).all(1)
    for t, frame in enumerate(uv):
        rows = np.flatnonzero((start <= t) & (t < start + 5))
        k = t - start[rows]
        for c, targets in enumerate(frame):
            idx = ids[rows, k, c]
            m = idx >= 0
            error = px[rows[m], k[m], c] - targets[idx[m]]
            ok[rows[m]] &= np.linalg.norm(error, axis=1) < limit
    if pixels is not None:
        pixels.append(px[ok])
    return [proposals[i] for i in np.flatnonzero(ok)]
