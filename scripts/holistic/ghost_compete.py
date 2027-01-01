"""Allocate nearest detections jointly to small groups of competing time bridges."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def solve(ids, d):
    """Exact set packing within a bounded component. Each row may abstain."""
    options = []
    for row, dist in zip(ids, d, strict=True):
        valid = np.flatnonzero(row >= 0)
        opts = []
        for n in range(len(valid), 2, -1):
            for cols in combinations(valid, n):
                keys = {(c, row[c]) for c in cols}
                reward = n - 1.5 - 0.5 * np.sum((dist[list(cols)] / 1.5) ** 2)
                opts.append((keys, reward))
        options.append(opts + [(set(), 0.0)])
    best = -1.0
    result = np.full_like(ids, -1)

    def visit(k, used, total, choice):
        nonlocal best
        if k == len(ids):
            if total > best:
                best = total
                result.fill(-1)
                for i, keys in enumerate(choice):
                    for c, j in keys:
                        result[i, c] = j
            return
        for keys, value in options[k]:
            if used.isdisjoint(keys):
                visit(k + 1, used | keys, total + value, choice + [keys])

    visit(0, set(), 0.0, [])
    return result


def allocate(pred, uv, joint=True, check=None):
    """Drop impossible claims, then resolve shared claims across cameras."""
    ids = np.full(pred.shape[:2], -1, int)
    dist = np.empty(ids.shape)
    for c, data in enumerate(uv):
        d, j = cKDTree(data).query(pred[:, c], distance_upper_bound=1.5)
        ids[:, c] = np.where(np.isfinite(d), j, -1)
        dist[:, c] = d
    ids[(ids >= 0).sum(1) < 3] = -1
    out = ids.copy()
    edges = {}
    for c, data in enumerate(uv):
        rows = np.flatnonzero(ids[:, c] >= 0)
        counts = np.bincount(ids[rows, c], minlength=len(data))
        rows = rows[counts[ids[rows, c]] > 1]
        winners = {}
        for i in rows[np.argsort(dist[rows, c], kind="stable")]:
            j = ids[i, c]
            if j in winners:
                out[i, c] = -1
                if joint:
                    k = winners[j]
                    edges.setdefault(i, set()).add(k)
                    edges.setdefault(k, set()).add(i)
            else:
                winners[j] = i
    original = out.copy()
    groups = []
    while edges:
        todo = {next(iter(edges))}
        group = set()
        while todo:
            i = todo.pop()
            group.add(i)
            todo.update(edges.pop(i) - group)
        if len(group) <= 5:
            r = sorted(group, key=lambda i: tuple(pred[i].ravel()))
            out[r] = solve(ids[r], dist[r])
            groups.append(r)
    if check and groups:
        changed = np.flatnonzero(((out >= 0).sum(1) >= 3) & (out != original).any(1))
        if len(changed):
            bad = set(changed[~check(out[changed], uv)])
            for r in groups:
                if not bad.isdisjoint(r):
                    out[r] = original[r]
    return out


def consistent(ids, uv, cs, cp, limit=0.5):
    """Require every assigned peak to be close to the measured ray fit."""
    from .motion_stereo import project
    from .skip_track import intersect

    px = project(intersect(ids, uv, cs, cp), cs, cp)
    ok = np.ones(len(ids), bool)
    for c, data in enumerate(uv):
        m = ids[:, c] >= 0
        ok[m] &= np.linalg.norm(px[m, c] - data[ids[m, c]], axis=1) <= limit
    return ok
