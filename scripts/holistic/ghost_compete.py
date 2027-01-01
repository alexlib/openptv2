"""Allocate nearest detections jointly to small groups of competing time bridges."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def solve(ids, d, anchors=None):
    """Exact set packing within a bounded component. Each row may abstain."""
    options = []
    for row, dist in zip(ids, d, strict=True):
        valid = np.flatnonzero(row >= 0)
        opts = []
        for n in range(len(valid), 2, -1):
            for cols in combinations(valid, n):
                keys = {(c, row[c]) for c in cols}
                reward = n - 1.5 - 0.5 * np.sum((dist[list(cols)] / 1.5) ** 2)
                if anchors is not None:
                    keys.update(
                        (-1 - side, j) for side, j in enumerate(anchors[len(options)])
                    )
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
                        if c >= 0:
                            result[i, c] = j
            return
        for keys, value in options[k]:
            if used.isdisjoint(keys):
                visit(k + 1, used | keys, total + value, choice + [keys])

    visit(0, set(), 0.0, [])
    return result


def large_group(ids, dist, anchors):
    """Input is ordered by projected position, including for exact cost ties."""
    result = ids.copy()
    for c in range(ids.shape[1]):
        used = set()
        for i in np.argsort(dist[:, c], kind="stable"):
            j = ids[i, c]
            if j in used:
                result[i, c] = -1
            used.add(j)
    reward = np.where(result >= 0, 1 - 0.5 * (dist / 1.5) ** 2, 0).sum(axis=1)
    used = set()
    for i in np.argsort(-reward, kind="stable"):
        keys = set(enumerate(anchors[i]))
        if (result[i] >= 0).sum() < 3 or not used.isdisjoint(keys):
            result[i] = -1
        else:
            used.update(keys)
    return result


def allocate(pred, uv, joint=True, check=None, *, anchors=None):
    """Drop impossible claims, then resolve shared claims across cameras."""
    if anchors is not None and (not joint or check is not None):
        raise ValueError("Anchor conflicts require joint allocation without rollback")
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
    if anchors is not None:
        viable = np.flatnonzero(ids.max(axis=1) >= 0)
        for col in anchors.T:
            counts = np.bincount(col[viable])
            first = {}
            for i in viable[counts[col[viable]] > 1]:
                k = first.setdefault(col[i], i)
                if k != i:
                    edges.setdefault(i, set()).add(k)
                    edges.setdefault(k, set()).add(i)
    original = out.copy()
    groups = []
    while edges:
        todo = {next(iter(edges))}
        group = set()
        while todo:
            i = todo.pop()
            group.add(i)
            todo.update(edges.pop(i) - group)
        if anchors is not None:
            # Never resolve an indistinguishable tie by input order.
            keys = {i: tuple(pred[i].ravel()) for i in group}
            if len(set(keys.values())) != len(group):
                out[list(group)] = -1
                continue
            r = sorted(group, key=keys.get)
            solver = solve if len(r) <= 5 else large_group
            out[r] = solver(ids[r], dist[r], anchors[r])
        elif len(group) <= 5:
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
