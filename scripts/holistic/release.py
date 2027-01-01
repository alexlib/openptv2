"""Transactional reassignment from isolated points to complete measured gaps."""

import numpy as np
from scipy.spatial import cKDTree

from .gap_measure import measured
from .motion_stereo import project
from .skip_track import intersect


def eligible(edges, audit):
    return {
        e
        for e in edges
        if all(
            audit[e, t][0] in ("fit", "isolated", "claimed")
            for t in range(e[0][0] + 1, e[1][0])
        )
    }


def release(x, links, uv, owners, cs, cp, r, edges, policy):
    # Work on copies. Isolated points that can themselves fill a gap stay reserved.
    if policy not in ("free", "replace", "retain"):
        raise ValueError(policy)
    busy = [np.zeros(len(v), bool) for v in x]
    for t, i, u, j in links:
        busy[t][i] = busy[u][j] = True
    queries = [[] for _ in x]
    for (t, i), (u, j) in edges:
        for h in range(t + 1, u):
            queries[h].append(((u - h) * x[t][i] + (h - t) * x[u][j]) / (u - t))
    tentative = [v.copy() for v in owners]
    for t, p in enumerate(queries):
        if not p or policy == "free":
            continue
        near = cKDTree(p).query(x[t])[0] < 0.05 * r
        provisional = ~(near | busy[t])
        if policy == "retain":
            provisional &= (owners[t] >= 0).sum(1) >= 3
        tentative[t][provisional] = -1
    claims = []
    y, out, done, _ = measured(
        x, links, uv, tentative, cs, cp, r, edges, 0.025, ownership=claims
    )
    # Trace each proposed chain to the points that would surrender targets.
    nxt = {(t, i): (u, j) for t, i, u, j in out[len(links) :]}
    proposals = {}
    for a, b in done:
        chain = [a]
        while chain[-1] != b:
            chain.append(nxt[chain[-1]])
        proposals[a, b] = chain
    revoked = {}
    for t, v in enumerate(owners):
        if len(y[t]) == len(x[t]):
            continue
        for c, col in enumerate(v.T):
            ix = np.flatnonzero((col >= 0) & (tentative[t][:, c] < 0))
            donor = dict(zip(col[ix], ix, strict=True))
            for k, j in enumerate(claims[t][len(v) :, c], len(v)):
                if j in donor:
                    revoked.setdefault((t, donor[j]), []).append((k, c))
    keep = set(done)
    affected = {v: e for e, chain in proposals.items() for v in chain[1:-1]}
    # Do not divide one donor between multiple chains.
    changes = {}
    for (t, i), matches in revoked.items():
        assert not busy[t][i]
        paths = {affected[t, k] for k, c in matches}
        if len(paths) > 1:
            keep -= paths
            continue
        ids = owners[t][i].copy()
        for k, c in matches:
            ids[c] = -1
        fit = None
        if (ids >= 0).sum() >= 2:
            pos = intersect(ids[None], uv[t], cs, cp)[0]
            if np.linalg.norm(pos - x[t][i]) < r * 0.025:
                pred = project(pos[None], cs, cp)[0]
                if all(
                    np.linalg.norm(pred[c] - uv[t][c][j]) < 1
                    for c, j in enumerate(ids)
                    if j >= 0
                ):
                    fit = pos
        e = next(iter(paths))
        if fit is None and policy == "retain":
            keep.discard(e)
        changes[t, i] = (e, fit, ids)
    new = [[] for _ in x]
    for e in sorted(keep):
        for t, i in proposals[e][1:-1]:
            if i >= len(x[t]):
                new[t].append(i)
    z = []
    own = []
    maps = []
    removed = []
    refit = []
    for t, v in enumerate(x):
        valid = np.ones(len(v), bool)
        pos = v.copy()
        ids = owners[t].copy()
        for (h, i), (e, fit, row) in changes.items():
            if h != t or e not in keep:
                continue
            if fit is None:
                valid[i] = False
                removed.append((t, i))
            else:
                refit.append((t, i))
                pos[i] = fit
                ids[i] = row
        take = np.r_[np.flatnonzero(valid), np.asarray(new[t], int)]
        mapping = np.full(len(y[t]), -1, int)
        mapping[take] = np.arange(len(take))
        maps.append(mapping)
        z.append(np.vstack((pos[valid], y[t][new[t]])))
        own.append(np.vstack((ids[valid], claims[t][new[t]])))
        for c, col in enumerate(own[-1].T):
            fresh = col[valid.sum() :]
            fresh = fresh[fresh >= 0]
            assert (
                len(fresh) == len(np.unique(fresh))
                and not np.intersect1d(col[: valid.sum()], fresh).size
            )
        assert np.array_equal(own[-1][mapping[: len(v)][busy[t]]], owners[t][busy[t]])

    def remap(t, i):
        j = maps[t][i]
        assert j >= 0
        return (t, j)

    graph = [(*remap(t, i), *remap(u, j)) for t, i, u, j in links]
    for e in sorted(keep):
        chain = proposals[e]
        graph.extend((*remap(*a), *remap(*b)) for a, b in zip(chain, chain[1:]))
    return z, graph, own, keep, removed, refit, [len(v) for v in new]
