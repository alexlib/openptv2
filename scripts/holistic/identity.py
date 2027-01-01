"""Simultaneous local comparisons of retaining, joining and exchanging track ends."""

import numpy as np
from scipy.spatial import cKDTree


def proposals(x, links, radius):
    nxt = [np.full(len(v), -1, int) for v in x]
    prev = [np.full(len(v), -1, int) for v in x]
    for t, i, u, j in links:
        assert u == t + 1 and nxt[t][i] < 0 and prev[u][j] < 0
        nxt[t][i] = j
        prev[u][j] = i
    for t in range(1, len(x) - 2):
        u = t + 1
        a = np.flatnonzero(prev[t] >= 0)
        b = np.flatnonzero(nxt[u] >= 0)
        if not len(a) or not len(b):
            continue
        l = x[t][a]
        r = x[u][b]
        left = 2 * l - x[t - 1][prev[t][a]]
        right = 2 * r - x[u + 1][nxt[u][b]]
        # Search the midpoint between the two times in both directions.
        dist = cKDTree((l + left) / 2).sparse_distance_matrix(
            cKDTree((r + right) / 2), radius * 0.10, output_type="coo_matrix"
        )
        i = a[dist.row]
        j = b[dist.col]

        def score(i, j):
            jump = x[u][j] - x[t][i]
            p = x[t][i] - x[t - 1][prev[t][i]]
            q = x[u + 1][nxt[u][j]] - x[u][j]
            return (
                np.maximum(
                    np.linalg.norm(jump - p, axis=1), np.linalg.norm(jump - q, axis=1)
                )
                / radius
            )

        take = (
            (nxt[t][i] != j)
            & (np.linalg.norm(x[t][i] - x[u][j], axis=1) < radius * 0.5)
            & (score(i, j) < 0.10)
        )
        i = i[take]
        j = j[take]
        for h, k, v in zip(i, j, score(i, j), strict=True):
            old = nxt[t][h]
            other = prev[u][k]
            edge = (t, h, u, k)
            if old < 0 and other < 0:
                yield "join", v, (), (edge,)
            elif (
                old >= 0
                and other >= 0
                and h < other
                and prev[t][other] >= 0
                and nxt[u][old] >= 0
            ):
                if np.linalg.norm(x[t][other] - x[u][old]) >= radius * 0.5:
                    continue
                orig = score(np.array([h, other]), np.array([old, k]))
                alt = score(np.array([h, other]), np.array([k, old]))
                if alt.max() < 0.10 and alt.max() < 0.5 * orig.min():
                    yield (
                        "swap",
                        alt.max(),
                        ((t, h, u, old), (t, other, u, k)),
                        (edge, (t, other, u, old)),
                    )


def resolve(links, options, limit):
    # Abstain on overlapping proposals, including adjacent boundary changes.
    counts = {}
    items = []
    for kind, cost, old, new in options:
        if cost >= limit:
            continue
        nodes = {(t, i) for t, i, _, _ in new} | {(u, j) for _, _, u, j in new}
        for n in nodes:
            counts[n] = counts.get(n, 0) + 1
        items.append((nodes, kind, old, new))
    remove = set()
    add = []
    stats = dict(join=0, swap=0, ambiguous=0)
    for nodes, kind, old, new in items:
        if any(counts[n] > 1 for n in nodes):
            stats["ambiguous"] += 1
            continue
        stats[kind] += 1
        remove.update(old)
        add.extend(new)
    return [e for e in links if e not in remove] + add, stats
