"""Link track fragments across unresolved intervals with a rejection option."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def select(costs, margin=0.15):
    """Minimum-cost matching with unit rejection cost. Abstain on near ties."""
    adj = {}
    for a, b in costs:
        adj.setdefault((0, a), set()).add((1, b))
        adj.setdefault((1, b), set()).add((0, a))
    chosen = set()
    groups = ambiguous = 0
    while adj:
        queue = [next(iter(adj))]
        seen = set()
        while queue:
            k = queue.pop()
            if k in seen:
                continue
            seen.add(k)
            queue.extend(adj.pop(k))
        left = sorted(k for side, k in seen if not side)
        right = sorted(k for side, k in seen if side)
        if len(seen) > 2:
            groups += 1
        if len(seen) > 24:
            ambiguous += 1
            continue
        mat = np.ones((len(left), len(right) + len(left)))
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                mat[i, j] = costs.get((a, b), 2)
        ii, jj = linear_sum_assignment(mat)
        best = mat[ii, jj].sum()
        for i, j in zip(ii, jj, strict=True):
            if j >= len(right):
                continue
            alt = mat.copy()
            alt[i, j] = 2
            if alt[linear_sum_assignment(alt)].sum() - best > margin:
                chosen.add((left[i], right[j]))
            else:
                ambiguous += 1
    return chosen, groups, ambiguous


def candidates(x, links, radius):
    nxt = {(t, i): (u, j) for t, i, u, j in links}
    prev = {v: k for k, v in nxt.items()}

    def ends(inside, outside):
        rows = [[] for _ in x]
        for t, i in inside.keys() - outside.keys():
            p = inside[t, i]
            if p in inside:
                u, k = inside[p]
                rows[t].append((i, (x[t][i] - x[u][k]) / (t - u)))
        return rows

    left = ends(prev, nxt)
    right = ends(nxt, prev)
    for t, aa in enumerate(left):
        if not aa:
            continue
        a = np.array([i for i, _ in aa])
        v = np.array([z for _, z in aa])
        p = x[t][a]
        for u in range(t + 2, min(t + 6, len(x))):
            bb = right[u]
            if not bb:
                continue
            b = np.array([i for i, _ in bb])
            w = np.array([z for _, z in bb])
            q = x[u][b]
            dt = u - t
            gate = radius * 0.06 * dt
            graph = cKDTree(p + v * dt / 2).sparse_distance_matrix(
                cKDTree(q - w * dt / 2), gate, output_type="coo_matrix"
            )
            i, j = graph.row, graph.col
            delta = q[j] - p[i]
            mismatch = np.linalg.norm(v[i] - w[j], axis=1) * dt / 2
            error = np.maximum(
                np.linalg.norm(delta - v[i] * dt, axis=1),
                np.linalg.norm(delta - w[j] * dt, axis=1),
            )
            curved = np.hypot(graph.data, 0.5 * mismatch)
            for h in np.flatnonzero(np.linalg.norm(delta, axis=1) < radius * 0.5 * dt):
                yield ((t, a[i[h]]), (u, b[j[h]])), error[h] / gate, curved[h] / gate


def gaps(x, links, radius):
    rows = list(candidates(x, links, radius))
    for k, name in enumerate(("linear", "curved"), 1):
        costs = {v[0]: v[k] for v in rows if v[k] < 1}
        chosen, groups, abstain = select(costs)
        yield name, chosen, dict(candidates=len(costs), groups=groups, abstain=abstain)
