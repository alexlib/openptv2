"""Index a five-frame proposal graph once, then mask its unsupported windows."""

import numpy as np
from scipy.spatial import cKDTree


def unique_neighbor(a, b, size):
    lo = np.full(size, size)
    hi = np.full(size, -1)
    np.minimum.at(lo, a, b)
    np.maximum.at(hi, a, b)
    return hi, (hi < 0) | (hi == lo)


class Graph:
    def __init__(self, start, ids, pos):
        if not len(start):
            self.index = np.empty((0, 5), int)
            self.ids = np.empty((0, ids.shape[-1]), int)
            self.pos = np.empty((0, 3))
            self.t = np.empty(0, int)
            self.claims = []
            return
        t = start[:, None] + np.arange(5)
        # Sorting by time and target tuple reproduces the reference start order.
        keys = np.column_stack((t.ravel(), ids.reshape(t.size, -1)))
        order = np.lexsort(keys.T[::-1])
        diff = np.r_[True, (np.diff(keys[order], axis=0) != 0).any(1)]
        first = order[diff]
        self.t = t.ravel()[first]
        self.ids = keys[first, 1:]
        self.pos = pos.reshape(-1, 3)[first]
        self.index = np.empty_like(t)
        self.index.flat[order] = diff.cumsum() - 1
        self.claims = []
        for col in self.ids.T:
            i = np.flatnonzero(col >= 0)
            if len(i):
                key = self.t[i] * (col.max() + 1) + col[i]
                _, k, counts = np.unique(key, return_inverse=True, return_counts=True)
                self.claims.append((i, k, len(counts)))

    def assemble(self, keep=None):
        a = self.index if keep is None else self.index[keep]
        m = len(self.t)
        u, v = a[:, :-1].ravel(), a[:, 1:].ravel()
        nxt, right = unique_neighbor(u, v, m)
        prev, left = unique_neighbor(v, u, m)
        active = (nxt >= 0) | (prev >= 0)
        good = left & right & active
        for i, k, n in self.claims:
            count = np.bincount(k[active[i]], minlength=n)
            good[i] &= count[k] == 1
        start = np.flatnonzero(good & ((prev < 0) | ~good[prev]))
        used = np.zeros(m, bool)
        runs = []
        for i in start:
            path = []
            while i >= 0 and good[i]:
                path.append(i)
                i = nxt[i]
            if len(path) >= 5:
                used[path] = True
                runs.append(path)
        return used, runs

    def chains(self, runs):
        return [
            [(self.t[i], tuple(self.ids[i]), self.pos[i]) for i in path]
            for path in runs
        ]

    def select(self, used, px, uv, weak, jet):
        # Only unprotected windows built with the same pair can be discarded.
        unused = (self.ids[self.index] < 0).all(1)
        candidate = (unused.sum(1) == self.ids.shape[1] - 2) & ~used[self.index].any(1)
        limit = [2293, 1709] if jet else [1013, 1013]
        inside = ((px >= 11) & (px < limit)).all((1, 3))
        candidate &= ~(unused & ~inside).any(1)
        rows = np.flatnonzero(candidate)
        # Identical nodes in overlapping windows need just one lookup per camera.
        flat = self.index[rows].ravel()
        node, first = np.unique(flat, return_index=True)
        supported = np.zeros(len(self.t), bool)
        p = px[rows].reshape(-1, self.ids.shape[1], 2)[first]
        for t in np.unique(self.t[node]):
            for c in range(self.ids.shape[1]):
                ix = np.flatnonzero(
                    (self.t[node] == t) & (self.ids[node, c] < 0) & ~supported[node]
                )
                if len(ix):
                    data = np.vstack((uv[t][c], weak[t][c]))
                    supported[node[ix]] = (
                        cKDTree(
                            data, leafsize=64, balanced_tree=False, compact_nodes=False
                        ).query(
                            p[ix, c], distance_upper_bound=np.nextafter(1.5, np.inf)
                        )[0]
                        <= 1.5
                    )
        keep = ~candidate
        keep[rows] = supported[self.index[rows]].any(1)
        return keep
