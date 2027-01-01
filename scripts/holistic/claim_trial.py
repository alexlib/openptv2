"""Audit whether claims blocking each gap involve tracked observations."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .motion_stereo import project
from .tracklet_extension import extend


def run(root, seq, first, folder, n=None):
    x, links, uv, own, cs, cp, r, *_ = stage10(root, seq, first, folder, length=n)
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    audit = {}
    _, graph, done, _ = measured(y, out, uv, ids, cs, cp, r, edges, 0.025, audit)
    busy = [np.zeros(len(v), bool) for v in y]
    for t, i, u, j in graph:
        if i < len(y[t]):
            busy[t][i] = True
        if j < len(y[u]):
            busy[u][j] = True
    queries = [[] for _ in y]
    eligible = Counter()
    for a, b in edges - done:
        t, i = a
        u, j = b
        for h in range(t + 1, u):
            if audit[(a, b), h][0] == "claimed":
                queries[h].append(
                    ((a, b), ((u - h) * y[t][i] + (h - t) * y[u][j]) / (u - t))
                )
            elif audit[(a, b), h][0] not in ("fit", "isolated"):
                eligible[a, b] = -1
    counts = Counter()
    for h, batch in enumerate(queries):
        if not batch:
            continue
        keys, p = zip(*batch, strict=True)
        px = project(np.array(p), cs, cp)
        views = np.zeros(len(keys), int)
        for c, data in enumerate(uv[h]):
            free = np.ones(len(data), bool)
            v = ids[h][busy[h], c]
            free[v[v >= 0]] = False
            views += cKDTree(data[free]).query(px[:, c])[0] < 1
        for k, v in zip(keys, views, strict=True):
            counts["idle_sufficient" if v >= 2 else "active_required"] += 1
            if v < 2:
                eligible[k] = -1
    return dict(
        seq=seq,
        first=first,
        frames=len(y),
        unresolved=len(edges - done),
        possible=len(edges - done) - len(eligible),
        **counts,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for args in (
        [(0, t, f) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [(s, t, f) for t, f in [(1, "band46"), (53, "stereo46")] for s in (6, 7)]
    ):
        rows.append(run(root, *args))
        pd.DataFrame(rows).fillna(0).to_csv(root / "claims.csv", index=False)
