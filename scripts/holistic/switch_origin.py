"""Trace switch changes to old edges, new edges and rematching."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .comparison import truth
from .link_ledger import stage10
from .metrics import _match
from .stream_replay import segments
from .tracklet_extension import extend


def audit(root, gt, first, length):
    x, links, uv, own, cs, cp, r, *_ = stage10(root, 0, first, root.name, length=length)
    for name, opts in [
        ("normal", {}),
        ("covariance", dict(direction="covariance")),
        ("iso65", dict(tol=0.065)),
    ]:
        y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4, **opts)
        labels = []
        for t, v in enumerate(y):
            sel = gt["frame"] == first + 1 + t
            m = _match(v, gt["pos_mm"][sel], 0.03)
            labels.append(np.where(m >= 0, gt["particle_id"][sel][m], -1))

        def key(t, i):
            return (t, i if i < len(x[t]) else tuple(ids[t][i]))

        def switched(t, i, u, j):
            a, b = labels[t][i], labels[u][j]
            return min(a, b) >= 0 and a != b

        raw = {(key(t, i), key(u, j)) for t, i, u, j in out if switched(t, i, u, j)}
        kept = {
            (key(t, i), key(u, j))
            for g in segments(out)
            for (t, i), (u, j) in zip(g, g[1:])
            if switched(t, i, u, j)
        }
        if name == "normal":
            baseline = kept
            old = raw
            edges = {(key(t, i), key(u, j)) for t, i, u, j in out}
        extra = kept - baseline
        yield dict(
            first=first,
            mode=name,
            kept=len(kept),
            raw=len(raw),
            lost=len(baseline - kept),
            promoted=len(extra & old),
            rematched=len((extra & edges) - old),
            new=len(extra - edges),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    d = pd.DataFrame(
        [row for f, n in [(52, 7), (72, 5), (91, 9)] for row in audit(root, gt, f, n)]
    )
    print(d)
    d.to_csv(root / "switches.csv", index=False)
