"""Check reversal and score nested prefixes of one eight-round extension."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .comparison import truth
from .link_ledger import BLOCKS, stage10
from .predict_retry import measure_gap
from .stream_replay import segments
from .tracklet_extension import extend
from .tracklet_trial import evidence


def signature(x, graph, own, added, reverse=False):
    def key(t, i):
        return (
            len(x) - 1 - t if reverse else t,
            i if i < len(x[t]) else tuple(own[t][i]),
        )

    assert len(added) == len({key(t, i) for t, i, _ in added})
    for t, ids in enumerate(own):
        for col in ids.T:
            fresh = col[len(x[t]) :]
            fresh = fresh[fresh >= 0]
            assert not np.intersect1d(fresh, col[: len(x[t])]).size
            assert len(fresh) == len(np.unique(fresh))
    return {
        (key(u, j), key(t, i)) if reverse else (key(t, i), key(u, j))
        for t, i, u, j in graph[len(graph) - len(added) :]
    }


def run(root, gt, seq, first, folder, omit):
    x, links, uv, owners, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit
    )
    start = perf_counter()
    y, out, own, added = extend(x, links, uv, owners, cs, cp, r, rounds=8)
    ms = 1000 * (perf_counter() - start)
    rev = [(len(x) - 1 - u, j, len(x) - 1 - t, i) for t, i, u, j in links]
    _, back, ob, ab = extend(x[::-1], rev, uv[::-1], owners[::-1], cs, cp, r, rounds=8)
    assert signature(x, out, own, added) == signature(x[::-1], back, ob, ab, True)
    for depth in [0, 1, 2, 4, 8]:
        extra = [a for a in added if a[2] < depth]
        n = np.bincount([t for t, _, _ in extra], minlength=len(x))
        z = [v[: len(a) + k] for v, a, k in zip(y, x, n, strict=True)]
        g = out[: len(links) + len(extra)]
        row = dict(
            seq=seq,
            first=first,
            omit=omit,
            depth=depth,
            ms8=ms,
            added=len(extra),
            links=sum(len(p) - 1 for p in segments(g)),
        )
        if not seq:
            good, (sw, miss) = measure_gap(gt, z, g, first)
            if not depth:
                base = good
            row.update(
                correct=len(good), switches=sw, unknown=miss, lost=len(base - good)
            )
        if omit >= 0:
            row.update(evidence(x, z, extra, [v[omit] for v in data], allcs[omit], cp))
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for args in [(0, t, f, -1) for t, f in BLOCKS.items()] + [
        (s, t, f, c)
        for c in range(-1, 4)
        for t, f in [(1, "band46"), (53, "stereo46")]
        for s in (6, 7)
    ]:
        rows.extend(run(root, gt, *args))
        pd.DataFrame(rows).to_csv(root / "depth.csv", index=False)
