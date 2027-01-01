"""Compare complete measured bridges to four-round extension."""

import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from .comparison import truth
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .predict_retry import measure_gap
from .stream_replay import segments
from .tracklet_extension import extend


def run(root, gt, seq, first, folder, n=None, tol=0.05):
    x, links, uv, own, cs, cp, r, *_ = stage10(root, seq, first, folder, length=n)
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    start = perf_counter()
    _, edges, _ = list(gaps(y, out, r))[-1]
    z, graph, done, stats = measured(y, out, uv, ids, cs, cp, r, edges, tol)
    ms = 1000 * (perf_counter() - start)

    def rev(a):
        return len(y) - 1 - a[0], a[1]

    bz, bg, back, _ = measured(
        y[::-1],
        [(len(y) - 1 - u, j, len(y) - 1 - t, i) for t, i, u, j in out],
        uv[::-1],
        ids[::-1],
        cs,
        cp,
        r,
        {(rev(b), rev(a)) for a, b in edges},
        tol,
    )
    assert done == {(rev(b), rev(a)) for a, b in back}

    def physical(points, graph, reverse):
        def key(t, i):
            h = len(y) - 1 - t if reverse else t
            return (h, i if i < len(y[h]) else tuple(points[t][i]))

        return {
            (key(u, j), key(t, i)) if reverse else (key(t, i), key(u, j))
            for t, i, u, j in graph[len(out) :]
        }

    assert physical(z, graph, False) == physical(bz, bg, True)
    row = dict(
        ms=ms,
        seq=seq,
        first=first,
        frames=len(y),
        joins=len(edges),
        complete=len(done),
        links=sum(len(g) - 1 for g in segments(graph)),
        **stats,
    )
    if not seq:
        base, _ = measure_gap(gt, y, out, first)
        good, (sw, miss) = measure_gap(gt, z, graph, first)
        row.update(
            correct=len(good),
            gained=len(good - base),
            lost=len(base - good),
            switches=sw,
            unknown=miss,
        )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    tight = "tight" in sys.argv[2:]
    rows = []
    for args in (
        [(0, t, f) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [(s, t, f) for t, f in [(1, "band46"), (53, "stereo46")] for s in (6, 7)]
    ):
        rows.append(run(root, gt, *args, tol=0.025 if tight else 0.05))
        pd.DataFrame(rows).to_csv(
            root / ("tight.csv" if tight else "measured.csv"), index=False
        )
