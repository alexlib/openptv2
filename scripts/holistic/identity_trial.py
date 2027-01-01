"""Score local identity changes against the fixed four-round tracker."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .comparison import truth
from .identity import proposals, resolve
from .link_ledger import BLOCKS, stage10
from .predict_retry import measure_gap
from .stream_replay import segments
from .tracklet_extension import extend


def run(root, gt, seq, first, folder, n=None):
    x, links, uv, own, cs, cp, r, *_ = stage10(root, seq, first, folder, length=n)
    y, out, _, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    start = perf_counter()
    opts = list(proposals(y, out, r))
    elapsed = 1000 * (perf_counter() - start)

    def reverse(edges):
        return [(len(y) - 1 - u, j, len(y) - 1 - t, i) for t, i, u, j in edges]

    rev = reverse(out)
    back = list(proposals(y[::-1], rev, r))
    for limit in [0, 0.025, 0.05, 0.10]:
        edges, stats = resolve(out, opts, limit)
        assert set(edges) == set(reverse(resolve(rev, back, limit)[0]))
        gs = segments(edges)
        row = dict(
            seq=seq,
            first=first,
            frames=len(y),
            limit=limit,
            ms=elapsed,
            links=sum(len(g) - 1 for g in gs),
            long=sum(len(g) >= 20 for g in gs),
            **stats,
        )
        if not seq:
            good, (sw, miss) = measure_gap(gt, y, edges, first)
            if not limit:
                base = good
            row.update(
                correct=len(good),
                gained=len(good - base),
                lost=len(base - good),
                switches=sw,
                unknown=miss,
            )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for args in (
        [(0, t, f) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [(s, t, f) for t, f in [(1, "band46"), (53, "stereo46")] for s in (6, 7)]
    ):
        rows.extend(run(root, gt, *args))
        pd.DataFrame(rows).to_csv(root / "trial.csv", index=False)
