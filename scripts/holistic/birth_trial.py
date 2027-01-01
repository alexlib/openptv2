"""Paired identity, point loss, and omitted camera tests."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import truth
from .gap_audit import score
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .mirror_birth import append, births
from .predict_retry import measure_gap
from .release import eligible, release
from .stream_replay import segments
from .stream_stereo import exclusive
from .tracklet_extension import extend


def run(root, gt, seq, first, folder, omit, n=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    audit = {}
    owners = []
    z, graph, done, _ = measured(
        y, out, uv, ids, cs, cp, r, edges, 0.025, audit, owners
    )
    options = eligible(edges - done, audit)
    v, g, o, *_ = release(z, graph, uv, owners, cs, cp, r, options, "replace")
    for limit in (None, 0.5):
        start = perf_counter()
        candidates = births(v, g, uv, o, cs, cp, r, limit)
        ms = 1000 * (perf_counter() - start)
        last = len(v) - 1
        back = births(
            v[::-1],
            [(last - u, j, last - t, i) for t, i, u, j in g],
            uv[::-1],
            o[::-1],
            cs,
            cp,
            r,
            limit,
        )

        def keys(items, reverse):
            def frame(t):
                return last - t if reverse else t

            return {
                (
                    frame(t),
                    i,
                    tuple(
                        sorted(
                            (frame(u), tuple(p), tuple(ids))
                            for u, (p, ids) in row.items()
                        )
                    ),
                )
                for t, i, row in items
            }

        assert keys(candidates, False) == keys(back, True)
        w, h = append(v, g, candidates)
        row = dict(
            seq=seq, first=first, omit=omit, limit=limit, count=len(candidates), ms=ms
        )
        if not seq:
            base, (a, b) = measure_gap(gt, v, g, first)
            test, (c, d) = measure_gap(gt, w, h, first)
            row.update(
                gain=len(test - base), loss=len(base - test), switch=c - a, miss=d - b
            )
        elif omit >= 0:
            hits = control = 0
            for t, (old, new) in enumerate(zip(v, w, strict=True)):
                if len(old) == len(new):
                    continue
                held = data[t][omit]
                px = project_pixels(new, allcs[omit], cp)
                free = np.ones(len(held), bool)
                free[exclusive(px[: len(old)], held, 1.5)[:, 1]] = False
                hits += len(exclusive(px[len(old) :], held[free], 1.5))
                control += len(exclusive(px[len(old) :] + [8, 0], held[free], 1.5))
            row.update(hits=hits, control=control)
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for args in (
        [(0, t, f, -1) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", -1, n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [
            (s, t, f, c)
            for c in range(-1, 4)
            for t, f in [(1, "band46"), (53, "stereo46")]
            for s in (6, 7)
        ]
    ):
        rows.extend(run(root, gt, *args))
        pd.DataFrame(rows).to_csv(
            root / "symmetric.csv",
            index=False,
        )
