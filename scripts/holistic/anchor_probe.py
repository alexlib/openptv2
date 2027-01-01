"""Depth and reprojection ablation with exact candidate pruning check."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .anchor_trial import assess, baseline
from .anchorless import add, paths, screen, windows
from .comparison import truth
from .link_ledger import BLOCKS
from .predict_retry import measure_gap
from .stream_stereo import exclusive


def run(root, gt, seq, first, folder, omit, n=None):
    v, g, uv, o, cs, cp, r, allcs, data = baseline(root, seq, first, folder, omit, n)
    original = list(windows(v, uv, o, cs, cp, r))
    pool = list(windows(v, uv, o, cs, cp, r, prune=True))

    def signature(rows):
        return {(t, ids.tobytes(), p.tobytes()) for t, ids, p in rows}

    assert signature(original) == signature(pool)
    bounds = (-25, 30) if seq else (-24.61, 24.61)
    for limit in (np.inf, 0.45, 0.2):
        views = 0
        proposals = screen(pool, uv, cs, cp, *bounds, limit=limit)
        chains = list(paths(proposals, views))
        w, h = add(v, g, chains)
        row = dict(
            seq=seq,
            first=first,
            omit=omit,
            limit=limit,
            raw=len(pool),
            kept=len(proposals),
            count=len(chains),
            points=sum(map(len, chains)),
            links=len(h) - len(g),
        )
        assess(
            row,
            chains,
            v,
            g,
            w,
            h,
            gt,
            first,
            seq,
            omit,
            data,
            allcs,
            cp,
            r,
            physics=False,
        )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for args in [(0, 13, BLOCKS[13], -1)] + [(6, 1, "band46", c) for c in (-1, 0, 2)]:
        rows.extend(run(root, gt, *args))
        pd.DataFrame(rows).to_csv(
            root / "probe.csv",
            index=False,
        )
