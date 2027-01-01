"""Compare correct-link sets to Stage 12 and check reversal."""

import sys
from pathlib import Path

import pandas as pd

from .comparison import truth
from .extension_depth import signature
from .link_ledger import BLOCKS, stage10
from .predict_retry import measure_gap
from .tracklet_extension import extend


def run(root, gt, first, folder, length=None):
    x, links, uv, own, cs, cp, r, *_ = stage10(root, 0, first, folder, length=length)
    rev = [(len(x) - 1 - u, j, len(x) - 1 - t, i) for t, i, u, j in links]
    cases = {
        "normal": {},
        "covariance": dict(direction="covariance"),
        "iso60": dict(tol=0.060),
        "iso65": dict(tol=0.065),
        "iso70": dict(tol=0.070),
        "next3": dict(direction="next3"),
    }
    for mode, opts in cases.items():
        y, out, ids, added = extend(x, links, uv, own, cs, cp, r, rounds=4, **opts)
        if "direction" in opts:
            _, back, ob, ab = extend(
                x[::-1], rev, uv[::-1], own[::-1], cs, cp, r, rounds=4, **opts
            )
            assert signature(x, out, ids, added) == signature(
                x[::-1], back, ob, ab, True
            )
        good, (sw, miss) = measure_gap(gt, y, out, first)
        if mode == "normal":
            ref = good
        row = dict(
            first=first,
            mode=mode,
            correct=len(good),
            lost=len(ref - good),
            gained=len(good - ref),
            switches=sw,
            unknown=miss,
        )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for first, folder in BLOCKS.items():
        rows.extend(run(root, gt, first, folder))
        pd.DataFrame(rows).to_csv(root / "control.csv", index=False)
