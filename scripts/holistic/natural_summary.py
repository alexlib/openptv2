"""Aggregate shadow trials without exporting individual detections."""

import re
import sys
from pathlib import Path

import pandas as pd

from .link_ledger import BLOCKS
from .natural_flux import EXTRA


def summarize(root):
    keys = [(0, t, -1) for t in [*BLOCKS, *EXTRA]] + [
        (s, t, c) for s in (6, 7) for t in (1, 53) for c in range(4)
    ]
    counts = {}
    for line in (root / "run.log").read_text().splitlines():
        if re.fullmatch(r"[067] [0-9]+ -?[0-3] [0-9]+", line):
            seq, start, omit, n = map(int, line.split())
            counts[seq, start, omit] = n
    for s, t, c in keys:
        path = root / f"pair_{s}_{t}_{c}.csv"
        row = dict(seq=s, first=t, omit=c, contests=0)
        if path.exists():
            d = pd.read_csv(path)
            row.update(
                contests=len(d),
                usable=(d.n > 0).sum(),
                shared=d.shared.sum(),
                unknown=(d.stay < 0).sum(),
                stay_better=(d.stay > d.swap).sum(),
                swap_better=(d.stay < d.swap).sum(),
            )
            for method in ["geo", "motion", "solo", "joint", "change", "combined"]:
                row[method] = (d[method] > 0).sum()
                row[method + "_ties"] = (d[method] == 0).sum()
        assert row["contests"] == counts[s, t, c]
        yield row


if __name__ == "__main__":
    print(
        pd.DataFrame(summarize(Path(sys.argv[1])))
        .fillna(0)
        .astype(int)
        .to_csv(index=False),
        end="",
    )
