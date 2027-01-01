"""Repeat wall timing in reverse order and verify identical link counts."""

import sys
from pathlib import Path

import pandas as pd

from .promotion_run import run

if __name__ == "__main__":
    src = Path(sys.argv[1]).resolve()
    root = src.with_name(src.name + "_repeat")
    root.mkdir()
    results = []
    for row in pd.read_csv(src / "runs.csv").iloc[::-1].itertuples():
        stats = run(root, row.seq, row.mode, first=1)
        assert stats["links"] == row.links
        results.append(stats)
        pd.DataFrame(results).to_csv(root / "repeat.csv", index=False)
