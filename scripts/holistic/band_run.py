"""Predefined gate on jet frames 1–46. Equal seed budgets except at edges."""

import sys
from pathlib import Path

import pandas as pd

from .promotion_run import run

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    rows = []
    for seq in (6, 7):
        modes = ["top", "band", "stable", "all", "strong"]
        for mode in modes if seq == 6 else modes[::-1]:
            rows.append(run(root, seq, mode, first=1))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(root / "runs.csv", index=False)
