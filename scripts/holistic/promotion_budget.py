"""Cap promotion at 600 additional peaks per camera and interior frame."""

import sys
from pathlib import Path

import pandas as pd

from .promotion_run import run

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for seq in [6, 7]:
        for mode in ["top", "stable"] if seq == 6 else ["stable", "top"]:
            rows.append(run(root, seq, mode))
            pd.DataFrame(rows).to_csv(root / "budget.csv", index=False)
