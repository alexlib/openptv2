"""Same tracker configuration and output, two jet intervals of 45 frames."""

import sys
from pathlib import Path

import pandas as pd

from .skip_track import run

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    paths = [root.with_name(root.name + s) for s in ("_dense", "_alternate")]
    for path in paths:
        path.mkdir()
    rows = []
    for seq in (6, 7):
        for skip in [False, True] if seq == 6 else [True, False]:
            row = run(paths[skip], seq, 1, skip)
            rows.append(dict(skip=skip, **row))
            pd.DataFrame(rows).to_csv(root / "paired.csv", index=False)
