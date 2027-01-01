"""Separate short test_STB blocks outside the six development windows."""

import sys
from pathlib import Path

import pandas as pd

from .comparison import truth
from .delay_data import build
from .directional_control import run
from .link_ledger import BLOCKS

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    blocks = {52: 7, 72: 5, 91: 9}
    frames = [t for a, n in blocks.items() for t in range(a, a + n)]
    assert set(frames).isdisjoint(t for a in BLOCKS for t in range(a, a + 13))
    build(root, root / "stream.zarr", frames)
    gt = truth()
    rows = [v for a, n in blocks.items() for v in run(root, gt, a, root.name, n)]
    pd.DataFrame(rows).to_csv(root / "outside.csv", index=False)
