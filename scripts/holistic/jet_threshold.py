"""Threshold sensitivity on the original Stage 25 interval."""

import sys
from pathlib import Path

from .fast_pipeline import run
from .jet_stb import setup

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for s in (6, 7):
        run(root, s, 53, 45, floor=130)
    for s in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if s == 6 else "sequence7")
        setup(
            src,
            root / f"lpt{s}",
            Path(sys.argv[2]).resolve(),
            97,
            90,
            first=53,
            fps=100 if s == 6 else 150,
        )
    for s in (6, 7):
        run(root, s, 53, 45, floor=90)
