"""Serial reference timings for frames 53 through 97."""

import sys
from pathlib import Path

from .jet_stb import setup
from .stream_wall import run

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for seq in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        setup(
            src,
            root / f"lpt{seq}",
            Path(sys.argv[2]).resolve(),
            97,
            130,
            first=53,
            fps=100 if seq == 6 else 150,
        )
        print(run(root, seq, "baseline", stop=98), flush=True)
