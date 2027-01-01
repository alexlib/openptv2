"""Stage 14 fixed-window comparison with the Stage 12 operating point."""

import sys
from pathlib import Path

import pandas as pd

from .comparison import truth
from .link_ledger import BLOCKS
from .tracklet_trial import trial

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    modes = sys.argv[2:]
    settings = [("base", dict(rounds=0)), ("normal", dict(rounds=4))]
    settings.extend(
        (m, dict(rounds=4, tol=0.065) if m == "iso65" else dict(rounds=4, direction=m))
        for m in modes
    )
    gt = truth()
    rows = []
    for args in [(0, t, f, -1) for t, f in BLOCKS.items()] + [
        (s, t, f, c)
        for c in range(-1, 4)
        for t, f in [(1, "band46"), (53, "stereo46")]
        for s in (6, 7)
    ]:
        rows.extend(trial(root, gt, *args, variants=settings))
        pd.DataFrame(rows).to_csv(root / (modes[0] + ".csv"), index=False)
