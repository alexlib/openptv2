"""Same frame agreement, using contiguous runs of five observations or more."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .jet_check import chains, lpt
from .stream_overlap import frames, groups, overlap


def compare(root):
    for seq in [6, 7]:
        folder = root / f"lpt{seq}"
        ref = lpt(folder, 44)
        ref[:, 1] += 52
        target = frames(chains(ref))
        for name, gs in [
            ("lpt", chains(ref)),
            ("v2", groups(root / f"wall{seq}_baseline.zarr", 53, 45)),
            ("v3", chains(np.load(root / f"tracks_{seq}_53_-1.npy"))),
        ]:
            yield dict(
                seq=seq,
                method=name,
                links=sum(len(g) - 1 for g in gs),
                common05=overlap(gs, target, 0.05),
                common10=overlap(gs, target, 0.1),
                shift=overlap(gs, target, 0.1, 1.0),
                lpt_seconds=json.loads((folder / "time.json").read_text())["wall"],
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    pd.DataFrame(compare(root)).to_csv(root / "compare.csv", index=False)
