"""Score reappearance of both true identities after a Stage 6 switch."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore

from .comparison import truth
from .delay_data import WINDOWS
from .metrics import _match


def run(root):
    gt = truth()
    extra = RunStore(root / "extra.zarr", mode="r")
    rows = []
    for first, folder in WINDOWS.items():
        s = RunStore(root.parent / folder / "stream.zarr", mode="r")
        df = pd.read_csv(root.parent / "flank7b" / f"0_{first}.csv")
        labels = {}
        present = {}
        for t in range(-6, 19):
            x, _ = (s if 0 <= t <= 12 else extra).read_correspondences(first + t)
            m = gt["frame"] == first + t + 1
            k = _match(x, gt["pos_mm"][m], 0.03)
            labels[t] = np.where(k >= 0, gt["particle_id"][m][k], -1)
            present[t] = set(labels[t])
        for r in df[df.status == "switch"].itertuples():
            t = r.t
            a, b = labels[t][r.i], labels[t + 2][r.j]
            assert min(a, b) >= 0 and a != b
            pair = {a, b}
            for h in [2, 4, 6]:
                left = any(pair <= present[t - d] for d in range(1, h + 1))
                right = any(pair <= present[t + 2 + d] for d in range(1, h + 1))
                anchors = all(
                    any(pair <= present[u + step * d] for d in range(2, h + 1, 2))
                    for u, step in [(t, -1), (t + 2, 1)]
                )
                rows.append(
                    dict(
                        first=first,
                        horizon=h,
                        cases=1,
                        left=left,
                        right=right,
                        both=left and right,
                        either=left or right,
                        anchor_both=anchors,
                    )
                )
    out = pd.DataFrame(rows).groupby(["first", "horizon"]).sum()
    print(out.groupby("horizon").sum())
    out.to_csv(root / "separation.csv")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
