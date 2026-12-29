"""Paired comparison and saturation audit for changed partners."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def run(root):
    results = []
    for seq in (1, 2, 6, 7):
        if seq <= 2:
            data = pd.read_csv(root / f"alignment{seq}.csv").query('model=="affine"')
        else:
            data = pd.read_csv(root / f"paths{seq}.csv").query("usable")
        for _, g in data.query("shared==1").groupby(
            ["t", "original"] + (["c"] if seq > 2 else [])
        ):
            g = g.set_index("kind")
            if not g.complete.all():
                continue
            r = g.loc["moving"]
            record = dict(
                seq=seq,
                t=r.t,
                original=r.original,
                held=r.c if seq > 2 else 1,
                detected=r.detected if seq > 2 else r.dist <= 1,
                center=r.center,
                side=r.side,
                ring=g.passed.filter(like="ring").sum(),
                **{
                    key: g.passed[key]
                    for key in ["moving", "old", "reverse", "stationary"]
                },
            )
            if seq > 2:
                folder = (
                    root.parent
                    / "jet_cal"
                    / ("conventional" if seq == 6 else "sequence7")
                )
                im = np.asarray(
                    Image.open(folder / "img" / f"cam{r.c}" / f"{int(r.t):08d}.tif")
                )
                x, y = int(r.u), int(r.v)
                record["core_max"] = im[y - 1 : y + 2, x - 1 : x + 2].max()
                record["near_max"] = im[y - 12 : y + 13, x - 12 : x + 13].max()
            results.append(record)
    df = pd.DataFrame(results)
    df.to_csv(root / "summary.csv", index=False)
    print(
        df.groupby("seq")[
            ["center", "moving", "old", "reverse", "stationary", "ring"]
        ].sum()
    )
    print(df.query("seq>2 and moving and not detected").to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
