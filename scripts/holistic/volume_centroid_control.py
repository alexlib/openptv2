"""Remeasure camera 2 training spots with the same estimator as the faint sample."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .volume_faint import wide
from .volume_field import UV, XYZ, D, polynomial


def run(root):
    test = pd.read_csv(root / "faint.csv")
    a = pd.read_csv(root / "windows.csv").query("cam==2")
    test = test.merge(
        a[["seq", "track", "t", *XYZ]], on=["seq", "track", "t"], validate="one_to_one"
    )
    results = []
    for seq, folder in [(6, "conventional"), (7, "sequence7")]:
        g = pd.read_csv(root / f"jet{seq}.csv").query("cam==2 and t<=48").copy()
        offsets = []
        for t, block in g.groupby("t"):
            with Image.open(
                root.parent / "jet_cal" / folder / f"img/cam2/{int(t):08d}.tif"
            ) as f:
                img = np.asarray(f)
            for r in block.itertuples():
                spot = wide(img, r.u, r.v)
                if spot is not None:
                    offsets.append([r.Index, *(spot - [r.u, r.v])])
        measured = pd.DataFrame(offsets, columns=["i", "new_u", "new_v"]).set_index("i")
        common = g.join(measured).dropna()
        q = test[test.seq != seq]
        raw = common[D].values
        revised = common[["new_u", "new_v"]].values
        for name, d in [("standard", raw), ("remeasured", revised)]:
            p = polynomial(common[XYZ].values, d, q[XYZ].values)
            err = np.linalg.norm(q[D].values - p, axis=1)
            results.append(
                dict(
                    train=seq,
                    test=13 - seq,
                    method=name,
                    n=len(d),
                    du=np.median(d[:, 0]),
                    dv=np.median(d[:, 1]),
                    centroid_shift=np.median(np.linalg.norm(raw - revised, axis=1)),
                    error=np.median(err),
                )
            )
    out = pd.DataFrame(results)
    print(out)
    out.to_csv(root / "centroid_control.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
