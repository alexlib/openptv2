"""Leave one recording out. Fit on faint spots, independent of narrow peak tests."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .volume_field import UV, XYZ, D, polynomial


def wide(img, u, v):
    x, y = int(u), int(v)
    a = img[y - 12 : y + 13, x - 12 : x + 13]
    if a.shape != (25, 25) or a.max() == 255:
        return None
    bg = np.median(a)
    search = a[7:18, 7:18]
    j, i = np.unravel_index(search.argmax(), search.shape)
    if float(search[j, i]) - bg < 20 or i in (0, 10) or j in (0, 10):
        return None
    w = np.maximum(0, a[j + 3 : j + 12, i + 3 : i + 12].astype(float) - bg - 5)
    yy, xx = np.indices(w.shape)
    return np.array(
        [x + i - 8.5 + (w * xx).sum() / w.sum(), y + j - 8.5 + (w * yy).sum() / w.sum()]
    )


def run(root):
    a = pd.read_csv(root / "windows.csv").query("cam==2 and dist>3").copy()
    for (seq, t), g in a.groupby(["seq", "t"]):
        path = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        with Image.open(path / "img" / f"cam2/{int(t):08d}.tif") as im:
            img = np.asarray(im)
        for r in g.itertuples():
            spot = wide(img, r.u, r.v)
            if spot is not None:
                a.loc[r.Index, D] = spot - [r.u, r.v]
    a = a.dropna(subset=D)
    rows = []
    for seq in (6, 7):
        test = a[a.seq == seq]
        train = a[a.seq != seq]
        d = train[D].values
        predictors = dict(
            raw=np.zeros((len(test), 2)),
            strong=test[["strong_u", "strong_v"]].values,
            constant=np.tile(np.median(d, axis=0), (len(test), 1)),
            image=polynomial(train[UV].values, d, test[UV].values),
            volume=polynomial(train[XYZ].values, d, test[XYZ].values),
        )
        out = test[["seq", "t", "track", *D]].copy()
        for name, p in predictors.items():
            out[name] = np.linalg.norm(test[D].values - p, axis=1)
        rows.append(out)
    result = pd.concat(rows)
    print(
        result.groupby("seq")[
            ["raw", "strong", "constant", "image", "volume"]
        ].quantile([0.5, 0.9])
    )
    g = result.groupby(["seq", "track"])[["raw", "volume", "image"]].median()
    print((g.volume < g.raw).groupby("seq").agg(["sum", "size"]))
    print(result.groupby("seq").size())
    result.to_csv(root / "faint.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
