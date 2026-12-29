"""Exploratory check of intensity maxima in held-out jet images."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def peak(image, u, v):
    x, y = int(np.floor(u)), int(np.floor(v))
    if min(x, y, image.shape[1] - 1 - x, image.shape[0] - 1 - y) < 7:
        return np.nan
    patch = image[y - 7 : y + 8, x - 7 : x + 8].astype(float)
    core = patch[6:9, 6:9].max()
    if core < patch[5:10, 5:10].max():
        return 0.0
    return core - np.median(patch)


def run(root):
    @lru_cache(maxsize=6)
    def image(seq, t, c):
        folder = "conventional" if seq == 6 else "sequence7"
        with Image.open(
            root.parent.parent / "jet_cal" / folder / "img" / f"cam{c}" / f"{t:08}.tif"
        ) as file:
            return np.asarray(file)

    rows = []
    for r in pd.read_csv(root / "jet_swaps.csv").itertuples():
        img = image(r.seq, r.t, r.held)
        other = image(r.seq, r.t + 10 if r.t <= 88 else r.t - 10, r.held)
        rings = [
            peak(img, r.u + 8 * np.cos(a), r.v + 8 * np.sin(a))
            for a in np.arange(16) * np.pi / 8
        ]
        rows.append(
            dict(
                seq=r.seq,
                t=r.t,
                held=r.held,
                method=r.method,
                shared=r.shared,
                hit=r.after <= 1,
                old=peak(img, r.old_u, r.old_v),
                new=peak(img, r.u, r.v),
                lag=peak(other, r.u, r.v),
                ring=np.nanmean(
                    [float(z >= 20) if np.isfinite(z) else np.nan for z in rings]
                ),
            )
        )
    data = pd.DataFrame(rows)
    data.to_csv(root / "swap_pixels.csv", index=False)
    print(data.isna().sum())
    for k, g in data.groupby(["seq", "method", "hit"]):
        print(k, len(g), (g[["old", "new", "lag"]] >= 20).sum().to_list(), g.ring.sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
