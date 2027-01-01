"""One-frame diagnostic on blind projections. No pixel data enter tracking."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

OFFSETS = np.array([[0, 0], [8, 0], [-8, 0], [0, 8], [0, -8]])


def contrast(image, xy):
    # Pixel centers are at half-integers. Require a common valid footprint.
    center = np.floor(xy).astype(int)
    ok = ((center >= 11) & (center < np.array(image.shape[::-1]) - 11)).all(1)
    result = np.full((len(xy), len(OFFSETS)), np.nan)
    if not ok.any():
        return result
    x, y = np.moveaxis(center[ok, None] + OFFSETS, -1, 0)
    grid = np.arange(-3, 4)
    patch = image[y[:, :, None, None] + grid[:, None], x[:, :, None, None] + grid]
    ring = np.maximum(abs(grid[:, None]), abs(grid)) == 3
    result[ok] = patch[:, :, 2:5, 2:5].mean((2, 3)) - np.median(
        patch[:, :, ring], axis=-1
    )
    return result


def audit(root, path):
    s, start, c = map(int, path.stem.split("_"))
    src = root.parent / "jet_cal" / ("conventional" if s == 6 else "sequence7")
    a = np.load(path)
    val = np.empty((len(a), 5))
    for t in range(45):
        rows = a[:, 1] == t
        with Image.open(src / f"img/cam{c}/{start + t:08d}.tif") as im:
            val[rows] = contrast(np.asarray(im), a[rows, 6:8])
    frame = pd.DataFrame(val, columns=["center", "east", "west", "south", "north"])
    frame["track"] = a[:, 0].astype(int)
    frame["valid"] = np.isfinite(val[:, 0])
    frame["new"] = a[:, 2]
    frame["zero"] = a[:, 11] > 1.5
    frame["wide"] = a[:, 11] > 3.0
    group = frame.groupby("track")
    out = group[["center", "east", "west", "south", "north"]].median()
    out["valid"] = group.valid.sum()
    out["length"] = group.size()
    out["new"] = group.new.first()
    out["zero"] = group.zero.all()
    out["wide"] = group.wide.all()
    for threshold in (3, 5, 10):
        for k, name in enumerate(["center", "east", "west", "south", "north"]):
            out[f"{name}{threshold}"] = (
                frame[name].gt(threshold).groupby(frame.track).sum()
            )
    return out.reset_index().assign(seq=s, first=start, omit=c)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    pd.concat([audit(root, p) for p in sorted(root.glob("*_*_*.npy"))]).to_csv(
        root / "contrast.csv", index=False
    )
