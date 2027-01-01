"""Confirm blind tracks with extra low-contrast peaks, preserving old reservations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from .faint_audit import OFFSETS
from .stream_peaks import Raster, points
from .stream_stereo import exclusive


def check(root, path):
    s, first, c = map(int, path.stem.split("_"))
    src = root.parent / "jet_cal" / ("conventional" if s == 6 else "sequence7")
    a = np.load(path)
    detector = Raster(root.parent / "loc_all/peaks.so", 2304, 1720, 0, 7, wide=True)
    matched = np.zeros((len(a), len(OFFSETS) + 1), int)
    nearest = np.empty(len(a))
    counts = []
    for t in range(45):
        with Image.open(src / f"img/cam{c}/{first + t:08d}.tif") as im:
            detector.push(np.asarray(im))
        rec, lost = detector.finish()
        assert not lost
        weak = (rec["peak"] < 55) | (rec["peak"].astype(int) - rec["bg"] < 15)
        counts.append((len(rec), weak.sum()))
        uv = points(rec[weak], True)
        rows = np.flatnonzero(a[:, 1] == t)
        nearest[rows] = cKDTree(points(rec, True)).query(a[rows, 6:8])[0]
        old = rows[a[rows, 2] == 0]
        new = rows[a[rows, 2] == 1]
        free = np.ones(len(uv), bool)
        free[exclusive(a[old, 6:8], uv, 1.5)[:, 1]] = False
        for j, offset in enumerate(OFFSETS):
            idx = exclusive(a[new, 6:8] + offset, uv[free], 1.5)[:, 0]
            matched[new[idx], j] = 1
        earlier = np.flatnonzero((a[:, 1] == (t - 9) % 45) & (a[:, 2] == 1))
        idx = exclusive(a[earlier, 6:8], uv[free], 1.5)[:, 0]
        matched[earlier[idx], -1] = 1
    assert np.all(nearest <= a[:, 11] + 1e-6)
    np.save(root / ("distance" + path.stem.replace("_", "-")), nearest)
    new = a[:, 2] == 1
    frame = pd.DataFrame(
        matched[new], columns=["center", "east", "west", "south", "north", "time9"]
    )
    xy = a[new, 6:8]
    frame["inside"] = ((xy >= [3, 3]) & (xy < [2301, 1717])).all(1)
    frame["raw"] = ((xy >= 0) & (xy < [2304, 1720])).all(1)
    frame["track"] = a[new, 0].astype(int)
    return frame.groupby("track").sum().reset_index().assign(
        seq=s, first=first, omit=c
    ), np.array(counts)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = []
    counts = []
    for p in sorted(root.glob("*_*_*.npy")):
        d, n = check(root, p)
        rows.append(d)
        counts.append(
            [*map(int, p.stem.split("_")), n[:, 0].sum(), n[:, 1].sum(), n[:, 0].max()]
        )
    pd.concat(rows).to_csv(root / "weak.csv", index=False)
    pd.DataFrame(
        counts, columns=["seq", "first", "omit", "total", "extra", "max"]
    ).to_csv(root / "load.csv", index=False)
