"""Extract candidate centroids without writing into the original run stores."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.storage import RunStore

from .jet_check import read


def centroid(img, u, v):
    x, y = int(u), int(v)
    a = img[y - 12 : y + 13, x - 12 : x + 13]
    if a.shape != (25, 25) or a.max() >= 255:
        return None
    background = np.median(a)
    b = a[8:17, 8:17].astype(float)
    j, i = np.unravel_index(b.argmax(), b.shape)
    if abs(i - 4) > 1 or abs(j - 4) > 1:
        return None
    w = np.maximum(b - background - 5, 0)
    if w.sum() == 0:
        return None
    yy, xx = np.indices(b.shape)
    return np.array(
        [x - 3.5 + (w * xx).sum() / w.sum(), y - 3.5 + (w * yy).sum() / w.sum()]
    )


def run(root):
    df = pd.read_csv(root / "pixels.csv")
    data = df.query(
        "run=='pose' and moving==True and distance>3 and near_max<255"
    ).dropna(subset=["reverse", "stationary", "ring"])
    results = []
    for seq in (1, 2):
        path = root / f"seq{seq}"
        baseline = root / f"baseline{seq}"
        old = RunStore(baseline / "res/run.zarr", mode="r")
        new = RunStore(path / "res/run.zarr", mode="r")
        for t in range(1, 101):
            for c in range(4):
                a, b = [
                    np.array([(p.x, p.y) for p in store.read_targets(c, t)])
                    for store in (old, new)
                ]
                np.testing.assert_array_equal(a, b)
        for (t, c), part in data[data.seq == seq].groupby(["t", "c"]):
            with Image.open(path / "img" / f"cam{c}" / f"{t:08d}.tif") as f:
                im = np.asarray(f)
            pts = cKDTree([(z.x, z.y) for z in new.read_targets(c, int(t))])
            used = []
            for r in part.itertuples():
                center = centroid(im, r.u, r.v)
                if center is None or pts.query(center)[0] <= 3:
                    continue
                if any(np.linalg.norm(center - k) < 3 for k in used):
                    continue
                used.append(center)
                results.append(
                    dict(
                        seq=seq,
                        t=t,
                        cam=c,
                        track=r.track,
                        views=r.views,
                        u=center[0],
                        v=center[1],
                        pred_u=r.u,
                        pred_v=r.v,
                        offset=np.linalg.norm(center - [r.u, r.v]),
                    )
                )
    out = pd.DataFrame(results)
    out["adjacent"] = False
    for _, g in out.groupby(["seq", "cam", "track"]):
        frames = set(g.t)
        out.loc[g.index, "adjacent"] = [t - 1 in frames or t + 1 in frames for t in g.t]
    out.to_csv(root / "centroids.csv", index=False)
    for k, g in out.groupby("seq"):
        print(
            k,
            len(g),
            g.track.nunique(),
            g.adjacent.sum(),
            g.offset.median(),
            g.views.value_counts().to_dict(),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
