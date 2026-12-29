"""Leave the central image out. Build 2D paths from frames -2,-1,+1,+2 only."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.storage import RunStore


def paths(frames):
    a, b, c, d = frames
    matrix = cKDTree(b).sparse_distance_matrix(cKDTree(c), 50, output_type="coo_matrix")
    i, j = matrix.row, matrix.col
    # Include exactly stationary pairs as well.
    if len(i) == 0:
        return np.empty((0, 2))
    v = (c[j] - b[i]) / 2
    da, ka = cKDTree(a).query(b[i] - v)
    dd, kd = cKDTree(d).query(c[j] + v)
    m = (da < 1.5) & (dd < 1.5)
    return (b[i[m]] + c[j[m]]) / 2


def main(root):
    for seq, base in [(6, root.parent / "jet_audit"), (7, root / "base7")]:
        s = RunStore(base / "False/res/run.zarr", mode="r")
        pairs = pd.read_csv(base / "pairs.csv").dropna()
        rows = []

        @lru_cache(maxsize=96)
        def pts(f, cam):
            return np.array([(a.x, a.y) for a in s.read_targets(cam, f)])

        for t, group in pairs.groupby("frame"):
            ids = s.read_correspondences(t)[1]
            for cam in range(4):
                frames = [pts(t + k, cam) for k in [-2, -1, 1, 2]]
                pred = paths(frames)
                reverse = paths(frames[::-1])
                assert sorted(map(tuple, pred)) == sorted(map(tuple, reverse))
                tree = cKDTree(pred)
                for r in group.itertuples():
                    uv = pts(t, cam)[ids[[r.i, r.j], cam].max()]
                    dist, k = tree.query(uv, k=2)
                    ctrl = tree.query(
                        uv + np.array([[24, 0], [-24, 0], [0, 24], [0, -24]])
                    )[0]
                    rows.append([t, r.i, cam, *uv, *dist, *ctrl, len(pred)])
        df = pd.DataFrame(
            rows,
            columns="frame first camera x y err next right left down up paths".split(),
        )
        for tol in [0.5, 1, 2]:
            print(
                seq,
                tol,
                (df.err < tol).sum(),
                len(df),
                (df.next < tol).sum(),
                (df[["right", "left", "down", "up"]] < tol).sum().sum(),
                (df.groupby(["frame", "first"]).err.max() < tol).sum(),
            )
        print(df.groupby(["frame", "first"]).err.agg(["median", "max"]).round(2))
        df.to_csv(root / f"blind{seq}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
