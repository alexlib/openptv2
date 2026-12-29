"""Predict disputed detections directly in each camera from adjacent raw observations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet


def main(root):
    for seq, base in [(6, root.parent / "jet_audit"), (7, root / "base7")]:
        pairs = pd.read_csv(base / "pairs.csv").dropna()
        s = RunStore(base / "False/res/run.zarr", mode="r")
        blocks = [
            BlockSet(
                RunStore(base / str(r) / "res/run.zarr", mode="r").root[
                    "linkage/ptv_is"
                ]
            )
            for r in [False, True]
        ]
        rows = []
        for r in pairs.itertuples():
            t = r.frame
            x, ids = s.read_correspondences(t)
            ids = ids[[r.i, r.j]].max(0)
            for cam in range(4):

                def pts(f):
                    return np.array([(a.x, a.y) for a in s.read_targets(cam, f)])

                uv = pts(t)[ids[cam]]
                # Collect all connected neighbor hypotheses from either order. Skip ambiguous anchors.
                neighbors = []
                for sign in [-1, 1]:
                    candidates = set()
                    for rev, b in enumerate(blocks):
                        f = 101 - t if rev else t
                        step = sign * (-1 if rev else 1)
                        q = b.read(f)
                        for i in [r.i, r.j]:
                            k = np.linalg.norm(q["pos"] - x[i], axis=1).argmin()
                            j = q["next" if step > 0 else "prev"][k]
                            if j >= 0:
                                y = b.read(f + step)["pos"][j]
                                cloud = s.read_correspondences(t + sign)
                                a = cloud[1][
                                    np.linalg.norm(cloud[0] - y, axis=1).argmin(), cam
                                ]
                                if a >= 0:
                                    candidates.add(int(a))
                    if len(candidates) != 1:
                        break
                    neighbors.append(pts(t + sign)[candidates.pop()])
                if len(neighbors) != 2:
                    continue
                mid = np.mean(neighbors, axis=0)
                e = np.linalg.norm(uv - mid)
                dd = cKDTree(pts(t)).query(mid, k=2)[0]
                rows.append(
                    [
                        t,
                        r.i,
                        cam,
                        e,
                        dd[0],
                        dd[1],
                        np.linalg.norm(neighbors[1] - neighbors[0]) / 2,
                    ]
                )
        d = pd.DataFrame(
            rows, columns="frame first camera error nearest second step".split()
        )
        print(
            seq,
            len(d),
            np.percentile(d.error, [50, 90]),
            np.sum(np.isclose(d.error, d.nearest)),
            np.sum(d.error < 1),
            np.sum(d.error < 2),
        )
        print(d.groupby(["frame", "first"]).error.agg(["size", "max"]).round(2))
        d.to_csv(root / f"bridge{seq}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
