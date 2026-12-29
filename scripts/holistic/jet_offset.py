"""Contrast camera-pair triangulations on four-view track interiors."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.selfcal import triangulate_pixels
from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet


def main(folder, run="False"):
    p = folder / run
    cp, vp, cs, _ = load_parameters(p / "parameters_Run1.yaml")
    s = RunStore(p / "res/run.zarr", mode="r")
    blocks = BlockSet(s.root["linkage/ptv_is"])
    rows = []
    for t in range(2, 100):
        x, ids = s.read_correspondences(t)
        b = blocks.read(t)
        assert np.allclose(x, b["pos"])
        m = (ids >= 0).all(1) & (b["prev"] >= 0) & (b["next"] >= 0)
        v = (
            blocks.read(t + 1)["pos"][b["next"][m]]
            - blocks.read(t - 1)["pos"][b["prev"][m]]
        ) / 2
        xy = np.stack(
            [
                np.array([(z.x, z.y) for z in s.read_targets(i, t)])[ids[m, i]]
                for i in range(4)
            ],
            1,
        )

        def tri(k):
            a = xy.copy()
            a[:, k] = np.nan
            return triangulate_pixels(a, cs, cp, vp)

        rows.append(np.c_[x[m], v, tri([0, 3]) - tri([1, 2])])
    d = pd.DataFrame(np.vstack(rows), columns="x y z vx vy vz dx dy dz".split())
    print(
        d.groupby(
            pd.cut(d.vy, [-2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 2]), observed=True
        ).dy.agg(["count", "median", "mean", "std"])
    )
    print(d.corr().dy)
    z = d[["x", "y", "z", "vy"]].to_numpy()
    h = np.c_[np.ones(len(z)), z, z[:, :3] ** 2]
    print("regression", np.linalg.lstsq(h, d.dy, rcond=None)[0])
    d.to_csv(folder / (p.name + "_offsets.csv"), index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:])
