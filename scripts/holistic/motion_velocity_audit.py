"""Compare selected 2D paths against rendered truth, for diagnosis only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore

from .comparison import CASE, MANIFEST
from .metrics import _match
from .motion_stereo import motion


def run(root):
    df = pd.read_csv(root / "stb_multi.csv")
    truth = pd.read_csv(MANIFEST)
    store = RunStore(CASE / "res/run_band.zarr", mode="r")
    output = []
    for t, frame in df[df.available].groupby("frame"):
        tab = truth[truth.runtime_frame_0based == t]
        err = []
        for c in range(4):
            views = [
                np.array([(v.x, v.y) for v in store.read_targets(c, int(t) + k)])
                for k in range(-2, 3)
            ]
            vel, _ = motion(views, 4)
            key = f"cam{c + 1}_rendered"
            xy = [f"cam{c + 1}_u", f"cam{c + 1}_v"]
            vis = tab[tab[key] == 1]
            m = _match(views[2], vis[xy].values + 0.5, 1.0)
            target = vis.track_id.to_numpy()[m]
            before, after = [
                truth[(truth.runtime_frame_0based == t + k) & (truth[key] == 1)]
                .set_index("track_id")[xy]
                .reindex(target)
                .values
                for k in (-1, 1)
            ]
            err.append(np.linalg.norm(vel - (after - before) / 2, axis=1))
        for (a, b), g in frame.groupby(["a", "b"]):
            worst = np.maximum(err[a][g.anchor], err[b][g.expected])
            output.append(g.assign(worst=worst))
    data = pd.concat(output)
    cases = {
        "all usable": data.usable > 0,
        "regression": data.g1 & ~data.m1,
        "gain": ~data.g1 & data.m1,
        "both correct": data.g1 & data.m1,
        "remaining": data.g1 & ~data.m1 & ~data.mfull_both,
    }
    rows = []
    for name, mask in cases.items():
        g = data[mask]
        rows.append(
            dict(
                group=name,
                total=len(g),
                measured=g.worst.count(),
                median_px_frame=g.worst.median(),
                above_half=(g.worst > 0.5).sum(),
                above_one=(g.worst > 1).sum(),
            )
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(root / "velocity_audit.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
