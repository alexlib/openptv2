"""Replay protected patches, check reversibility and simultaneous time support."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match


def patch(x, ids, delta, reverse=False):
    before, after = ("new", "old") if reverse else ("old", "new")
    k = delta["rows"]
    np.testing.assert_array_equal(x[k], delta[before])
    np.testing.assert_array_equal(ids[k], delta[before + "_ids"])
    x = x.copy()
    ids = ids.copy()
    x[k] = delta[after]
    ids[k] = delta[after + "_ids"]
    for col in ids.T:
        assert len(np.unique(col[col >= 0])) == (col >= 0).sum()
    return x, ids


def run(root):
    s = RunStore(CASE / "res/run_band.zarr", mode="r")
    gt = truth()
    original = {}
    updated = {}
    patches = {}
    rows = []
    for t in range(51, 99):
        x, ids = s.read_correspondences(t)
        if 52 <= t <= 97:
            d = dict(np.load(root / "swaps" / f"{t:02}.npz"))
            extra = np.load(root / "points" / f"{t:02}.npz")
            x = np.vstack([x, extra["raw"]])
            ids = np.vstack([ids, extra["ids"]])
            y, k = patch(x, ids, d)
            undo = patch(y, k, d, True)
            np.testing.assert_array_equal(undo[0], x)
            np.testing.assert_array_equal(undo[1], ids)
            patches[t] = d
        else:
            y = x
        m = gt["frame"] == t + 1
        for cloud, out in [(x, original), (y, updated)]:
            index = _match(cloud, gt["pos_mm"][m], 0.03)
            out[t] = np.where(index < 0, -1, gt["particle_id"][m][index])
    for t, d in patches.items():

        def triples(data):
            return (set(data[t - 1]) & set(data[t]) & set(data[t + 1])) - {-1}

        a, b = triples(original), triples(updated)
        center = updated[t][d["rows"]]
        same = center >= 0
        for k, sign in enumerate([-1, 1]):
            same &= updated[t + sign][d["ends"][:, k]] == center
        rows.append(
            dict(
                t=t,
                n=len(center),
                same=same.sum(),
                old=len(a),
                new=len(b),
                gain=len(b - a),
                loss=len(a - b),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(root / "swap_audit.csv", index=False)
    print(df.sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
