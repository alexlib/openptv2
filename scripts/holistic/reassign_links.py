"""Measure actual links shared by adjacent, time-symmetric three-frame fits."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match
from .reassign_audit import patch
from .recovery_score import midpoint_bridge


def edges(cloud):
    prev = None
    result = {}
    for t in range(52, 98):
        score, ends = midpoint_bridge(cloud[t], cloud[t - 1], cloud[t + 1])
        # Cost 0.28125 is a midpoint distance of 0.03 mm.
        row = np.flatnonzero(score <= 0.28125)
        if prev is not None:
            incoming = set(zip(ends[row, 0], row))
            result[t - 1] = np.array(sorted(prev & incoming), dtype=int).reshape(-1, 2)
        prev = set(zip(row, ends[row, 1]))
    return result


def run(root):
    s = RunStore(CASE / "res/run_band.zarr", mode="r")
    gt = truth()
    clouds = [{}, {}]
    labels = [{}, {}]
    for t in range(51, 99):
        x, ids = s.read_correspondences(t)
        if 52 <= t <= 97:
            extra = np.load(root / "points" / f"{t:02}.npz")
            x = np.vstack([x, extra["raw"]])
            ids = np.vstack([ids, extra["ids"]])
            y, _ = patch(x, ids, np.load(root / "swaps" / f"{t:02}.npz"))
        else:
            y = x
        for k, pts in enumerate((x, y)):
            clouds[k][t] = pts
            m = gt["frame"] == t + 1
            idx = _match(pts, gt["pos_mm"][m], 0.03)
            labels[k][t] = np.where(idx >= 0, gt["particle_id"][m][idx], -1)
    outcomes = []
    for k, cloud in enumerate(clouds):
        forward = edges(cloud)
        reverse = edges({149 - t: v for t, v in cloud.items()})
        links = {}
        for t, pairs in forward.items():
            assert set(map(tuple, pairs)) == set(map(tuple, reverse[148 - t][:, ::-1]))
            assert (
                len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1])) == len(pairs)
            )
            a = labels[k][t][pairs[:, 0]]
            b = labels[k][t + 1][pairs[:, 1]]
            good = (a >= 0) & (a == b)
            links[t] = (
                set(a[good]),
                len(a),
                int(((a >= 0) & (b >= 0) & (a != b)).sum()),
            )
        outcomes.append(links)
    rows = []
    for t, (a, n, switches) in outcomes[0].items():
        b, m, after = outcomes[1][t]
        rows.append(
            dict(
                t=t,
                old=n,
                new=m,
                old_correct=len(a),
                new_correct=len(b),
                gained=len(b - a),
                lost=len(a - b),
                old_switch=switches,
                new_switch=after,
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(root / "swap_links.csv", index=False)
    print(out.sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
