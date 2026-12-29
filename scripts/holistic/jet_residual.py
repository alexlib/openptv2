"""Split by track and time, compare spatial and kinematic predictors."""

import sys
from itertools import combinations_with_replacement as powers
from pathlib import Path

import numpy as np


def features(d, seq):
    x = (d["x"] - [40, 20, 0]) / 20
    v = d["v"] * (100 if seq == 6 else 150)
    a = np.column_stack(
        [np.prod(x[:, k], 1) for i in range(4) for k in powers(range(3), i)]
    )
    return [
        a[:, :1],
        a,
        np.c_[a, v[:, 1]],
        np.c_[a, v[:, 1], v[:, 1, None] * x, v[:, 1] ** 2],
    ]


def fit(x, y):
    w = np.ones(len(y))
    for _ in range(6):
        b = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
        w = np.sqrt(np.minimum(1, 0.025 / np.maximum(abs(y - x @ b), 1e-10)))
    return b


def test(root):
    ds = {i: np.load(root / f"data{i}.npz") for i in [6, 7]}
    for seq, d in ds.items():
        xy = d["xy"]
        x = d["x"]
        print(seq, len(x), len(set(d["id"])), np.percentile(x, [1, 99], axis=0))
        valid = (d["peak"].min(1) > 40) & (d["sat"].max(1) == 0)
        for k in ["dxy", "dlow", "dhigh"]:
            print(
                "moments",
                k,
                np.percentile(abs(d[k][:, 1]), [50, 90]),
                np.corrcoef(d[k][:, 1], d["v"][:, 1])[0, 1],
                valid.sum(),
                np.percentile(abs(d[k][valid, 1]), [50, 90]),
            )
        tr = (d["t"] <= 45) & (d["id"] >= 0)
        te = (d["t"] >= 56) & ~np.isin(d["id"], d["id"][tr]) & (d["id"] >= 0)
        print("split", tr.sum(), te.sum(), len(set(d["id"][te])))
        for k in ["dxy", "dlow", "dhigh"]:
            for j, X in enumerate(features(d, seq)):
                b = fit(X[tr], d[k][tr, 1])
                row = []
                for s, mask in [(seq, te), (13 - seq, slice(None))]:
                    a = ds[s]
                    e = a[k][mask, 1] - features(a, s)[j][mask] @ b
                    row.extend(np.percentile(abs(e) * 1000, [50, 90]))
                print(
                    k,
                    j,
                    np.round(row, 2),
                    "slope_ms",
                    round(b[-1] * 1000, 3) if j == 2 else "",
                )


if __name__ == "__main__":
    test(Path(sys.argv[1]))
