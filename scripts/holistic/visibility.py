"""Matched old-track controls and flow consistency for Stage 21 blind chains."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def describe(a):
    # Rows are tracks of the same length. Use only input-camera flux.
    speed = np.linalg.norm(a[:, -1, 3:6] - a[:, 0, 3:6], axis=1) / (a.shape[1] - 1)
    flux = np.sort(a[:, :, 8:11], axis=2)[:, :, 1:]
    return np.column_stack(
        [
            a[:, :, 6:8].mean(1),
            a[:, :, 5].mean(1),
            speed,
            np.log(np.maximum(1, np.median(flux, axis=1))),
        ]
    )


def support(a):
    d = a[:, :, 11]
    return dict(
        interior=((a[:, :, 6:8] >= 11) & (a[:, :, 6:8] < [2293, 1709])).all((1, 2)),
        relaxed_zero=(a[:, :, 15] > 1.5).all(1),
        relaxed_three=((a[:, :, 15] <= 1.5).sum(1) >= 3),
        zero=(d > 1.5).all(1),
        three=((d <= 1.5).sum(1) >= 3),
        wide=(d > 3).all(1),
        shift=((a[:, :, 12] <= 1.5).sum(1) >= 3),
        late=((a[:, :, 13] <= 1.5).sum(1) >= 3),
        reserved=a[:, :, 14].sum(1) == 0,
    )


def flow(a, old):
    # Median local reference velocity over the same interval.
    if len(old) < 6:
        return np.full(len(a), np.nan)

    def vel(z):
        return (z[:, -1, 3:6] - z[:, 0, 3:6]) / (z.shape[1] - 1)

    _, ix = cKDTree(old[:, :, 3:6].mean(1)).query(a[:, :, 3:6].mean(1), k=5)
    return np.linalg.norm(vel(a) - np.median(vel(old)[ix], axis=1), axis=1)


def match(arr):
    starts = np.flatnonzero(np.r_[True, np.diff(arr[:, 0]) != 0])
    lengths = np.diff(np.r_[starts, len(arr)])
    assert np.all(arr[starts + lengths - 1, 1] - arr[starts, 1] + 1 == lengths)
    new = arr[starts, 2] > 0
    for t, n in np.unique(
        np.column_stack([arr[starts[new], 1], lengths[new]]).astype(int), axis=0
    ):
        begin = arr[starts, 1].astype(int)
        take = new & (begin == t) & (lengths == n)
        ref = ~new & (begin <= t) & (begin + lengths >= t + n)
        a = arr[starts[take, None] + np.arange(n)]
        b = arr[(starts[ref] + t - begin[ref])[:, None] + np.arange(n)]
        f = describe(a)
        row = pd.DataFrame(
            dict(
                track=a[:, 0, 0],
                n=n,
                t=t,
                speed=f[:, 3],
                weak=np.exp(f[:, 4]),
                strong=np.exp(f[:, 5]),
                flow=flow(a, b),
                **support(a),
            )
        )
        if len(b):
            h = describe(b)
            for name, scale in [
                ("geo", [200, 200, 6, 0.08]),
                ("flux", [200, 200, 6, 0.08, 0.7, 0.7]),
            ]:
                k = len(scale)
                _, idx = cKDTree(h[:, :k] / scale).query(f[:, :k] / scale)
                delta = np.abs(h[idx] - f)
                valid = (
                    (np.linalg.norm(delta[:, :2], axis=1) <= 200)
                    & (delta[:, 2] <= 6)
                    & (delta[:, 3] <= 0.08)
                )
                if k == 6:
                    valid &= (delta[:, 4:] <= 0.7).all(1)
                row[name] = valid
                row[name + "_id"] = b[idx, 0, 0]
                for key, value in support(b[idx]).items():
                    row[name + "_" + key] = value
        yield row


def load(root):
    for path in sorted(root.glob("*_*_*.npy")):
        seq, first, omit = map(int, path.stem.split("_"))
        yield pd.concat(
            match(
                np.column_stack(
                    [
                        np.load(path),
                        np.load(
                            root / ("distance" + path.stem.replace("_", "-") + ".npy")
                        ),
                    ]
                )
            ),
            ignore_index=True,
        ).assign(seq=seq, first=first, omit=omit)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    df = pd.concat(load(root), ignore_index=True)
    df.to_csv(root / "tracks.csv", index=False)
    print(
        df.groupby("omit")[
            [
                "zero",
                "reserved",
                "three",
                "late",
                "shift",
                "wide",
                "flow",
                "weak",
                "strong",
            ]
        ]
        .mean()
        .to_string()
    )
    for name in ["geo", "flux"]:
        a = df[df[name].eq(True)]
        print(
            name,
            len(a),
            a[
                [
                    "zero",
                    name + "_zero",
                    "three",
                    name + "_three",
                    "wide",
                    name + "_wide",
                ]
            ].mean(),
        )
