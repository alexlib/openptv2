"""Hold out whole runs or whole tracks for real-data validation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .jet_check import read
from .volume_field import XYZ, D, models, split


def centroid_transfer(root):
    raw = pd.read_csv(root.parent / "pose_trials/centroids.csv")
    groups = []
    for seq in [1, 2]:
        a = read(root.parent / f"pose_trials/seq{seq}")
        tab = pd.DataFrame(a, columns=["track", "t", *XYZ])
        groups.append(
            raw[raw.seq == seq].merge(
                tab[tab.track >= 0], on=["track", "t"], validate="many_to_one"
            )
        )
    full = pd.concat(groups, ignore_index=True)
    assert len(full) == len(raw)
    full[D] = full[["u", "v"]].values - full[["pred_u", "pred_v"]].values
    result = []
    for (seq, c), g in full.groupby(["seq", "cam"]):
        for key, test in g.groupby("track"):
            train = g[g.track != key]
            if train.track.nunique() < 3:
                continue
            for row in test.itertuples():
                pos = np.array([row.x, row.y, row.z])
                dist = np.linalg.norm(train[XYZ].values - pos, axis=1)
                nearest = (
                    train.assign(distance=dist)
                    .sort_values("distance")
                    .drop_duplicates("track")
                )
                truth = np.array([row.du, row.dv])
                result.append(
                    dict(
                        seq=seq,
                        cam=c,
                        track=key,
                        t=row.t,
                        nearest=nearest.distance.iloc[0],
                        raw=np.linalg.norm(truth),
                        global_error=np.linalg.norm(
                            truth - train.groupby("track")[D].median().median().values
                        ),
                        local=np.linalg.norm(
                            truth - nearest.iloc[:3][D].median().values
                        ),
                        first=np.linalg.norm(truth - nearest.iloc[0][D].values),
                    )
                )
    df = pd.DataFrame(result)
    print(
        df.groupby(["seq", "cam"])[
            ["raw", "global_error", "local", "first", "nearest"]
        ].median()
    )
    print(df.median(), len(df), (df["local"] < df.raw).sum())
    df.to_csv(root / "weak.csv", index=False)


def run(root):
    data = {s: pd.read_csv(root / f"jet{s}.csv") for s in [6, 7]}
    results = []
    for seq in (6, 7):
        for c, g in data[seq].groupby("cam"):
            train, test = split(g)
            other = data[13 - seq].query("cam==@c and t<=48").copy()
            other.track += 1e7
            for source, fit in [("same", train), ("other", other)]:
                out = test[["track", "t", "cam"]].copy().assign(seq=seq, source=source)
                for key, p in models(fit, test).items():
                    out[key] = np.linalg.norm(test[D].values - p, axis=1)
                results.append(out)
    df = pd.concat(results, ignore_index=True)
    print(
        df.groupby(["source", "seq"])[
            ["raw", "constant", "image", "volume", "local"]
        ].median()
    )
    g = df.groupby(["source", "seq", "track"])[["raw", "volume"]].median()
    print((g.volume < g.raw).groupby(level=[0, 1]).agg(["sum", "size"]))
    df.groupby(["source", "seq", "cam"])[
        ["raw", "constant", "image", "volume", "local"]
    ].quantile([0.5, 0.9]).to_csv(root / "transfer.csv")
    g.to_csv(root / "track_errors.csv")
    centroid_transfer(root)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
