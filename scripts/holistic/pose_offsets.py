"""Assess persistence of centroid offsets without reusing overlapping windows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def disjoint_bias(t, frames, delta):
    keep = np.abs(frames - t) >= 5
    if keep.sum() < 2:
        return None
    return np.median(delta[keep], axis=0)


def run(root):
    data = pd.read_csv(root / "centroids.csv")
    rows = []
    for (seq, track, c), g in data.groupby(["seq", "track", "cam"]):
        delta = g[["u", "v"]].values - g[["pred_u", "pred_v"]].values
        for i, t in enumerate(g.t):
            bias = disjoint_bias(t, g.t.values, delta)
            if bias is None:
                continue
            other = data.query("seq==@seq and cam==@c and track!=@track")
            correction = np.median(
                other[["u", "v"]].values - other[["pred_u", "pred_v"]].values, axis=0
            )
            rows.append(
                dict(
                    seq=seq,
                    track=track,
                    c=c,
                    t=t,
                    raw=np.linalg.norm(delta[i]),
                    local=np.linalg.norm(delta[i] - bias),
                    camera=np.linalg.norm(delta[i] - correction),
                )
            )
    out = pd.DataFrame(rows)
    print(out.groupby(["seq", "track", "c"])[["raw", "camera", "local"]].median())
    print(
        out[["raw", "camera", "local"]].median(), len(out), (out.local < out.raw).sum()
    )
    out.to_csv(root / "bias.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
