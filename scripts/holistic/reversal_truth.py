"""Score the common and disputed links separately against matched truth."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def subset(x):
    f, i, j = x.T
    a = f * 100000 + i
    b = (f + 1) * 100000 + j
    assert max(i.max(), j.max()) < 100000
    assert len(np.unique(a)) == len(a) == len(np.unique(b))
    left = np.ones(len(a), int)
    right = left.copy()
    size = max(b.max(), a.max()) + 1
    hist = np.zeros(size, dtype=np.int16)
    for t in np.unique(f):
        k = f == t
        hist[b[k]] = hist[a[k]] + 1
    left = hist[a].copy()
    hist.fill(0)
    for t in np.unique(f)[::-1]:
        k = f == t
        hist[a[k]] = hist[b[k]] + 1
    right = hist[b]
    return (a * 100000 + j)[left + right + 2 >= 5]


def main(folder):
    raw = {
        key: np.load(folder / f"stb_{key}.npy")
        for key in ["forward", "backward", "both", "reverse"]
    }
    for level in ["all", "5+"]:
        fw, bw, x, y = [
            subset(a)
            if level == "5+"
            else (a[:, 0] * 100000 + a[:, 1]) * 100000 + a[:, 2]
            for a in raw.values()
        ]
        groups = {
            "forward": fw,
            "backward": bw,
            "both": x,
            "reverse": y,
            "common": np.intersect1d(x, y),
            "dispute": np.setxor1d(x, y),
            "one_way_consensus": np.intersect1d(fw, bw),
            "added_vs_forward": np.setdiff1d(x, fw),
            "lost_vs_forward": np.setdiff1d(fw, x),
        }
        for tol in [0.03, 0.1]:
            mapping = np.load(folder / f"truth{tol}.npz")
            labels = np.full((101, 100000), -1, int)
            for k, v in mapping.items():
                labels[int(k), : len(v)] = v
            if level == "5+":
                dis = groups["dispute"]
                rt = [
                    (a[:, 0] * 100000 + a[:, 1]) * 100000 + a[:, 2]
                    for a in [raw["both"], raw["reverse"]]
                ]
                common = np.intersect1d(*rt)
                lu = np.union1d(*rt)
                filt = np.isin(dis, common)

                def ends(a):
                    return (a // 10**10) * 100000 + a % 100000

                src, cnt = np.unique(lu // 100000, return_counts=True)
                dst, mult = np.unique(ends(lu), return_counts=True)
                alt = np.isin(dis // 100000, src[cnt > 1]) | np.isin(
                    ends(dis), dst[mult > 1]
                )
                groups.update(
                    length_filter=dis[filt],
                    competing=dis[~filt & alt],
                    missing=dis[~filt & ~alt],
                )
            print(level, tol)
            for key, edges in groups.items():
                if not len(edges):
                    continue
                t = edges // 10**10
                i = edges // 100000 % 100000
                j = edges % 100000
                a = labels[t, i]
                b = labels[t + 1, j]
                ghost = (a < 0) | (b < 0)
                switch = (a != b) & ~ghost
                correct = (a == b) & ~ghost
                nodes = np.unique(np.r_[t * 100000 + i, (t + 1) * 100000 + j])
                bad = labels.ravel()[nodes] < 0
                print(
                    key,
                    len(a),
                    correct.sum(),
                    ghost.sum(),
                    switch.sum(),
                    round(100 * correct.mean(), 3),
                    "nodes",
                    len(nodes),
                    bad.sum(),
                    round(100 * bad.mean(), 3),
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
