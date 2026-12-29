"""Check every camera pair, test frame and deployment threshold."""

import sys
from pathlib import Path

import numpy as np

from .motion_pair_score import values


def main(root):
    parts = []
    for f in sorted((root / "pairs").glob("*.npy"))[10:]:
        a = np.load(f)
        key = a[:, 0] * 100000 + a[:, 1]
        _, ix = np.unique(key, return_inverse=True)
        good = a[:, 6] == 1
        ranks = []
        for kind, w in [("geometry", 0), ("velocity", 0.25)]:
            z = values(a, kind, w)
            ref = np.full(ix.max() + 1, np.nan)
            ref[ix[good]] = z[good]
            ranks.append(np.bincount(ix, weights=(z <= ref[ix]))[ix[good]])
        parts.append(np.c_[np.full(good.sum(), int(f.stem)), a[good, 0], *ranks])
    r = np.vstack(parts)
    for i in (0, 1):
        for key in np.unique(r[:, i]):
            s = r[r[:, i] == key]
            print(
                ["frame", "pair"][i],
                int(key),
                len(s),
                np.round(np.mean(s[:, 2:] == 1, axis=0) * 100, 2),
            )
    print(
        "winner changes",
        ((r[:, 2] > 1) & (r[:, 3] == 1)).sum(),
        ((r[:, 2] == 1) & (r[:, 3] > 1)).sum(),
    )
    print(
        "top K",
        [(k, (r[:, 2] <= k).sum(), (r[:, 3] <= k).sum()) for k in [1, 2, 3, 5, 10, 20]],
    )
    a = np.vstack([np.load(f) for f in sorted((root / "pairs").glob("*.npy"))[10:]])
    for kind, w in [("geometry", 0), ("velocity", 0.25)]:
        z = values(a, kind, w)
        print(
            kind,
            "at equal test retention",
            np.sum(z[a[:, 6] == 0] <= np.quantile(z[a[:, 6] == 1], 0.99)),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
