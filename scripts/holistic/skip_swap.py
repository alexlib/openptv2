"""Check for two simultaneous links better explained by exchanging continuations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .stream_overlap import groups


def cost(a, b):
    # Mismatch from both sides of a boundary in mm/frame.
    jump = b[:, 2] - a[:, 1]
    u = a[:, 1] - a[:, 0]
    v = b[:, 3] - b[:, 2]
    return np.maximum(
        np.linalg.norm(jump - u, axis=1), np.linalg.norm(jump - v, axis=1)
    )


def screen(q):
    i, j = cKDTree(q[:, 1]).query_pairs(1.3, output_type="ndarray").T
    base = cost(q, q)
    alt = np.stack([cost(q[i], q[j]), cost(q[j], q[i])], 1)
    orig = np.stack([base[i], base[j]], 1)
    suspicious = (alt.max(1) < 0.06) & (orig.min(1) > 0.12)
    # Inject one nearby exchange at a time, requiring plausible crossing distances.
    distance = np.maximum(
        np.linalg.norm(q[i, 1] - q[j, 2], axis=1),
        np.linalg.norm(q[j, 1] - q[i, 2], axis=1),
    )
    eligible = distance <= 0.65
    planted = (orig.max(1) < 0.06) & (alt.min(1) > 0.12) & eligible
    return base, i, j, suspicious, eligible, planted


def audit(path, seq, mode):
    gs = groups(path, 1)
    buckets = [[] for _ in range(46)]
    for k, g in enumerate(gs):
        for t in range(1, len(g) - 2):
            buckets[int(g[t, 1])].append((k, g[t - 1 : t + 3, 2:]))
    rows = []
    for t, batch in enumerate(buckets):
        if not batch:
            continue
        keys, q = zip(*batch)
        base, i, j, sus, eligible, planted = screen(np.array(q))
        rows.append(
            dict(
                seq=seq,
                mode=mode,
                t=t,
                interior=len(q),
                abrupt=sum(base > 0.12),
                large=sum(base > 0.25),
                suspect_pairs=sum(sus),
                flagged_links=len(set(i[sus]) | set(j[sus])),
                planted=sum(eligible),
                detected=sum(planted),
            )
        )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for seq in [6, 7]:
        for mode in ["strong", "band", "all"]:
            rows.extend(audit(root / f"{seq}_{mode}.zarr", seq, mode))
    df = pd.DataFrame(rows).drop(columns="t").groupby(["seq", "mode"]).sum()
    print(df.to_string())
    df.to_csv(root / "swaps.csv")
