"""Trace repaired endpoints and all gap rows against other frozen reconstructions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .jet_check import chains, lpt
from .metrics import _match


def compare(a, ref):
    hits = np.full(len(a), -1, int)
    for t in np.unique(a[:, 1]):
        ix = np.flatnonzero(a[:, 1] == t)
        b = ref[ref[:, 1] == t]
        j = _match(a[ix, 2:5], b[:, 2:5], 0.1)
        hits[ix[j >= 0]] = b[j[j >= 0], 0]
    starts = np.flatnonzero(np.diff(a[:, 5]) == 1)
    ends = np.flatnonzero(np.diff(a[:, 5]) == -1) + 1
    both = same = full = overlap = 0
    spans = pd.DataFrame(ref[:, :2]).groupby(0)[1].agg(["min", "max"]).T.to_dict("list")
    for i, j in zip(starts, ends, strict=True):
        assert a[i, 0] == a[j, 0]
        if min(hits[i], hits[j]) < 0:
            continue
        both += 1
        if hits[i] != hits[j]:
            overlap += int(spans[hits[i]][1] >= spans[hits[j]][0])
        same += int(hits[i] == hits[j])
        full += int((hits[i : j + 1] == hits[i]).all())
    return np.array([len(starts), both, same, full, overlap])


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    result = []
    for s in [6, 7]:
        ref = lpt(root.parent / "audit26" / f"lpt{s}", 44)
        ref[:, 1] += 52
        refs = {
            "lpt90": np.vstack(chains(ref)),
            "v355": np.load(root.parent / "fast25" / f"tracks_{s}_53_-1.npy"),
        }
        for floor in (55, 90):
            a = np.load(root / f"repaired_{s}_{floor}.npy")
            for name, b in refs.items():
                if floor == 55 and name == "v355":
                    continue
                result.append([s, floor, name, *compare(a, b)])
    print(
        pd.DataFrame(
            result,
            columns=[
                "seq",
                "floor",
                "ref",
                "bridges",
                "both",
                "same",
                "full",
                "overlap",
            ],
        ).to_string(index=False)
    )
