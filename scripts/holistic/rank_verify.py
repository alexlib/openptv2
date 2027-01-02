"""Check time reversal after freezing detections and candidate positions."""

import sys
from pathlib import Path

import numpy as np

from .anchorless import paths
from .rank_trial import edges, filter_pool, nodes, protect


def solve(d):
    pool = list(zip(d["start"], d["ids"], d["pos"], strict=True))
    original = list(paths(pool, 0))
    keep = protect(pool, filter_pool(d, "absence"), nodes(original))
    result = list(paths([p for p, k in zip(pool, keep, strict=True) if k], 0))
    assert edges(original) <= edges(result)
    return edges(result)


def verify(path):
    with np.load(path) as data:
        d = dict(data)
    back = {k: d[k][::-1, ::-1] for k in ["ids", "pos", "interior", "strong", "faint"]}
    back["start"] = d["n"] - 5 - d["start"][::-1]
    assert solve(d) == {(int(d["n"]) - 2 - t, b, a) for t, a, b in solve(back)}


if __name__ == "__main__":
    for p in sorted(Path(sys.argv[1]).glob("*.npz")):
        verify(p)
        print(p, flush=True)
