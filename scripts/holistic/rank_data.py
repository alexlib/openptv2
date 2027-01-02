"""Freeze Stage 21 windows and compute extra-view proximity without held-out data."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels

from .anchor_trial import baseline
from .anchorless import screen, windows
from .link_ledger import BLOCKS
from .motion_stereo import project
from .natural_flux import EXTRA
from .role_test import detect
from .stream_stereo import exclusive


def extra(proposals, uv, weak, cs, cp, jet):
    start, ids, pos = map(np.asarray, zip(*proposals, strict=True))
    pix = project(pos.reshape(-1, 3), cs, cp).reshape(*ids.shape, 2)
    interior = ((pix >= 11) & (pix < ([2293, 1709] if jet else [1013, 1013]))).all(-1)
    strong = np.zeros(ids.shape, bool)
    faint = strong.copy()
    for t, frame in enumerate(uv):
        rows = np.flatnonzero((start <= t) & (start + 5 > t))
        for c, v in enumerate(frame):
            ix = rows[ids[rows, t - start[rows], c] < 0]
            if not len(ix):
                continue
            key = ix, t - start[ix], c
            p = pix[key]
            strong[key] = cKDTree(v).query(p)[0] <= 1.5
            faint[key] = cKDTree(weak[t][c]).query(p)[0] <= 1.5
    return dict(
        start=start, ids=ids, pos=pos, interior=interior, strong=strong, faint=faint
    )


def case(root, s, first, folder, omit, full, weak):
    n = len(full)
    x, g, uv, o, cs, cp, r, allcs, data = baseline(root, s, first, folder, omit, n)
    for a, b in zip(full, data, strict=True):
        for p, q in zip(a, b, strict=True):
            np.testing.assert_array_equal(p, q)
    bounds = (-25, 30, 0.45) if s else (-24.61, 24.61, 0.2)
    pool = screen(list(windows(x, uv, o, cs, cp, r)), uv, cs, cp, *bounds)
    w = [[u for c, u in enumerate(frame) if c != omit] for frame in weak]
    start = perf_counter()
    d = extra(pool, uv, w, cs, cp, bool(s))
    d["ms"] = 1000 * (perf_counter() - start)
    if s and omit >= 0:
        pix = project_pixels(d["pos"].reshape(-1, 3), allcs[omit], cp).reshape(-1, 5, 2)
        d["px"] = pix
        for t, frame in enumerate(data):
            v = frame[omit]
            free = np.ones(len(v), bool)
            free[exclusive(project_pixels(x[t], allcs[omit], cp), v, 1.5)[:, 1]] = False
            d[f"held{t}"] = v[free]
    else:
        d["g"] = np.asarray(g)
        for t, v in enumerate(x):
            d[f"x{t}"] = v
    np.savez(root / f"{s}_{first}_{omit}.npz", n=n, **d)
    print(s, first, omit, len(pool), d["ms"], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    s = int(sys.argv[2])
    for first, folder in (
        [(1, "band46"), (53, "stereo46")]
        if s
        else {**BLOCKS, **dict.fromkeys(EXTRA, "geo14")}.items()
    ):
        _, _, full, weak = detect(root, s, first, 45 if s else EXTRA.get(first, 13))
        for omit in range(-1, 4) if s else [-1]:
            case(root, s, first, folder, omit, full, weak)
