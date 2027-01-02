"""Predict hidden jet frames using only the two visible flanks."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .bridge27 import chains, detect, propose, track
from .motion_stereo import project
from .stream_stereo import exclusive


@lru_cache(None)
def weights(d, degree, width):
    """Rows of a least-squares polynomial predictor. Symmetrize roundoff."""
    t = np.arange(width)
    x = np.r_[-t[::-1], d + t] - d / 2
    v = np.vander(x, degree + 1)
    w = np.vander(np.arange(1, d) - d / 2, degree + 1) @ np.linalg.pinv(v)
    return (w + w[::-1, ::-1]) / 2


def predict(left, right, d, degree=2, width=4):
    # Pair opposite sides before accumulating to preserve exact time reversal.
    w = weights(d, degree, width)
    terms = (
        w[None, :, :, None]
        * np.concatenate((left[:, -width:], right[:, :width]), axis=1)[:, None, :, :]
    )
    return (terms[:, :, :width] + terms[:, :, ::-1][:, :, :width]).sum(2)


def flank_errors(left, right, cs, cp, targets):
    """Median 2D projection residual on the observed flanks, per camera."""
    out = np.full((len(left), 10, 4, 2), np.nan)
    for t, x in enumerate(np.concatenate((left, right), axis=1).transpose(1, 0, 2)):
        px = project(x, cs, cp)
        for c, data in enumerate(targets[t]):
            i, j = exclusive(px[:, c], data, 1.5).T
            out[i, t, c] = data[j] - px[i, c]
    return out


def offsets(left, right, cs, cp, targets):
    return median_offset(flank_errors(left, right, cs, cp, targets))


def median_offset(out):
    ok = np.isfinite(out[:, :, :, 0]).sum(1) >= 4
    out = np.where(ok[:, None, :, None], out, 0.0)
    return np.nanmedian(out, axis=1)


def trial(root, s, a, b):
    folder = root if a != 73 else root.parent / "bridge27"
    first = 53 if a == 73 else a - 18
    gs = sum(
        [chains(np.load(folder / f"tracks_{s}_{t}_-1_90.npy")) for t in [first, b]], []
    )
    pairs = [
        (i, j)
        for i, j, e in propose(gs, 0.15, maxgap=max(5, b - a - 1))
        if e <= 0.25 and gs[i][-1, 1] == a and gs[j][0, 1] == b
    ]
    left = np.array([gs[i][-5:, 2:] for i, j in pairs])
    right = np.array([gs[j][:5, 2:] for i, j in pairs])
    d = b - a
    cp, cs, uv, weak = detect(root, s, a + 1, d - 1, jet_floor=90)
    targets = []
    for start in (a - 4, b):
        _, _, u, w = detect(root, s, start, 5, jet_floor=90)
        targets.extend(
            [[np.vstack([x, y]) for x, y in zip(v, z)] for v, z in zip(u, w)]
        )
    bias = offsets(left, right, cs, cp, targets)
    np.testing.assert_array_equal(
        bias, offsets(right[:, ::-1], left[:, ::-1], cs, cp, targets[::-1])
    )
    rows = []
    for degree, width in [(1, 1), (1, 3), (2, 3), (2, 4), (2, 5), (3, 5)]:
        p = predict(left, right, d, degree, width)
        np.testing.assert_array_equal(
            p, predict(right[:, ::-1], left[:, ::-1], d, degree, width)[:, ::-1]
        )
        for correction in ("none", "half", "local", "shuffled", "global"):
            delta = {
                "none": 0,
                "half": bias * 0.5,
                "local": bias,
                "shuffled": bias[np.random.default_rng(28).permutation(len(bias))],
                "global": np.median(bias, axis=0),
            }[correction]
            distances = np.full((len(p), d - 1, 4), 1.5)
            for t in range(d - 1):
                px = project(p[:, t], cs, cp) + delta
                for c in range(4):
                    data = np.vstack((uv[t][c], weak[t][c]))
                    i, j = exclusive(px[:, c], data, 1.5).T
                    distances[i, t, c] = np.linalg.norm(px[i, c] - data[j], axis=1)
            rows.append(
                dict(
                    seq=s,
                    correction=correction,
                    gap=d - 1,
                    degree=degree,
                    width=width,
                    n=len(p),
                    views=(distances < 1.5).sum(),
                    three=((distances < 1.5).sum(2) >= 3).all(1).sum(),
                    tight=((distances < 0.5).sum(2) >= 3).all(1).sum(),
                    cost=distances.mean(),
                )
            )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if "split" in sys.argv:
        for s in (6, 7):
            for t in (1, 25, 51):
                track(root, s, t, 19, floor=90)
    df = pd.DataFrame(
        [
            r
            for s in (6, 7)
            for a, b in [(73, 77), (19, 25), (43, 51)]
            for r in trial(root, s, a, b)
        ]
    )
    print(df.to_string(index=False))
    df.to_csv(root / "curve.csv", index=False)
