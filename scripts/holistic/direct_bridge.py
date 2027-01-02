"""Opt-in jet repair from compact records. Never modify the raw track output."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .bridge27 import chains, propose, repair
from .bridge_guard import motion
from .bridge_local import accept, prepare


def connect(raw, cp, cs, uv, weak, first, radius):
    """Return six columns (track, frame, xyz, interpolated) and accepted pair count."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("positive finite radius required")
    if not len(raw):
        return np.empty((0, 6)), 0
    gs = chains(raw)
    if sum(map(len, gs)) != len(raw):
        raise ValueError(
            "expected contiguous track segments of at least five positions"
        )
    if not (
        len(uv) == len(weak)
        and first <= raw[:, 1].min()
        and raw[:, 1].max() < first + len(uv)
    ):
        raise ValueError("target and track intervals disagree")
    candidates = propose(gs, 0.15)
    if candidates:
        candidates = [
            p
            for p, z in zip(candidates, motion(gs, candidates), strict=True)
            if z <= 0.075
        ]
    if not candidates:
        return np.column_stack([raw, np.zeros(len(raw))]), 0
    targets = [
        [np.vstack([a, b]) for a, b in zip(u, w, strict=True)]
        for u, w in zip(uv, weak, strict=True)
    ]
    residual, free = prepare(gs, cp, cs, targets, first)
    keep = accept(gs, candidates, cp, cs, residual, free, True, radius)
    return np.vstack(repair(gs, keep)), len(keep)


def save_repair(dest, raw, cp, cs, uv, weak, first, radius):
    start = perf_counter()
    out, n = connect(raw, cp, cs, uv, weak, first, radius)
    np.save(dest.with_suffix(".bridged.npy"), out)
    return dict(
        bridge_seconds=perf_counter() - start,
        bridges=n,
        radius=radius,
        interpolated=len(out) - len(raw),
    )


def verify(raw, out):
    """Verify preservation of all original positions and all adjacent links."""
    assert np.isin(out[:, 5], [0, 1]).all()
    assert np.all((np.diff(out[:, 0]) != 0) | (np.diff(out[:, 1]) == 1))

    def sorted_rows(a):
        return a[np.lexsort(a.T)]

    np.testing.assert_array_equal(
        sorted_rows(out[out[:, 5] == 0, 1:5]), sorted_rows(raw[:, 1:5])
    )

    def edges(a):
        sel = np.diff(a[:, 0]) == 0
        if a.shape[1] == 6:
            sel &= (a[1:, 5] + a[:-1, 5]) == 0
        return sorted_rows(np.column_stack([a[:-1, 1:5], a[1:, 2:5]])[sel])

    np.testing.assert_array_equal(edges(raw), edges(out))
    lengths = np.bincount(out[out[:, 5] == 0, 0].astype(int))
    measured = (out[1:, 5] + out[:-1, 5]) == 0
    return int(
        np.sum(
            measured
            & (np.diff(out[:, 0]) == 0)
            & (lengths[out[1:, 0].astype(int)] >= 20)
        )
    )


def benchmark(root):
    from .fast_pipeline import run

    rows = []
    for floor, radius in [(90, 0.75), (55, 1.5)]:
        for s in (6, 7):
            name = f"tracks_{s}_53_-1" + ("_90" if floor == 90 else "") + ".npy"
            old = root.parent / ("audit26" if floor == 90 else "fast25") / name
            row = run(root, s, 53, 45, floor=floor, bridge_radius=radius)
            raw = np.load(root / name)
            np.testing.assert_array_equal(raw, np.load(old))
            fixed = np.load((root / name).with_suffix(".bridged.npy"))
            row["long_measured"] = verify(raw, fixed)
            row["floor"] = floor
            rows.append(row)
            pd.DataFrame(rows).to_csv(root / "direct.csv", index=False)
    return rows


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]).resolve())
