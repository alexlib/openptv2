"""Forecast all tracks reaching one boundary, without conditioning on a partner."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .motion_stereo import project
from .stream_stereo import exclusive
from .target_transfer import flank, sample


def forecast(x, step, width):
    """Constant velocity least squares, time running toward the missing interval."""
    t = np.arange(1 - width, 1)
    v = np.vander(t, 2)
    weights = np.array([step, 1]) @ np.linalg.pinv(v)
    return weights @ x[:, -width:]


def estimate(x, targets, cs, cp):
    errors = np.full((len(x), 5, 4, 2), np.nan)
    for t in range(5):
        px = project(x[:, t], cs, cp)
        for c, uv in enumerate(targets[t]):
            i, j = exclusive(px[:, c], uv, 1.5).T
            errors[i, t, c] = uv[j] - px[i, c]
    enough = np.isfinite(errors[..., 0]).sum(1) >= 3
    return np.nanmedian(np.where(enough[:, None, :, None], errors, 0.0), axis=1)


def adaptive(tail, step, width, curvature):
    lengths = np.minimum([len(g) for g in tail], width)
    pred = np.empty((len(tail), 3))
    for n in np.unique(lengths):
        i = np.flatnonzero(lengths == n)
        x = np.array([tail[k][-n:] for k in i])
        linear = forecast(x, step, n)
        w = np.array([step**2, step, 1]) @ np.linalg.pinv(
            np.vander(np.arange(1 - n, 1), 3)
        )
        pred[i] = linear + curvature * (w @ x - linear)
    return pred


def test(store, mid, cp, cs, vp, direction):
    start = mid - 15 if direction == 1 else mid + 3
    gs, uv = flank(store, start, cp, cs, vp)
    tail = [
        g[::direction][:, 2:]
        for g in gs
        if g[::direction][-1, 1] == mid - 3 * direction
    ]
    if not tail:
        return []
    x = np.array([g[-5:] for g in tail])
    offset = estimate(x, uv[::direction][-5:], cs, cp)
    rows = []
    for step in range(1, 6):
        _, actual = sample(store, mid + (step - 3) * direction)
        for width, curvature in [
            (2, 0),
            (3, 0),
            (5, 0),
            (7, 0),
            (9, 0),
            (13, 0),
            (7, 0.5),
            (9, 0.5),
            (13, 0.5),
            (13, 1),
        ]:
            px = project(adaptive(tail, step, width, curvature), cs, cp)
            for method, delta in [
                ("raw", 0),
                ("local", offset),
                ("shift", offset + [8, 0]),
            ]:
                dist = np.full((len(x), 4), 1.5)
                for c, targets in enumerate(actual):
                    pred = (px + delta)[:, c]
                    i, j = exclusive(pred, targets, 1.5).T
                    dist[i, c] = np.linalg.norm(pred[i] - targets[j], axis=1)
                rows.append(
                    dict(
                        mid=mid,
                        direction=direction,
                        step=step,
                        width=width,
                        curvature=curvature,
                        method=method,
                        n=len(x),
                        tight=((dist < 0.5).sum(1) >= 3).sum(),
                        wide=((dist < 1.5).sum(1) >= 3).sum(),
                        cost=dist.mean(),
                    )
                )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    cp, vp, cs, _ = load_parameters(
        root.parent / "jet_cal/conventional/parameters_Run1.yaml"
    )
    rows = []
    for s, name in [(8, "Sequence8"), (9, "Sqeuence9"), (10, "Sequence10")]:
        store = RunStore(root.parent / "jet_dec28" / f"full_{name}/run.zarr", mode="r")
        for path in sorted(root.glob(f"extra{s}_*.npz")):
            mid = int(path.stem.split("_")[1]) + (45 if "fresh" in sys.argv else 0)
            for direction in (1, -1):
                rows.extend(
                    dict(seq=s, **row)
                    for row in test(store, mid, cp, cs, vp, direction)
                )
    df = pd.DataFrame(rows)
    df.to_csv(
        root / ("fresh.csv" if "fresh" in sys.argv else "forecast.csv"), index=False
    )
    print(
        df.groupby(["step", "width", "curvature", "method"])[
            ["n", "tight", "wide"]
        ].sum()
    )
