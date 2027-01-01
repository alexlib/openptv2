"""Compare local trajectory fits at fixed assignments and rotated camera holdouts."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .motion_stereo import project
from .ray_cache import config
from .ray_fit import adaptive_fit, design, fit, observations, uncertainty
from .stream_stereo import exclusive


def baseline(paths, degree=2):
    # Reproduce the robust acceleration and retain the fitted positions too.
    d = design(degree)
    w = np.ones(paths.shape[:2])
    for _ in range(6):
        left = d.T * w[:, None, :]
        calc = d @ np.linalg.solve(left @ d, left @ paths)
        e = np.linalg.norm(paths - calc, axis=2)
        w = 1 / (
            1
            + (e / (1.5 * np.maximum(np.median(e, axis=1, keepdims=True), 1e-10))) ** 2
        )
    acc = np.diff(calc[:, 2:7], n=2, axis=1)
    return calc, acc


def heldout(pred, cs, cp, omit, data):
    times = data["times"][:, None] + np.arange(-1, 2)
    px = project(pred[:, 3:6].reshape(-1, 3), [cs[omit]], cp)[:, 0].reshape(
        *times.shape, 2
    )
    dist = np.full(times.shape, np.inf)
    for t in np.unique(times):
        i, k = np.nonzero(times == t)
        pts = data[f"held{t}"]
        a, b = exclusive(px[i, k], pts, 1.5).T
        dist[i[a], k[a]] = np.linalg.norm(px[i[a], k[a]] - pts[b], axis=1)
    return dist


def run(root, seq, first, omit):
    cs, cp = config(root, seq)
    data = dict(np.load(root / f"{seq}_{first}_{omit}.npz"))
    paths = data["paths"]
    floor = 0.4 if seq else 0.05
    start = perf_counter()
    j, res, valid = observations(
        paths, data["pixels"], [c for i, c in enumerate(cs) if i != omit], cp
    )
    prep = perf_counter() - start
    cov = uncertainty(j, res, valid, floor)[:, 3:6]
    risk = np.sqrt(np.trace(cov, axis1=-2, axis2=-1))
    if not seq:
        true = data["ref"]
        acc = np.diff(true[:, 2:7], n=2, axis=1)
        mag = np.linalg.norm(acc, axis=2)
    for name in [
        "raw",
        "robust",
        "geometry",
        "residual",
        "ray",
        "cubic",
        "offset",
        "offset3",
        "xyz3",
        "linear",
        "adaptive",
        "bounded",
        "bounded3",
        "blend",
        "fast",
    ]:
        start = perf_counter()
        if name == "raw":
            pred = paths
            est = np.diff(paths[:, 2:7], n=2, axis=1)
        elif name in ("robust", "xyz3"):
            pred, est = baseline(paths, 3 if name == "xyz3" else 2)
        elif name == "fast":
            pred, est = adaptive_fit(paths, j, res, valid, floor, "fast")
        elif name in ("adaptive", "blend"):
            pred, est = adaptive_fit(
                paths, j, res, valid, floor, "bounded" if name == "blend" else "offset"
            )
        else:
            pred, est = fit(
                paths,
                j,
                res,
                valid,
                floor,
                "ray" if name in ("linear", "cubic") else name.rstrip("3"),
                3
                if name in ("cubic", "offset3", "bounded3")
                else 1
                if name == "linear"
                else 2,
            )
        ms = (
            perf_counter()
            - start
            + (prep if name not in ("raw", "robust", "xyz3") else 0)
        ) * 1000
        if name in ("blend", "fast"):
            mode = "fast" if name == "fast" else "bounded"
            check = adaptive_fit(
                paths[:, ::-1],
                j[:, ::-1, ::-1],
                res[:, ::-1, ::-1],
                valid[:, ::-1, ::-1],
                floor,
                mode,
            )
            for value, rev in zip((pred, est), check, strict=True):
                np.testing.assert_allclose(value, rev[:, ::-1], rtol=0, atol=1e-9)
        if seq:
            dist = heldout(pred, cs, cp, omit, data)
        else:
            dist = np.linalg.norm(pred[:, 3:6] - true[:, 3:6], axis=2)
        masks = {
            "all": risk > 0,
            "low": risk <= np.quantile(risk, 0.25),
            "high": risk >= np.quantile(risk, 0.75),
        }
        if not seq:
            masks["fast"] = mag >= np.quantile(mag, 0.9)
        for subset, m in masks.items():
            row = dict(
                seq=seq,
                first=first,
                omit=omit,
                method=name,
                subset=subset,
                n=m.sum(),
                ms=ms,
            )
            if not seq:
                a = acc[m]
                b = est[m]
                row.update(
                    relative=np.linalg.norm(b - a) / np.linalg.norm(a),
                    gain=(a * b).sum() / (a * a).sum(),
                    rms=np.linalg.norm(b) / np.linalg.norm(a),
                    p99_um=np.quantile(dist[m], 0.99) * 1000,
                    median_um=np.median(dist[m]) * 1000,
                    over10=sum(dist[m] > 0.01),
                    above3=sum(dist[m] > 3 * risk[m]),
                )
            else:
                row.update(
                    hits=sum(dist[m] <= 1.5),
                    tight=sum(dist[m] <= 0.5),
                    joins=sum((dist <= 1.5).sum(1) >= 2) if subset == "all" else None,
                )
            yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for args in [(0, t, -1) for t in (13, 39, 59, 78, 26, 0)] + [
        (s, t, c) for t in [1, 53] for s in (6, 7) for c in range(4)
    ]:
        rows.extend(run(root, *args))
        pd.DataFrame(rows).to_csv(root / "results.csv", index=False)
