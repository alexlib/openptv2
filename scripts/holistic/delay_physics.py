"""Evaluate reconstructed centers on gaps with independently matched endpoints."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .delay_bridge import recover
from .delay_data import WINDOWS
from .ghost_compete import allocate
from .ghost_trial import targets
from .metrics import _match
from .skip_track import track


def quadratic(paths, iterations=0):
    """Estimate one acceleration vector per nine-point path, in length/frame²."""
    t = np.arange(-4, 5, dtype=float)
    design = np.stack([np.ones_like(t), t, t * t / 2], axis=1)
    weights = np.ones(paths.shape[:2])
    for _ in range(iterations + 1):
        left = design.T * weights[:, None, :]
        coef = np.linalg.solve(left @ design, left @ paths)
        error = np.linalg.norm(paths - design @ coef, axis=2)
        scale = np.maximum(np.median(error, axis=1, keepdims=True), 1e-10)
        weights = 1 / (1 + (error / (1.5 * scale)) ** 2)
    return np.repeat(coef[:, 2:3], 3, axis=1)


def audit(root, first, folder, gt):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    store = RunStore(root.parent / folder / "stream.zarr", mode="r")
    frames = range(first, first + 13)
    uv = [targets(store, t) for t in frames]
    x = [None] * 13
    used = [None] * 13
    tab = []
    labels = {}
    for k, t in enumerate(frames):
        m = gt["frame"] == t + 1
        p = gt["particle_id"][m]
        tab.append(pd.DataFrame(gt["pos_mm"][m], index=p))
        if k % 2 == 0:
            x[k], used[k] = store.read_correspondences(t)
            idx = _match(x[k], tab[k].values, 0.03)
            labels[k] = np.where(idx >= 0, p[idx], -1)
    links, seen = track(x, uv, cs, cp, 0.4, allocate, 0.5, True, symmetric=True)
    for t, ids in seen.items():
        used[t] = ids
    accepted, _ = recover(x, links, uv, used, cs, cp, 0.4)
    prev = {(u, j): i for t, i, u, j in links}
    nxt = {(t, i): j for t, i, u, j in links}
    counts = dict(same=0, unknown=0, switch=0)
    rows = []
    for (t, i, j), pos, ids in accepted:
        a, b = labels[t][i], labels[t + 4][j]
        kind = "unknown" if min(a, b) < 0 else "same" if a == b else "switch"
        counts[kind] += 1
        if kind == "same":
            true = np.stack([tab[u].loc[a].values for u in range(t, t + 5)])
            measured = np.vstack((x[t][i], pos, x[t + 4][j]))
            l = prev[t, i]
            r = nxt[t + 4, j]
            path = np.vstack(
                [
                    x[t - 2][prev[t - 1, l]],
                    x[t - 1][l],
                    measured,
                    x[t + 5][r],
                    x[t + 6][nxt[t + 5, r]],
                ]
            )
            rows.append((true, measured, (ids >= 0).sum(1), path))
    truth_xyz, fit, views, paths = map(np.stack, zip(*rows))
    delta = np.diff(truth_xyz, n=2, axis=1)
    estimated = np.diff(fit, n=2, axis=1)
    err = np.linalg.norm(truth_xyz[:, 1:4] - fit[:, 1:4], axis=2)
    mag = np.linalg.norm(delta, axis=2)
    for method, est in [
        ("raw", estimated),
        ("quadratic", quadratic(paths)),
        ("robust", quadratic(paths, 5)),
    ]:
        for name, m in [
            ("all", views >= 2),
            ("two", views == 2),
            ("more", views > 2),
            ("top10", mag >= np.quantile(mag, 0.9)),
        ]:
            a = delta[m]
            b = est[m]
            yield dict(
                first=first,
                method=method,
                relative_rmse=np.linalg.norm(a - b) / np.linalg.norm(a),
                **counts,
                subset=name,
                points=m.sum(),
                median_um=np.median(err[m]) * 1000,
                p99_um=np.quantile(err[m], 0.99) * 1000,
                over30um=sum(err[m] > 0.03),
                gain=(a * b).sum() / (a * a).sum(),
                rms_ratio=np.sqrt((b * b).sum() / (a * a).sum()),
            )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    df = pd.DataFrame(
        [
            r
            for first, folder in {59: "delay8_stb", **WINDOWS}.items()
            for r in audit(root, first, folder, gt)
        ]
    )
    print(df.to_string(index=False))
    df.to_csv(root / "physics.csv", index=False)
