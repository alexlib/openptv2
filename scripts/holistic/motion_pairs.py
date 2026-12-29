"""Before stereo assignment, test epipolar motion on actual test_STB detections."""

import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import observation_rays, project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, MANIFEST
from .metrics import _match
from .motion_stereo import motion


def lines(u, ca, cb, cp):
    # Only test_STB here. Plane intersections delimit a pinhole segment.
    origin, direction = observation_rays(u, ca, cp)

    def at(z):
        return project_pixels(
            origin + direction * ((z - origin[:, 2]) / direction[:, 2])[:, None], cb, cp
        )

    a, b = at(-24.61), at(24.61)
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    unit = delta / length[:, None]
    normal = np.c_[-unit[:, 1], unit[:, 0]]
    return a, unit, length, np.c_[normal, -(normal * a).sum(1)]


def proposals(u, y, ca, cb, cp):
    a, unit, length, line = lines(u, ca, cb, cp)
    # Sample the segment, then filter exact distances.
    steps = np.maximum(1, np.ceil(length / 12)).astype(int)
    index = np.repeat(np.arange(len(u)), steps)
    r = np.arange(len(index)) - np.repeat(steps.cumsum() - steps, steps)
    sample = (
        a[index] + unit[index] * (length[index] * (r + 0.5) / steps[index])[:, None]
    )
    grid = cKDTree(sample).sparse_distance_matrix(
        cKDTree(y), np.hypot(6, 3) + 1e-6, output_type="coo_matrix"
    )
    i, j = np.divmod(
        np.unique(index[grid.row].astype(np.int64) * len(y) + grid.col), len(y)
    )
    dist = np.abs((line[i, :2] * y[j]).sum(1) + line[i, 2])
    along = ((y[j] - a[i]) * unit[i]).sum(1)
    valid = (along >= 0) & (along <= length[i]) & (dist <= 3)
    return i[valid], j[valid], dist[valid]


def rate(u, v, y, w, i, j, ca, cb, cp):
    h = 0.01

    def error(sign):
        line = lines(u + sign * h * v, ca, cb, cp)[-1]
        return (line[i, :2] * (y[j] + sign * h * w[j])).sum(1) + line[i, 2]

    return np.abs((error(1) - error(-1)) / (2 * h))


def run(dest):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    s = RunStore(CASE / "res/run_band.zarr", mode="r")

    @lru_cache(maxsize=24)
    def pts(t, i):
        return np.asarray([(z.x, z.y) for z in s.read_targets(i, t)])

    rng = np.random.default_rng(471)
    frames = list(range(2, 48, 5)) + list(range(52, 98, 5))
    truth = pd.read_csv(MANIFEST)
    target = dest / "pairs"
    target.mkdir(exist_ok=True)
    for t in frames:
        tab = truth[truth.runtime_frame_0based == t]
        rows = []
        for c in range(4):
            u = pts(t, c)
            v, q = motion([pts(t + k, c) for k in range(-2, 3)], 4)
            vis = tab[tab[f"cam{c + 1}_rendered"] == 1]
            xy = vis[[f"cam{c + 1}_u", f"cam{c + 1}_v"]].values + 0.5
            m = _match(u, xy, 1.0)
            ids = np.where(m >= 0, vis.track_id.to_numpy()[m], -1)
            rows.append((u, v, q, ids, rng.permutation(v)))
        batches = []
        for a, b in combinations(range(4), 2):
            u, v, q, g, z = rows[a]
            y, w, p, k, r = rows[b]
            subset = rng.choice(len(u), 500, replace=False)
            i, j, d = proposals(u[subset], y, cs[a], cs[b], cp)
            args = (i, j, cs[a], cs[b], cp)
            real = rate(u[subset], v[subset], y, w, *args)
            ctrl = rate(u[subset], z[subset], y, r, *args)
            ix = subset[i]
            good = (q[ix] <= 1.25) & (p[j] <= 1.25)
            identity = np.where(
                (g[ix] >= 0) & (k[j] >= 0), (g[ix] == k[j]).astype(int), -1
            )
            batches.append(
                np.c_[
                    np.full(len(i), 10 * a + b),
                    ix,
                    d,
                    real,
                    ctrl,
                    good,
                    identity,
                    np.minimum(q[ix], 1.25) ** 2 + np.minimum(p[j], 1.25) ** 2,
                ]
            )
        out = np.vstack(batches)
        print(t, len(out), np.sum(out[:, 6] == 1), flush=True)
        np.save(target / f"{t:02}.npy", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
