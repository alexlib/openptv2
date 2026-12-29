"""Five-frame trajectory fit on fixed central correspondences. Times in frames."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .motion_stereo import jacobian, project


def solve(x, obs, valid, cs, cp, degree):
    times = np.arange(-2, 3, dtype=float)
    basis = np.stack([times**i for i in range(degree + 1)], 1)
    coeff = np.zeros((len(x), degree + 1, 3))
    coeff[:, 0] = x
    # Linearize every image about the central point. Fix the 3D seed if rank deficient.
    j = jacobian(x, cs, cp)
    a = (
        j[:, None, :, :, None, :]
        * basis[None, :, None, None, :, None]
        * valid[:, :, :, None, None, None]
    ).reshape(len(x), -1, 3 * (degree + 1))
    delta = ((obs - project(x, cs, cp)[:, None]) * valid[:, :, :, None]).reshape(
        len(x), -1, 1
    )
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    ok = s[:, -1] > s[:, 0] * 1e-5
    step = vt.swapaxes(1, 2) @ (
        (u.swapaxes(1, 2) @ delta) / np.maximum(s[:, :, None], 1e-9)
    )
    coeff[ok] += step.reshape(coeff.shape)[ok]
    return coeff, ok


def run(root):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    s = RunStore(CASE / "res/run_band.zarr", mode="r")
    g = truth()

    @lru_cache(maxsize=24)
    def pts(f, c):
        return np.array([(w.x, w.y) for w in s.read_targets(c, f)])

    records = []
    for t in range(52, 98, 5):
        row = np.load(root / "stb" / f"{t:02}.npz")
        x, ids = s.read_correspondences(t)
        # The truth mask is applied after fitting. Tracks never supplied.
        v = row["v"]
        q = row["q"]
        obs = np.zeros((len(x), 5, 4, 2))
        valid = np.zeros(obs.shape[:-1], bool)
        for i in range(4):
            m = ids[:, i] >= 0
            u = pts(t, i)[ids[m, i]]
            obs[m, 2, i] = u
            valid[m, 2, i] = True
            for k in [-2, -1, 1, 2]:
                y = pts(t + k, i)
                dist, idx = cKDTree(y).query(u + k * v[m, i])
                obs[m, k + 2, i] = y[idx]
                valid[m, k + 2, i] = (dist <= 1.5) & (q[m, i] <= 1.25)
        linear, ok = solve(x, obs, valid, cs, cp, 1)
        quad, ok2 = solve(x, obs, valid, cs, cp, 2)
        if t == 52:
            for degree, est in [(1, linear), (2, quad)]:
                rev, _ = solve(
                    x[:500], obs[:500, ::-1], valid[:500, ::-1], cs, cp, degree
                )
                assert np.allclose(
                    rev,
                    est[:500] * (-1.0) ** np.arange(degree + 1)[None, :, None],
                    atol=1e-8,
                )
        # Reject corrections with weak support or large projected residuals.
        path = (
            linear[:, 0, None, :]
            + linear[:, 1, None, :] * np.arange(-2, 3)[None, :, None]
        )
        residual = np.linalg.norm(
            project(path.reshape(-1, 3), cs, cp).reshape(obs.shape) - obs, axis=-1
        )
        gate = (
            ok
            & (valid.sum(2).min(1) >= 3)
            & (np.max(residual * valid, axis=(1, 2)) < 0.6)
        )
        gt = row["0.1"]
        print(
            "different assigned IDs",
            int(np.sum((row["0.03"] >= 0) & (gt != row["0.03"]))),
        )
        coords = []
        for k in [-1, 0, 1]:
            mask = g["frame"] == t + 1 + k
            lookup = dict(zip(g["particle_id"][mask], g["pos_mm"][mask]))
            coords.append(np.array([lookup.get(i, [np.nan] * 3) for i in gt]))
        before, y, after = coords

        def norm(a):
            return np.linalg.norm(a, axis=1)

        lookup03 = dict(
            zip(g["particle_id"][g["frame"] == t + 1], g["pos_mm"][g["frame"] == t + 1])
        )
        y03 = np.array([lookup03.get(i, [np.nan] * 3) for i in row["0.03"]])
        records.append(
            np.c_[
                gt,
                row["0.03"],
                gate,
                ok,
                ok2,
                norm(x - y),
                norm(linear[:, 0] - y),
                norm(quad[:, 0] - y),
                norm(linear[:, 1] - (after - before) / 2),
                norm(quad[:, 1] - (after - before) / 2),
                norm(2 * quad[:, 2] - (after - 2 * y + before)),
                norm(after - 2 * y + before),
                norm(x - y03),
                norm(linear[:, 0] - y03),
                norm(quad[:, 0] - y03),
            ]
        )
        print(t, gate.sum(), flush=True)
    data = np.vstack(records)
    np.save(root / "window.npy", data)
    for col in [1, 0]:
        vals = data[:, 12:15] if col else data[:, 5:8]
        mask = data[:, col] >= 0
        print(
            "central errors and conditional quadratic",
            col,
            np.percentile(
                np.c_[vals, np.where(data[:, 2] > 0, vals[:, 2], vals[:, 0])][mask],
                [50, 90, 99],
                axis=0,
            ),
        )
        print("matched and gated", mask.sum(), (mask & (data[:, 2] > 0)).sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
