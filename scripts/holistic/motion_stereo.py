"""Time-symmetric 2D alternatives, velocity triangulation and fixed-cloud audit."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match


def motion(frames, radius, *, paths=None):
    """Pick an image path per detection with no dependence on 3D points."""
    a, b, u, c, d = frames
    # Every plausible pair from the two inner frames. Put a ceiling on outer penalties.
    pairs = cKDTree(b).sparse_distance_matrix(
        cKDTree(c), 2 * radius, output_type="coo_matrix"
    )
    i, j = pairs.row, pairs.col
    mid = (b[i] + c[j]) / 2
    match = cKDTree(mid).sparse_distance_matrix(
        cKDTree(u), 2.0, output_type="coo_matrix"
    )
    h, k = match.row, match.col
    i, j = i[h], j[h]
    v = (c[j] - b[i]) / 2
    l, il = cKDTree(a).query(b[i] - v)
    r, ir = cKDTree(d).query(c[j] + v)
    cost = match.data**2 + 0.125 * (np.minimum(l, 2) ** 2 + np.minimum(r, 2) ** 2)
    # Symmetric tie break by unordered coordinates.
    ix = np.lexsort(
        (abs(v[:, 0]), v[:, 0] * v[:, 1], (v * v).sum(1), mid[h, 1], mid[h, 0], cost, k)
    )
    rows, first = np.unique(k[ix], return_index=True)
    if paths is not None:
        if paths < 1:
            raise ValueError("paths must be positive")
        rank = np.arange(len(ix)) - np.repeat(first, np.diff(np.r_[first, len(ix)]))
        take = rank < paths
        vel = np.zeros((len(u), paths, 2))
        quality = np.full((len(u), paths), np.inf)
        key = k[ix[take]], rank[take]
        vel[key] = v[ix[take]]
        quality[key] = np.sqrt(cost[ix[take]])
        return vel, quality
    best = ix[first]
    vel = np.zeros_like(u, dtype=float)
    quality = np.full(len(u), np.inf)
    vel[rows] = v[best]
    quality[rows] = np.sqrt(cost[best])
    return vel, quality


def project(x, cs, cp):
    return np.stack([project_pixels(x, c, cp) for c in cs], 1)


def jacobian(x, cs, cp, eps=0.001):
    return np.stack(
        [
            (project(x + e, cs, cp) - project(x - e, cs, cp)) / (2 * eps)
            for e in eps * np.eye(3)
        ],
        -1,
    )


def velocity(j, v, m):
    a = np.where(m[:, :, None, None], j, 0.0).reshape(len(j), -1, 3)
    y = np.where(m[:, :, None], v, 0.0).reshape(len(j), -1, 1)
    fit = np.linalg.pinv(a, rcond=1e-8) @ y
    e = (a @ fit - y).reshape(len(j), -1, 2)
    return fit[:, :, 0], np.sqrt((e**2).sum((1, 2)) / np.maximum(1, m.sum(1)))


def evidence(x, ids, pts, cs, cp, t, radius):
    u = np.zeros((len(x), len(cs), 2))
    v = np.zeros_like(u)
    q = np.full(ids.shape, np.inf)
    seen = ids >= 0
    for i in range(len(cs)):
        fr = [pts(f, i) for f in range(t - 2, t + 3)]
        vel, qual = motion(fr, radius)
        m = seen[:, i]
        k = ids[m, i]
        u[m, i] = fr[2][k]
        v[m, i] = vel[k]
        q[m, i] = qual[k]
    j = jacobian(x, cs, cp)
    pos = np.sqrt((((project(x, cs, cp) - u) ** 2).sum(2) * seen).sum(1) / seen.sum(1))
    mask = q <= 1.25
    vel, err = velocity(j, v, mask)
    rng = np.random.default_rng(900 + t)
    shuffled = v.copy()
    for i in range(len(cs)):
        m = mask[:, i]
        shuffled[m, i] = rng.permutation(v[m, i])
    _, control = velocity(j, shuffled, mask)
    return dict(
        pos=pos,
        views=seen.sum(1),
        motion_views=mask.sum(1),
        vel=vel,
        err=err,
        control=control,
        quality=(np.minimum(q, 1.25) ** 2 * seen).sum(1) / seen.sum(1),
        v=v,
        q=q,
    )


def run(folder, name):
    synth = name == "stb"
    src = (
        CASE
        if synth
        else folder.parent
        / "jet_cal"
        / ("conventional" if name == "jet6" else "sequence7")
    )
    cp, _, cs, _ = load_parameters(
        src / ("parameters_band.yaml" if synth else "parameters_Run1.yaml")
    )
    s = RunStore(src / ("res/run_band.zarr" if synth else "res/run.zarr"), mode="r")

    @lru_cache(maxsize=24)
    def pts(f, c):
        return np.array([(z.x, z.y) for z in s.read_targets(c, f)]).reshape(-1, 2)

    if synth:
        g = truth()
    dest = folder / name
    dest.mkdir(exist_ok=True)
    for t in list(range(2, 48)) + list(range(52, 98)):
        f = t if synth else t + 1
        x, ids = s.read_correspondences(f)
        row = evidence(x, ids, pts, cs, cp, f, 4 if synth else 25)
        if synth:
            m = g["frame"] == f + 1
            for tol in [0.03, 0.10]:
                k = _match(x, g["pos_mm"][m], tol)
                row[str(tol)] = np.where(k >= 0, g["particle_id"][m][k], -1)
        np.savez(dest / f"{t:02}.npz", **row)
        if t % 10 == 2:
            print(name, t, len(x), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2])
