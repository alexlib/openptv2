"""Test novel, mutually exclusive triples using only unused center detections."""

import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from openptv2.loco import observation_rays, project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE
from .motion_multiview import midpoint
from .motion_pairs import proposals
from .motion_stereo import jacobian, motion, project


def costs(J, v, q):
    """Project the stacked image velocities onto the realizable 3D subspace."""
    mat = J.reshape(-1, 6, 3)
    inv = np.linalg.pinv(mat)
    choices = np.array(list(product(range(3), repeat=3)))
    obs = v[:, np.arange(3), choices].reshape(len(v), 27, 6)
    local = q[:, np.arange(3), choices]
    world = obs @ inv.swapaxes(1, 2)
    fit = np.mean((world @ mat.swapaxes(1, 2) - obs) ** 2, axis=2) * 2
    penalty = np.mean(local**2, axis=2)
    return fit, penalty, world


def batch(t, store, cs, cp, synth, hide=False, release_pairs=False, bounds=None):
    lo, hi, bottom, top = bounds if bounds is not None else (-10, 75, -25, 30)
    base, ids = store.read_correspondences(t)
    if release_pairs:
        keep = (ids >= 0).sum(1) > 2
        base, ids = base[keep], ids[keep]
    if hide:
        keep = ~(ids >= 0).all(1)
        base, ids = base[keep], ids[keep]
    pts = []
    free = []
    rays = []
    paths = []
    trees = []
    for c in range(4):
        frames = [
            np.array([(z.x, z.y) for z in store.read_targets(c, f)])
            for f in range(t - 2, t + 3)
        ]
        u = frames[2]
        m = np.setdiff1d(np.arange(len(u)), ids[:, c])
        free.append(m)
        pts.append(u[m])
        rays.append(observation_rays(u[m], cs[c], cp))
        paths.append(tuple(x[m] for x in motion(frames, 4 if synth else 25, paths=3)))
        trees.append(cKDTree(u))
    chunks = []
    for a, b, c in combinations(range(4), 3):
        if not min(len(pts[k]) for k in (a, b, c)):
            continue
        if synth:
            i, j, d = proposals(pts[a], pts[b], cs[a], cs[b], cp)
            i, j = i[d < 2], j[d < 2]
        else:
            x, d = rays[a]
            y, g = rays[b]
            cross = np.cross(d[:, None], g[None])
            miss = np.abs(((x[:, None] - y[None]) * cross).sum(2)) / np.maximum(
                1e-12, np.linalg.norm(cross, axis=2)
            )
            i, j = np.where(miss < 0.12)
        if not len(i):
            continue
        x = midpoint(*(r[i] for r in rays[a]), *(r[j] for r in rays[b]))
        valid = (
            np.abs(x[:, 2]) <= 24.61
            if synth
            else (x[:, 2] >= bottom)
            & (x[:, 2] <= top)
            & (x[:, 0] >= lo)
            & (x[:, 0] <= hi)
        )
        if not valid.any():
            continue
        x, i, j = x[valid], i[valid], j[valid]
        d, k = cKDTree(pts[c]).query(project_pixels(x, cs[c], cp))
        m = d <= 3
        if not m.any():
            continue
        x = x[m]
        group = [(a, i[m]), (b, j[m]), (c, k[m])]
        cams = [cs[h] for h, l in group]
        uv = np.stack([pts[h][l] for h, l in group], 1)
        J = jacobian(x, cams, cp)
        x += (
            np.linalg.pinv(J.reshape(-1, 6, 3))
            @ (uv - project(x, cams, cp)).reshape(-1, 6, 1)
        )[:, :, 0]
        rms = np.sqrt(((project(x, cams, cp) - uv) ** 2).sum(2).mean(1))
        indices = np.full((len(x), 4), -1, int)
        for h, l in group:
            indices[:, h] = free[h][l]
        v, q = [np.stack([paths[h][p][l] for h, l in group], 1) for p in range(2)]
        fit, penalty, world = costs(J, v, q)
        held = 6 - a - b - c
        pix = project_pixels(x, cs[held], cp)
        hit = trees[held].query(pix)[0]
        ctrl = trees[held].query(pix + [8, 0])[0]
        chunks.append((x, indices, rms, fit, penalty, world, hit, ctrl))
    if not chunks:
        return None
    out = dict(
        zip(
            ["x", "ids", "rms", "fit", "penalty", "world", "hit", "ctrl"],
            [np.concatenate(part) for part in zip(*chunks)],
        )
    )
    out["distance"] = cKDTree(base).query(out["x"])[0]
    return out


def run(root, name):
    synth = name in ("stb", "extra")
    path = (
        CASE
        if synth
        else root.parent.parent
        / "jet_cal"
        / ("conventional" if name.endswith("6") else "sequence7")
    )
    cp, _, cs, _ = load_parameters(
        path / ("parameters_band.yaml" if synth else "parameters_Run1.yaml")
    )
    store = RunStore(
        path / ("res/run_band.zarr" if synth else "res/run.zarr"), mode="r"
    )
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    times = (
        [t for t in range(52, 98) if t % 5 != 2]
        if name == "extra"
        else range(2 if synth else 3, 99, 5)
    )
    for t in times:
        r = batch(t, store, cs, cp, synth, hide=name.startswith("hide"))
        if r is None:
            continue
        print(name, t, len(r["x"]), np.sum(r["rms"] < 0.5), flush=True)
        np.savez(dest / f"{t:02}.npz", **r)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        run(Path(sys.argv[1]).resolve(), name)
