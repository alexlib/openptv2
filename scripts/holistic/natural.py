"""Paired, shadow-only tests of naturally competing five-frame bridges."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels

from .comparison import truth
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .motion_stereo import project
from .natural_flux import EXTRA
from .stream_replay import segments


def score(d, ids, s, a, b):
    """Axes are contest, permutation, particle, camera. Compare common views."""
    valid = (d <= 1.5) & (s > 0) & (a > 0) & (b > 0)
    common = valid.all((1, 2))
    same = (ids[:, :, 0] == ids[:, :, 1]) & valid.all(2)
    ref = (a + b) / 2
    solo = np.abs(np.log(np.maximum(s, 1) / np.maximum(ref, 1))).sum(2)
    joint = np.where(
        same,
        np.abs(np.log(np.maximum(s[:, :, 0], 1) / np.maximum(ref.sum(2), 1))),
        solo,
    )
    continuity = np.abs(np.log(np.maximum(a, 1) / np.maximum(b, 1))).sum(2)

    def pool(z):
        return (z * common[:, None]).sum(2) / (
            2 * np.maximum(common.sum(1, keepdims=True), 1)
        )

    return (
        common.sum(1),
        (same & common[:, None]).any((1, 2)),
        pool(solo),
        pool(joint),
        pool(continuity),
    )


def trial(root, seq, first, folder, omit, gt):
    x, g, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, None if seq else EXTRA.get(first)
    )
    flux = [
        [
            np.load(
                (root.parent / "appear19" if seq else root)
                / f"{seq}_{first + t}_{c}.npy"
            ).astype(float)
            for c in range(4)
            if c != omit
        ]
        for t in range(len(x))
    ]
    buckets = [[] for _ in x]
    for chain in segments(g):
        for j in range(2, len(chain) - 2):
            buckets[chain[j][0]].append([i for _, i in chain[j - 2 : j + 3]])
    labels = {}

    def lab(k):
        if k not in labels:
            m = gt["frame"] == first + k + 1
            idx = _match(x[k], gt["pos_mm"][m], 0.03)
            labels[k] = np.where(idx >= 0, gt["particle_id"][m][idx], -1)
        return labels[k]

    for t, rows in enumerate(buckets):
        if len(rows) < 2:
            continue
        l, i, _, j, h = np.array(rows).T
        left, right = x[t - 1][i], x[t + 1][j]
        pairs = cKDTree((left + right) / 2).query_pairs(r, output_type="ndarray")
        p = np.stack([pairs, pairs], 1)
        q = np.stack([pairs, pairs[:, ::-1]], 1)
        vel = right[q] - left[p]
        ok = (np.linalg.norm(vel, axis=-1) <= r).all((1, 2))
        p, q, vel = p[ok], q[ok], vel[ok]
        if not len(p):
            continue
        mid = (left[p] + right[q]) / 2
        pix = project(mid.reshape(-1, 3), cs, cp).reshape(*p.shape, len(cs), 2)
        d, ids = np.stack(
            [cKDTree(u).query(pix[..., c, :]) for c, u in enumerate(uv[t])], -1
        )
        ids = ids.astype(int)
        keep = ((d <= 1.5).sum(-1) >= 2).all((1, 2))
        if not keep.any():
            continue
        p, q, vel, mid, d, ids = [v[keep] for v in (p, q, vel, mid, d, ids)]

        def read(k, z):
            return np.stack([v[z[..., c]] for c, v in enumerate(flux[k])], -1)

        def flank(k, u, v):
            z, w = own[t + k][u], own[t + 2 * k][v]
            return np.where(
                (z >= 0) & (w >= 0), (read(t + k, z) + read(t + 2 * k, w)) / 2, 0
            )

        a, b = flank(-1, i, l)[p], flank(1, j, h)[q]
        n, shared, solo, joint, change = score(d, ids, read(t, ids), a, b)
        geo = np.minimum(d / 1.5, 1).mean((2, 3))
        motion = geo + sum(
            np.linalg.norm(vel - 2 * v, axis=-1).mean(2)
            for v in ((left - x[t - 2][l])[p], (x[t + 2][h] - right)[q])
        ) / (2 * r)
        costs = dict(
            geo=geo,
            motion=motion,
            solo=motion + 0.25 * solo,
            joint=motion + 0.25 * joint,
            change=motion + 0.25 * change,
            combined=motion + 0.25 * (joint + change),
        )
        if seq:
            xy = project_pixels(mid.reshape(-1, 3), allcs[omit], cp)
            dist = cKDTree(data[t][omit]).query(xy)[0].reshape(p.shape)
            value = (dist <= 1.5).sum(2)
        else:
            u, v = lab(t - 1)[i[p]], lab(t + 1)[j[q]]
            valid = (
                (u >= 0).all(2)
                & (v >= 0).all(2)
                & (u[:, :, 0] != u[:, :, 1])
                & (v[:, :, 0] != v[:, :, 1])
            )
            value = np.where(valid, (u == v).sum(2), -1)
        yield pd.DataFrame(
            dict(
                seq=seq,
                first=first,
                omit=omit,
                t=t,
                n=n,
                shared=shared,
                stay=value[:, 0],
                swap=value[:, 1],
                **{k: z[:, 0] - z[:, 1] for k, z in costs.items()},
            )
        )


def run(root):
    gt = truth()
    cases = [
        (0, t, f, -1) for t, f in {**BLOCKS, **dict.fromkeys(EXTRA, "geo14")}.items()
    ] + [
        (s, t, f, c)
        for c in range(4)
        for t, f in [(1, "band46"), (53, "stereo46")]
        for s in (6, 7)
    ]
    for s, t, f, c in cases:
        rows = list(trial(root, s, t, f, c, gt))
        print(s, t, c, sum(map(len, rows)), flush=True)
        if rows:
            pd.concat(rows).to_csv(root / f"pair_{s}_{t}_{c}.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
