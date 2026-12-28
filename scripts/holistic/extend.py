"""Offline bidirectional continuation for the pinhole test_STB case only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tifffile
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import comparison as comp


def cameras():
    world = json.loads((comp.CASE / "world.json").read_text())
    qm = np.array(world["Q"]) @ np.array(world["M"])
    matrices = []
    for i in range(1, 5):
        file = comp.MANIFEST.parent / "camFile" / f"cam{i}.txt"
        rows = [
            s
            for s in file.read_text().splitlines()
            if s.strip() and not s.startswith("#")
        ]

        def row(j):
            return np.fromstring(rows[j], sep=",")

        k = np.array([row(j) for j in range(4, 7)])
        rot = Rotation.from_rotvec(row(8)).as_matrix()
        matrices.append(k @ np.column_stack((rot @ qm.T, row(15))))
    return np.array(matrices)


def refine(pred, frame, P):
    """Estimate positions from clean peak neighbourhoods near motion predictions."""
    h = np.einsum("cij,nj->nci", P[:, :, :3], pred) + P[:, :, 3]
    uv = h[:, :, :2] / h[:, :, 2:]
    jac = (P[None, :, :2, :3] - uv[:, :, :, None] * P[None, :, 2:, :3]) / h[
        :, :, 2:, None
    ]
    offset = np.zeros_like(uv)
    valid = np.zeros(uv.shape[:2], bool)
    dy, dx = np.mgrid[-1:2, -1:2].reshape(2, -1)
    for c in range(4):
        img = tifffile.imread(comp.CASE / "img" / f"cam{c + 1}" / f"img{frame:05d}.tif")
        xx, yy = uv[:, c].T.round().astype(int)
        x = xx.clip(2, img.shape[1] - 3)
        y = yy.clip(2, img.shape[0] - 3)
        peak = img[y[:, None] + dy, x[:, None] + dx].argmax(axis=1)
        x = x + dx[peak]
        y = y + dy[peak]
        log = np.log(img[y[:, None] + dy, x[:, None] + dx].astype(float) + 0.5)
        # Log-Gaussian peak, refusing shoulders with inconsistent curvature.
        left, up, right, down = log[:, [3, 1, 5, 7]].T
        curvature = 2 * log[:, 4, None] - np.stack([left + right, up + down], axis=1)
        delta = (
            0.5
            * np.stack([right - left, down - up], axis=1)
            / np.maximum(curvature, 0.1)
        )
        offset[:, c] = np.stack([x, y], axis=1) + delta - uv[:, c]
        valid[:, c] = (
            (log[:, 4] > np.log(60))
            & (abs(curvature - 1.3) < 0.09).all(axis=1)
            & (abs(delta) < 0.53).all(axis=1)
        )
    a = jac * valid[:, :, None, None]
    normal = np.einsum("ncij,ncik->njk", a, a)
    rhs = np.einsum("ncij,nci->nj", a, offset)
    step = np.linalg.solve(normal + np.eye(3) * 0.01, rhs[:, :, None])[:, :, 0]
    err = np.linalg.norm(np.einsum("ncij,nj->nci", a, step) - offset, axis=2)
    ok = (
        (valid.sum(axis=1) >= 2)
        & ((err * valid).max(axis=1) < 0.055)
        & (np.linalg.norm(step, axis=1) < 0.024)
        & (np.linalg.eigvalsh(normal)[:, 0] > 25)
    )
    return pred + step, ok


def extend(frames):
    P = cameras()
    unique, count = np.unique(
        np.concatenate([k for k, x in frames.values()]), return_counts=True
    )
    keep = unique[(unique >= 0) & (count >= 5)]
    out = {}
    for f, (k, x) in frames.items():
        mask = np.isin(k, keep)
        out[f] = (k[mask].astype(np.int64), x[mask].astype(float))
    for sign in (1, -1):
        for f in range(2, 100) if sign == 1 else range(97, -1, -1):
            ids, pos = out[f]
            last, y = out[f - sign]
            prev, z = out[f - 2 * sign]
            key, i, j = np.intersect1d(last, prev, return_indices=True)
            missing = ~np.isin(key, ids)
            if not missing.any():
                continue
            key = key[missing]
            pred = 2 * y[i[missing]] - z[j[missing]]
            points, ok = refine(pred, f, P)
            ok &= cKDTree(pos).query(points)[0] > 0.05
            # Abstain on competing proposals.
            rows = np.flatnonzero(ok)
            rows = rows[cKDTree(points[rows]).query(points[rows], k=2)[0][:, 1] > 0.05]
            out[f] = (np.r_[ids, key[rows]], np.vstack((pos, points[rows])))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = {}
    for name, raw in [
        ("OpenLPT", comp.lpt(args.folder)),
        ("holistic", comp.stored(comp.CASE / "res/run_band_holistic.zarr")),
    ]:
        start = perf_counter()
        result = extend(raw)
        elapsed = perf_counter() - start
        report[name] = dict(seconds=elapsed, scores=comp.score(result, comp.truth()))
    print(json.dumps(report, indent=2, allow_nan=False))
