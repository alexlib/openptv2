"""Controlled assignment test. Oracle selects two possible partners, never their order."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import benchmark as bm
from .support import view_reader
from .templates import learn


def explained(y, a, b):
    """Squared signal explained by two non-negative amplitudes, counting each pixel once."""
    aa, bb, ab, ay, by = a @ a, b @ b, a @ b, a @ y, b @ y
    best = max(max(0.0, ay) ** 2 / max(aa, 1e-12), max(0.0, by) ** 2 / max(bb, 1e-12))
    det = aa * bb - ab * ab
    if det > 1e-10 * aa * bb:
        u, v = (ay * bb - by * ab) / det, (by * aa - ay * ab) / det
        if u >= 0 and v >= 0:
            best = max(best, u * ay + v * by)
    return best


def evidence(view, coords, lib, c):
    """Both assignments use the identical union of four projected 7x7 supports."""
    uv = np.rint(coords).astype(int)
    low = uv.min(axis=0) - 3
    high = uv.max(axis=0) + 4
    if (low < 0).any() or (high > view.shape[::-1]).any():
        return None
    # Limit storage to the union even for widely separated hypotheses.
    centers = uv[:, 1] * view.shape[1] + uv[:, 0]
    offsets = (np.arange(-3, 4)[:, None] * view.shape[1] + np.arange(-3, 4)).ravel()
    ix, inv = np.unique(centers[:, None] + offsets, return_inverse=True)
    raw = view.take(ix)
    y = raw.astype(float) - np.median(raw)
    designs = np.zeros((4, len(y)))
    for r, ((dx, dy), indices) in enumerate(zip(coords - uv, inv.reshape(4, 49))):
        designs[r, indices] = lib.kernel(c, dx, dy).ravel()
    centers = y[np.searchsorted(ix, centers)]
    light = np.clip(centers / 100, 0, 1).reshape(2, 2).mean(axis=1)
    y[raw == 255] = 0
    designs[:, raw == 255] = 0
    joint = np.array([explained(y, *pair) for pair in designs.reshape(2, 2, -1)]) / max(
        y @ y, 1.0
    )
    return np.stack((light, joint))


def curve(a, b, va, vb, dt, u):
    """Cubic Hermite path. Missing endpoint slopes imply linear interpolation."""
    linear = a + (b - a) * u
    secant = (b - a) / dt
    correction = dt * u * (1 - u) * ((1 - u) * (va - secant) - u * (vb - secant))
    return linear + np.where(np.isfinite(correction), correction, 0.0)


def compare(P, Q, V, W, A, B, images, lib, dt, scale, steps=None, slopes=None):
    """Columns 0 and 1 mean direct and swapped. No identity inputs."""
    # Both hypotheses require the same four endpoint observations per camera.
    cams = np.where(np.isfinite(A + B).all(axis=(0, 2)))[0]
    scores = []
    for step in steps if steps is not None else range(1, dt):
        frames = images(step)
        for c in cams:
            coords = np.concatenate(
                [
                    A[:, c] + (end - A[:, c]) * (step / dt)
                    for end in (B[:, c], B[::-1, c])
                ]
            )
            if slopes is not None:
                va, vb = slopes
                coords = np.concatenate(
                    [
                        curve(A[:, c], end, va[:, c], v, dt, step / dt)
                        for end, v in ((B[:, c], vb[:, c]), (B[::-1, c], vb[::-1, c]))
                    ]
                )
            data = evidence(frames[c], coords, lib, c)
            if data is not None:
                scores.append(data)
    if not scores:
        return None
    light, joint = np.mean(scores, axis=0)
    motion = []
    for q, w in ((Q, W), (Q[::-1], W[::-1])):
        df = np.linalg.norm(P + dt * V - q, axis=1)
        db = np.linalg.norm(q - dt * w - P, axis=1)
        motion.append(np.hypot(df, db).mean() / (np.sqrt(2) * scale * dt))
    m = np.array(motion)
    scores = [m, m - 5 * light, m - 5 * joint, -light, -joint]
    if slopes is not None:
        va, vb = slopes
        valid = np.isfinite(A + B + va + vb).all(axis=(0, 2))
        # Integrated squared acceleration of the cubic multiplied by dt^3.
        # Compare like-for-like over the same cameras under both assignments.
        kinematic = []
        for end, ve in ((B, vb), (B[::-1], vb[::-1])):
            mid = end - A - 0.5 * dt * (va + ve)
            acc = 12 * mid**2 + (dt * (va - ve)) ** 2
            kinematic.append(float(np.mean(acc[:, valid])) if valid.any() else np.nan)
        scores.append(kinematic if valid.any() else m)
    return np.array(scores)


def slope(t, i, links, pix):
    key = (t, i)
    values = []
    for _ in range(5):
        if key not in links:
            break
        key = links[key]
        u, j = key
        values.append((pix[u][j] - pix[t][i]) / (u - t))
    return np.ma.median(np.ma.masked_invalid(values), axis=0).filled(np.nan)


def run(root, stress=False, curved=False, alternate=False):
    d = root / "syn1/test"
    xyz, edges, pix = bm.reference.load_reference(d, 1, 400)
    lib = learn(d, pix)
    views, order = view_reader(d)
    truth = dict(np.load(root / "truth/truth.npz"))
    ids = bm.labels(xyz, truth, 0.35)
    merged, _ = bm.visibility(root, truth)
    prev = {(g, j): (f, i) for f, i, g, j in edges}
    nxt = {v: k for k, v in prev.items()}
    rng = np.random.default_rng(20261225)

    def velocity(key, links):
        v = []
        for _ in range(3):
            if key not in links:
                break
            t, i = key
            key = links[key]
            u, j = key
            v.append((xyz[u][j] - xyz[t][i]) / (u - t))
        if v:
            return np.median(v, axis=0)

    for lo in (101, 201, 301):
        vel = {
            (f, i): xyz[g][j] - xyz[f][i]
            for f, i, g, j in edges
            if lo <= f < g < lo + 100
        }
        scale = max(
            np.median(
                [
                    np.linalg.norm(v - vel[nxt[k]])
                    for k, v in vel.items()
                    if nxt[k] in vel
                ]
            ),
            0.1 * np.median(np.linalg.norm(list(vel.values()), axis=1)),
            1e-9,
        )
        for f in (
            range(lo + 7, lo + 35, 7)
            if alternate
            else range(lo + 4, lo + (39 if stress else 90), 7 if stress else 15)
        ):
            for dt in (18, 36, 60) if stress else (3, 6, 9):
                g = f + dt
                end = {
                    pid: i for i, pid in enumerate(ids[g]) if pid >= 0 and (g, i) in nxt
                }
                left = [
                    i for i, pid in enumerate(ids[f]) if pid in end and (f, i) in prev
                ]
                pairs = sorted(cKDTree(xyz[f][left]).query_pairs(1.5))
                steps = range(dt // 6, dt, dt // 6) if stress else range(1, dt)
                imgs = {f + t: views(f + t)[order] for t in steps}
                for a, b in pairs:
                    first = [left[a], left[b]]
                    pids = ids[f][first]
                    target = int(rng.integers(2))
                    last = [end[k] for k in pids][:: 1 - 2 * target]
                    result = compare(
                        xyz[f][first],
                        xyz[g][last],
                        np.array([velocity((f, i), prev) for i in first]),
                        np.array([velocity((g, i), nxt) for i in last]),
                        pix[f][first] - 0.5,
                        pix[g][last] - 0.5,
                        lambda step: imgs[f + step],
                        lib,
                        dt,
                        scale,
                        steps,
                        (
                            np.array([slope(f, i, prev, pix) for i in first]),
                            np.array([slope(g, i, nxt, pix) for i in last]),
                        )
                        if curved
                        else None,
                    )
                    if result is None:
                        continue
                    margin = result[:, 1 - target] - result[:, target]
                    print(
                        json.dumps(
                            dict(
                                f=f,
                                dt=dt,
                                first=first,
                                last=last,
                                truth=target,
                                merge=bool(merged[f + 1 : g, pids].any()),
                                margin=margin.tolist(),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--curved", action="store_true")
    parser.add_argument("--alternate", action="store_true")
    args = parser.parse_args()
    run(args.root, args.stress, args.curved, args.alternate)
