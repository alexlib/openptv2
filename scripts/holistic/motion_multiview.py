"""Rerank shortlists using additional cameras. Identity labels enter evaluation only."""

import sys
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
from .motion_jet_pairs import signed
from .motion_pairs import proposals
from .motion_stereo import motion


def midpoint(x, d, y, g):
    diff = y - x

    def dot(a, b):
        return (a * b).sum(1)

    c = dot(d, g)
    if np.any(1 - c * c < 1e-10):
        raise ValueError("parallel rays")
    s = (dot(diff, d) - c * dot(diff, g)) / (1 - c * c)
    r = c * s - dot(diff, g)
    return (x + y + d * s[:, None] + g * r[:, None]) / 2


def shortlist(i, j, score, n, k):
    order = np.lexsort((j, score, i))
    counts = np.bincount(i, minlength=n)
    start = counts.cumsum() - counts
    rank = np.arange(len(i)) - start[i[order]]
    grid = np.full((n, k), -1, int)
    valid = rank < k
    grid[i[order[valid]], rank[valid]] = order[valid]
    return grid


def bounded(grid, base, penalty):
    """Evaluate only active rows. Additional camera penalties must be nonnegative."""
    n = len(grid)
    best = np.full(n, np.inf)
    choice = np.full(n, -1)
    count = np.zeros(n, int)
    active = np.arange(n)
    for col in grid.T:
        active = active[col[active] >= 0]
        active = active[base[col[active]] < best[active]]
        if not len(active):
            break
        candidates = col[active]
        cost = base[candidates] + penalty(candidates)
        count[active] += 1
        improved = cost < best[active]
        best[active[improved]] = cost[improved]
        choice[active[improved]] = candidates[improved]
    return choice, count


def evaluate(rows, cs, cp, a, b, anchor, i, j, geom, comb, expected, scale):
    _, _, ray, _, _ = rows[a]
    _, _, rb, _, _ = rows[b]
    n = len(anchor)
    width = max(20, int(np.bincount(i, minlength=n).max()))
    grids = [shortlist(i, j, z, n, width) for z in (geom, comb)]
    collect = np.unique(np.stack(grids))
    collect = collect[collect >= 0]
    x = midpoint(*(v[anchor[i[collect]]] for v in ray), *(v[j[collect]] for v in rb))

    # Differentiate the triangulated midpoint along the two image paths.
    def moved(c, indices, step):
        uv, _, _, _, (v, q) = rows[c]
        return tuple(arr[indices] for arr in observation_rays(uv + step * v, cs[c], cp))

    ia, ib = anchor[i[collect]], j[collect]
    valid = (rows[a][4][1][ia] <= 1.25) & (rows[b][4][1][ib] <= 1.25)
    plus, minus = [midpoint(*moved(a, ia, h), *moved(b, ib, h)) for h in (0.01, -0.01)]
    flow = []
    support = []
    displaced = []
    for c in sorted(set(range(4)) - {a, b}):
        xy = project_pixels(x, cs[c], cp)
        dist, near = rows[c][3].query(xy)
        predicted = (
            project_pixels(plus, cs[c], cp) - project_pixels(minus, cs[c], cp)
        ) / 0.02
        v, q = rows[c][4]
        delta = np.linalg.norm(predicted - v[near], axis=1)
        term = np.zeros(len(j) + 1)
        term[collect] = np.where(
            valid & (q[near] <= 1.25) & (dist < 2),
            0.25 * np.minimum(delta, 1.25) ** 2,
            0.0,
        )
        flow.append(term)
        control = np.full(len(j) + 1, np.inf)
        control[collect] = rows[c][3].query(xy + [8.0, 0.0])[0]
        displaced.append(control)
        extra = np.full(len(j) + 1, np.inf)
        extra[collect] = np.minimum(dist, 2.0) ** 2
        support.append(extra)
    correct = np.r_[j == expected[i], False]
    result = {"available": np.bincount(i, weights=correct[:-1], minlength=n) > 0}
    for key, grid, score in zip(
        ["g", "m", "f", "r", "s"],
        [*grids, grids[1], *grids],
        [geom, comb, comb, geom, comb],
    ):
        base = np.r_[score * scale**2, np.inf][grid]
        result[key + "1"] = correct[grid[:, 0]]
        result[key + "rank"] = np.where(
            correct[grid].any(1), correct[grid].argmax(1) + 1, 21
        )
        for suffix, cost in [
            ("a", support[0]),
            ("b", support[1]),
            ("both", sum(support)),
        ]:
            if key in ("r", "s"):
                # Limit influence of an absent or contaminated support view.
                cost = sum(
                    np.minimum(support[l], 0.5**2)
                    for l in {"a": [0], "b": [1], "both": [0, 1]}[suffix]
                )
            if key == "f":
                cost = cost + ({"a": flow[0], "b": flow[1], "both": sum(flow)}[suffix])
            z = base + cost[grid]
            win = grid[np.arange(n), z.argmin(1)]
            result[key + "full_" + suffix] = correct[win]
            if suffix == "both":
                chosen, count = bounded(grid, score * scale**2, lambda ix: cost[ix])
                np.testing.assert_array_equal(win, chosen)
                result[key + "count"] = count
            else:
                held = 1 if suffix == "a" else 0
                result[key + "hit" + suffix] = support[held][win] <= 1.0
                result[key + "ctrl" + suffix] = displaced[held][win] <= 1.0
            for k in (3, 5, 10, 20):
                win = grid[np.arange(n), z[:, :k].argmin(1)]
                result[f"{key}{k}_{suffix}"] = correct[win]
                if k == 5 and suffix == "both":
                    result[key + "chosen"] = np.r_[j, -1][win]
    return pd.DataFrame(result).assign(a=a, b=b, anchor=anchor, expected=expected)


def run(root, name):
    synth = name == "stb"
    path = (
        CASE
        if synth
        else root.parent
        / "jet_cal"
        / ("conventional" if name == "jet6" else "sequence7")
    )
    cp, _, cs, _ = load_parameters(
        path / ("parameters_band.yaml" if synth else "parameters_Run1.yaml")
    )
    store = RunStore(
        path / ("res/run_band.zarr" if synth else "res/run.zarr"), mode="r"
    )
    if synth:
        truth = pd.read_csv(MANIFEST)
    frames = []
    for t in range(52 if synth else 53, 99, 5):
        if synth:
            tab = truth[truth.runtime_frame_0based == t]
            cached = np.load(root / "pairs" / f"{t:02}.npy")
        else:
            _, refs = store.read_correspondences(t)
            refs = refs[(refs >= 0).all(1)]
        rows = []
        for c in range(4):

            def pts(f):
                return np.array([(z.x, z.y) for z in store.read_targets(c, f)])

            u = pts(t)
            ids = np.full(len(u), -1, int)
            vel = motion([pts(f) for f in range(t - 2, t + 3)], 4 if synth else 25)
            if synth:
                vis = tab[tab[f"cam{c + 1}_rendered"] == 1]
                xy = vis[[f"cam{c + 1}_u", f"cam{c + 1}_v"]].values + 0.5
                m = _match(u, xy, 1.0)
                ids = np.where(m >= 0, vis.track_id.to_numpy()[m], -1)

            rows.append((u, ids, observation_rays(u, cs[c], cp), cKDTree(u), vel))
        for a, b in combinations(range(4), 2):
            u, ids, (x, d), _, va = rows[a]
            y, partner, (h, g), _, vb = rows[b]
            if synth:
                data = cached[cached[:, 0] == 10 * a + b]
                anchor = pd.unique(data[:, 1]).astype(int)
                i, j, dist = proposals(u[anchor], y, cs[a], cs[b], cp)
                np.testing.assert_allclose(data[:, 2], dist)
                lookup = {p: l for l, p in enumerate(partner) if p >= 0}
                expected = np.array([lookup.get(p, -1) for p in ids[anchor]])
                assert np.array_equal(j == expected[i], data[:, 6] == 1)
                speed = data[:, 3]
                ok = data[:, 5] > 0
                cap, scale = 1.25, 1.0
            else:
                anchor = np.arange(len(u))
                expected = np.full(len(u), -1, int)
                expected[refs[:, a]] = refs[:, b]
                normal = np.cross(d[anchor, None, :], g[None, :, :])
                miss = abs(
                    ((x[anchor, None, :] - h[None, :, :]) * normal).sum(2)
                ) / np.maximum(np.linalg.norm(normal, axis=2), 1e-12)
                i, j = np.where(miss <= 0.12)
                dist = miss[i, j]
                v, q = va
                w, p = vb

                def err(z):
                    return signed(
                        observation_rays((u + z * v)[anchor[i]], cs[a], cp),
                        observation_rays((y + z * w)[j], cs[b], cp),
                    )

                speed = abs(err(0.01) - err(-0.01)) / 0.02
                ok = (q[anchor[i]] <= 1.25) & (p[j] <= 1.25)
                cap, scale = 0.05, 25.0
            geom = dist**2
            comb = geom + 0.25 * np.where(ok, np.minimum(speed, cap) ** 2, 0)
            df = evaluate(rows, cs, cp, a, b, anchor, i, j, geom, comb, expected, scale)
            df["size"] = np.bincount(i, minlength=len(anchor))
            df["rate"] = np.bincount(
                i, weights=speed * (j == expected[i]), minlength=len(anchor)
            )
            df["usable"] = np.bincount(
                i, weights=ok * (j == expected[i]), minlength=len(anchor)
            )
            frames.append(df.assign(frame=t))
        print(name, t, flush=True)
    full = pd.concat(frames, ignore_index=True)
    full.to_csv(root / f"{name}_multi.csv", index=False)
    print(full.select_dtypes("bool").sum())


if __name__ == "__main__":
    for name in sys.argv[2:]:
        run(Path(sys.argv[1]).resolve(), name)
