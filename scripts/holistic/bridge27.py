"""Reciprocal gap proposals. Freeze partners before reading any gap observations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .anchorless import add
from .comparison import CASE, truth
from .fast_graph import Graph
from .fast_pipeline import run as track
from .jet_check import chains
from .metrics import _match
from .motion_stereo import project
from .rank_trial import filter_pool, nodes, protect
from .role_test import detect
from .stream_overlap import groups
from .stream_replay import segments
from .stream_stereo import exclusive


def propose(gs, scale, maxgap=5):
    starts, ends = {}, {}
    for i, g in enumerate(gs):
        starts.setdefault(int(g[0, 1]), []).append(i)
        ends.setdefault(int(g[-1, 1]), []).append(i)
    rows = []
    for t, left in ends.items():
        x = np.array([gs[i][-1, 2:] for i in left])
        u = (x - np.array([gs[i][-3, 2:] for i in left])) / 2
        for d in range(2, maxgap + 2):
            right = starts.get(t + d)
            if not right:
                continue
            y = np.array([gs[i][0, 2:] for i in right])
            v = (np.array([gs[i][2, 2:] for i in right]) - y) / 2
            radius = scale * d
            pairs = cKDTree(x + d * u).sparse_distance_matrix(
                cKDTree(y), radius, output_type="coo_matrix"
            )
            a, b = pairs.row, pairs.col
            err = (
                np.maximum(pairs.data, np.linalg.norm(y[b] - d * v[b] - x[a], axis=1))
                / radius
            )
            rows.extend(
                (left[a[k]], right[b[k]], err[k]) for k in np.flatnonzero(err <= 1)
            )
    if not rows:
        return []
    # Reject ties. A segment may have both an incoming and an outgoing repair.
    a, b, c = map(np.asarray, zip(*rows))
    keep = np.ones(len(c), bool)
    for idx in (a, b):
        best = np.full(len(gs), np.inf)
        np.minimum.at(best, idx, c)
        win = c == best[idx]
        keep &= win & (np.bincount(idx[win], minlength=len(gs))[idx] == 1)
    return [rows[i] for i in np.flatnonzero(keep)]


def evaluate(gs, pairs, cp, cs, uv, weak, first, gt=None):
    bytime = {}
    labels, middle = {}, {}
    for k, (i, j, _) in enumerate(pairs):
        a, b = gs[i][-1], gs[j][0]
        d = int(b[1] - a[1])
        for h in range(1, d):
            bytime.setdefault(int(a[1]) + h, []).append(
                (k, ((d - h) * a[2:] + h * b[2:]) / d)
            )
    observations = {}
    for i, g in enumerate(gs):
        for t, x, y, z in g[:, 1:]:
            observations.setdefault(int(t), []).append((i, (x, y, z)))
    result = [[] for _ in pairs]
    for t in sorted(set(observations) | set(bytime)):
        old = observations.get(t, [])
        new = bytime.get(t, [])
        xyz = np.array([p for _, p in old + new])
        if gt is not None:
            sel = gt["frame"] == t + 1
            ids = gt["particle_id"][sel]
            # Protect existing assignments before evaluating additions.
            ix = _match(xyz[: len(old)], gt["pos_mm"][sel], 0.03)
            free = np.ones(len(ids), bool)
            free[ix[ix >= 0]] = False
            jx = _match(xyz[len(old) :], gt["pos_mm"][sel][free], 0.03)
            for (i, _), j in zip(old, ix):
                labels[t, i] = ids[j] if j >= 0 else -1
            for (k, _), j in zip(new, jx):
                middle[t, k] = ids[free][j] if j >= 0 else -1
        if not new:
            continue
        px = project(xyz, cs, cp)
        votes = np.zeros((len(new), 3), int)
        for c in range(len(cs)):
            strong = uv[t - first][c]
            data = np.vstack([strong, weak[t - first][c]])
            free = np.ones(len(data), bool)
            free[exclusive(px[: len(old), c], data, 1.5)[:, 1]] = False
            for shift in (0, 8):
                i, j = exclusive(px[len(old) :, c] + [shift, 0], data[free], 1.5).T
                if shift:
                    votes[i, 2] += 1
                else:
                    votes[i, 0] += 1
                    votes[i, 1] += np.flatnonzero(free)[j] < len(strong)
        for (k, _), v in zip(new, votes):
            result[k].append(v)
    rows = []
    for k, (i, j, e) in enumerate(pairs):
        a, b = int(gs[i][-1, 1]), int(gs[j][0, 1])
        v = np.array(result[k])
        r = dict(
            gap=b - a - 1,
            error=e,
            hits=v[:, 0].min(),
            strong=v[:, 1].min(),
            shift=v[:, 2].min(),
            center=v[len(v) // 2, 0],
            flank=min(v[0, 0], v[-1, 0]),
        )
        if gt is not None:
            z = np.array(
                [labels[a, i], *[middle[t, k] for t in range(a + 1, b)], labels[b, j]]
            )
            ok = (z[:-1] == z[1:]) & (z[:-1] >= 0)
            r.update(
                correct=ok.sum(),
                switch=((z[:-1] != z[1:]) & (z[:-1] >= 0) & (z[1:] >= 0)).sum(),
                clean=ok.all(),
                wrong_pair=z[0] >= 0 and z[-1] >= 0 and z[0] != z[-1],
            )
        rows.append(r)
    return pd.DataFrame(rows)


def synthetic(path, first):
    with np.load(path) as d:
        graph = Graph(d["start"], d["ids"], d["pos"])
        old = nodes(graph.chains(graph.assemble()[1]))
        pool = list(zip(d["start"], d["ids"], d["pos"], strict=True))
        keep = protect(pool, filter_pool(d, "absence"), old)
        x, g = add(
            [d[f"x{i}"] for i in range(int(d["n"]))],
            list(map(tuple, d["g"])),
            graph.chains(graph.assemble(keep)[1]),
        )
        return [
            np.array([(i, t + first, *x[t][j]) for t, j in seg])
            for i, seg in enumerate(segments(g))
        ]


def repair(gs, accepted):
    """Preserve observations and explicitly flag interpolated rows."""
    nxt = {i: j for i, j in accepted}
    dest = set(nxt.values())
    if len(nxt) != len(accepted) or len(dest) != len(nxt):
        raise ValueError("conflicting partners")
    if any(gs[i][-1, 1] >= gs[j][0, 1] - 1 for i, j in accepted):
        raise ValueError("expected a forward gap")
    out = []
    for i in range(len(gs)):
        if i in dest:
            continue
        parts = []
        while True:
            parts.append(np.column_stack([gs[i], np.zeros(len(gs[i]))]))
            if i not in nxt:
                break
            j = nxt[i]
            a, b = gs[i][-1], gs[j][0]
            d = int(b[1] - a[1])
            h = np.arange(1, d)[:, None]
            parts.append(np.column_stack([((d - h) * a + h * b) / d, np.ones(d - 1)]))
            i = j
        chain = np.vstack(parts)
        chain[:, 0] = len(out)
        out.append(chain)
    return out


def check_reverse(gs, pairs, scale):
    rev = [g[::-1] * [1, -1, 1, 1, 1] for g in gs]
    assert {(i, j) for i, j, _ in pairs} == {(j, i) for i, j, _ in propose(rev, scale)}


def audit(root):
    gt = truth()
    for s in (0, 6, 7):
        first, n = (53, 45) if s else (0, 100)
        cp, cs, uv, weak = detect(root, s, first, n, jet_floor=90)
        if s:
            cases = {
                "split": sum(
                    [
                        chains(np.load(root / f"tracks_{s}_{t}_-1_90.npy"))
                        for t in (53, 77)
                    ],
                    [],
                )
            }
            for floor, folder, suffix in [(90, "audit26", "_90"), (55, "fast25", "")]:
                cases[str(floor)] = chains(
                    np.load(root.parent / folder / f"tracks_{s}_53_-1{suffix}.npy")
                )
        else:
            cases = {"holistic": groups(CASE / "res/run_band_holistic.zarr", 0, 100)}
            for start in (0, 13, 26, 39, 59, 78):
                cases[f"v3_{start}"] = synthetic(
                    root.parent / "rank24" / f"0_{start}_-1.npz", start
                )
        for name, gs in cases.items():
            if name == "55":
                cp, cs, uv, weak = detect(root, s, first, n)
            pairs = propose(gs, 0.15 if s else 0.06)
            check_reverse(gs, pairs, 0.15 if s else 0.06)
            if name == "split":
                pairs = [
                    p for p in pairs if gs[p[0]][-1, 1] == 73 and gs[p[1]][0, 1] == 77
                ]
            df = evaluate(gs, pairs, cp, cs, uv, weak, first, None if s else gt)
            df["left"] = [i for i, _, _ in pairs]
            df["right"] = [j for _, j, _ in pairs]
            if len(df):
                for cameras in (0, 2, 3):
                    valid = df[(df.error <= 0.25) & (df.hits >= cameras)]
                    fixed = repair(gs, list(zip(valid.left, valid.right)))
                    links = sum(len(g) - 1 for g in fixed)
                    assert links == sum(len(g) - 1 for g in gs) + (valid.gap + 1).sum()
                    print(
                        s,
                        name,
                        cameras,
                        len(valid),
                        links,
                        sum(len(g) - 1 for g in fixed if len(g) >= 20),
                        flush=True,
                    )
                    if cameras == 2 and s and name != "split":
                        np.save(root / f"repaired_{s}_{name}.npy", np.vstack(fixed))
            df.to_csv(root / f"{s}_{name}.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if "split" in sys.argv:
        for s in (6, 7):
            for t in (53, 77):
                track(root, s, t, 21, floor=90)
    audit(root)
