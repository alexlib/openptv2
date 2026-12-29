"""Lock thresholds on the first half. Evaluate unique new points in the second."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match


def select(ids, score):
    used = set()
    keep = []
    for k in np.argsort(score, kind="stable"):
        if not np.isfinite(score[k]):
            break
        keys = [(c, j) for c, j in enumerate(ids[k]) if j >= 0]
        if not used.isdisjoint(keys):
            continue
        used.update(keys)
        keep.append(k)
    return np.array(keep, int)


def midpoint_bridge(x, before, after):
    """Choose the closest symmetric midpoint within 0.25 mm of each endpoint."""

    def neighbors(pts):
        graph = cKDTree(x).sparse_distance_matrix(
            cKDTree(pts), 0.25, output_type="coo_matrix"
        )
        order = graph.row.argsort()
        counts = np.bincount(graph.row, minlength=len(x))
        return counts, graph.col[order], counts.cumsum() - counts

    n, left, l0 = neighbors(before)
    m, right, r0 = neighbors(after)
    i = np.repeat(np.arange(len(x)), n * m)
    offset = np.arange(len(i)) - np.repeat((n * m).cumsum() - n * m, n * m)
    j = left[l0[i] + offset // m[i]]
    k = right[r0[i] + offset % m[i]]
    dist = np.linalg.norm((before[j] - x[i]) + (after[k] - x[i]), axis=1)
    score = np.full(len(x), np.inf)
    order = np.lexsort((j, dist, i))
    row, first = np.unique(i[order], return_index=True)
    pick = order[first]
    score[row] = 0.5 * (dist[pick] / 0.08) ** 2
    ends = np.zeros((len(x), 2), int)
    ends[row] = np.c_[j[pick], k[pick]]
    return score, ends


def records(root, folder="stb"):
    gt = truth()
    store = RunStore(CASE / "res/run_band.zarr", mode="r")
    allrows = []
    for f in sorted((root / folder).glob("*.npz")):
        t = int(f.stem)
        data = dict(np.load(f))
        x = data["x"]
        baseline, _ = store.read_correspondences(t)
        y = gt["pos_mm"][gt["frame"] == t + 1]
        targets = {}
        for tol in [0.03, 0.1]:
            m = _match(baseline, y, tol)
            targets[tol] = np.delete(y, m[m >= 0], axis=0)
        print(t, len(y), len(baseline), len(y) - len(targets[0.03]), flush=True)
        pos = data["rms"] ** 2
        cost = data["fit"] + 0.25 * data["penalty"]
        near = []
        adjacent = []
        endpoint = []
        labels = []
        center_ids = gt["particle_id"][gt["frame"] == t + 1]
        base_match = _match(baseline, y, 0.03)
        unseen = np.delete(center_ids, base_match[base_match >= 0])
        for sign in (-1, 1):
            pts, _ = store.read_correspondences(t + sign)
            adjacent.append(pts)
            which = gt["frame"] == t + 1 + sign
            m = _match(pts, gt["pos_mm"][which], 0.03)
            labels.append(np.where(m >= 0, gt["particle_id"][which][m], -1))
            delta, idx = cKDTree(pts).query(x[:, None] + sign * data["world"])
            endpoint.append(idx)
            near.append(np.minimum(delta / 0.04, 2) ** 2)
        simple, ends = midpoint_bridge(x, *adjacent)
        bridge = cost + 0.25 * sum(near)
        joint = simple[:, None] + 0.25 * cost
        for name, term in [
            ("multi_joint", joint),
            ("single_joint", joint),
            ("midpoint", simple[:, None]),
            ("geometry", np.zeros_like(cost)),
            ("single", cost),
            ("multi", cost),
            ("single_time", bridge),
            ("multi_time", bridge),
        ]:
            top = term.argmin(1) if name.startswith("multi") else np.zeros(len(x), int)
            best = term[np.arange(len(x)), top]
            score = pos + best
            score[data["distance"] <= 0.03] = np.inf
            ix = select(data["ids"], score)
            # Freeze matches in score order to preserve each threshold's prefix.
            res = pd.DataFrame(
                dict(
                    frame=t,
                    method=name,
                    score=score[ix],
                    alt=top[ix] > 0,
                    hit=data["hit"][ix] <= 1,
                    control=data["ctrl"][ix] <= 1,
                )
            )
            for tol, pts in targets.items():
                dist, idx = cKDTree(pts).query(x[ix])
                correct = np.zeros(len(idx), bool)
                # Only one candidate per nearest truth; ignore out-of-gate rows.
                good = np.where(dist <= tol)[0]
                correct[good] = ~pd.Series(idx[good]).duplicated().to_numpy()
                res[str(tol)] = correct
                res["id" + str(tol)] = np.where(correct, idx, -1)
            links = (
                ends[ix]
                if name == "midpoint" or name.endswith("joint")
                else np.stack([arr[ix, top[ix]] for arr in endpoint], axis=1)
            )
            for k in (0, 1):
                res[f"end{k}"] = links[:, k]
                res[f"valid{k}"] = res["0.03"] & (
                    labels[k][links[:, k]] == unseen[res["id0.03"].to_numpy()]
                )
            res["both"] = res.valid0 & res.valid1
            res["candidate"] = ix
            res["baseline"] = len(baseline)
            res["matched"] = len(y) - len(unseen)
            res["total"] = len(y)
            allrows.append(res)
    return pd.concat(allrows, ignore_index=True)


def report(rows, root):
    summary = []
    for name, g in rows.groupby("method"):
        dev = g[g.frame < 50].sort_values("score")
        test = g[g.frame >= 50]
        for target in [0.99, 0.97, 0.95, 0.9, 0.8]:
            precision = dev["0.03"].expanding().mean()
            valid = dev[(precision >= target) & (np.arange(len(dev)) >= 99)]
            if not len(valid):
                continue
            cut = valid.score.iloc[-1]
            r = test[test.score <= cut]
            summary.append(
                dict(
                    method=name,
                    target=target,
                    cut=cut,
                    dev=(dev.score <= cut).sum(),
                    added=len(r),
                    true=r["0.03"].sum(),
                    precision=r["0.03"].mean(),
                    secondary=r["0.1"].sum(),
                    both=r.both.sum(),
                    alternate=r.alt.sum(),
                    alt_true=r.loc[r.alt, "0.03"].sum(),
                )
            )
    tab = pd.DataFrame(summary)
    print(tab.to_string(index=False))
    tab.to_csv(root / "recovery_summary.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) > 2:
        records(root, "extra").to_csv(root / "extra.csv", index=False)
        sys.exit()
    rows = records(root)
    rows.to_csv(root / "records.csv", index=False)
    report(rows, root)
