"""Evaluate a bidirectional motion residual and a separate image consistency flag."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .bridge27 import CASE, detect, groups, propose, synthetic, truth
from .metrics import _match
from .motion_stereo import project


def risk(left, right, d):
    """Midpoint discrepancy plus three residual scales, in mm. No probability interpretation."""
    t = np.arange(-4, 1) - d / 2
    design = np.vander(np.r_[t, -t[::-1]], 3)
    x = np.concatenate([left, right], axis=1)
    coef = np.linalg.pinv(design) @ x
    residual = x - design @ coef
    sag = np.linalg.norm(coef[:, 2] - (left[:, -1] + right[:, 0]) / 2, axis=1)
    return sag + 3 * np.sqrt((residual**2).sum((1, 2)) / 7)


def motion(gs, pairs):
    left = np.array([gs[i][-5:, 2:] for i, j, e in pairs])
    right = np.array([gs[j][:5, 2:] for i, j, e in pairs])
    delta = np.array([int(gs[j][0, 1] - gs[i][-1, 1]) for i, j, e in pairs])
    scores = np.empty(len(pairs))
    for d in np.unique(delta):
        k = delta == d
        scores[k] = risk(left[k], right[k], d)
    return scores


def paths(gs, pairs):
    """Each row is candidate, relative time, frame, xyz. Include both boundaries."""
    blocks = []
    for k, (i, j, _) in enumerate(pairs):
        a, b = gs[i][-1], gs[j][0]
        d = int(b[1] - a[1])
        h = np.arange(d + 1)[:, None]
        blocks.append(
            np.column_stack([np.full(d + 1, k), h, ((d - h) * a[1:] + h * b[1:]) / d])
        )
    return np.vstack(blocks)


def quality(rows, cp, cs, uv, weak, first):
    """Distance diagnostic only. A nearby peak confers no ownership."""
    dist = np.full((len(rows), len(cs)), np.nan)
    for t in np.unique(rows[:, 2]).astype(int):
        sel = rows[:, 2] == t
        px = project(rows[sel, 3:], cs, cp)
        for c in range(len(cs)):
            peaks = np.vstack([uv[t - first][c], weak[t - first][c]])
            x = cKDTree(peaks).query(px[:, c], distance_upper_bound=1.5)[0]
            dist[sel, c] = np.where(np.isfinite(x), x, np.nan)
    return (
        pd.Series(dist.ravel())
        .groupby(np.repeat(rows[:, 0], len(cs)))
        .median()
        .to_numpy()
    )


def labels(gs, gt):
    old = np.vstack(
        [np.column_stack([np.full(len(g), i), g[:, 1:]]) for i, g in enumerate(gs)]
    )
    result = {}
    for t in range(int(old[:, 1].min()), int(old[:, 1].max()) + 1):
        subset = old[old[:, 1] == t]
        m = gt["frame"] == t + 1
        pos, ids = gt["pos_mm"][m], gt["particle_id"][m]
        j = _match(subset[:, 2:], pos, 0.03)
        free = np.ones(len(ids), bool)
        free[j[j >= 0]] = False
        result[t] = (
            dict(zip(subset[:, 0], np.r_[ids, -1][j])),
            pos[free],
            ids[free],
        )
    return result


def measure(pairs, rows, base, keep):
    """Repeat one-to-one truth assignment only on accepted additions."""
    selected = rows[keep[rows[:, 0].astype(int)]]
    if not len(selected):
        return 0, 0, 0, 0
    i = selected[:, 0].astype(int)
    starts = np.r_[True, np.diff(i) != 0]
    ends = np.r_[np.diff(i) != 0, True]
    ids = np.full(len(i), -1)
    for t in np.unique(selected[:, 2]).astype(int):
        assigned, free, ref = base[t]
        now = selected[:, 2] == t
        for side, idx in [(starts, 0), (ends, 1)]:
            ix = np.flatnonzero(now & side)
            ids[ix] = [assigned[pairs[i[k]][idx]] for k in ix]
        ix = np.flatnonzero(now & ~starts & ~ends)
        j = _match(selected[ix, 3:], free, 0.03)
        ids[ix[j >= 0]] = ref[j[j >= 0]]
    a, b = ids[~ends], ids[~starts]
    return (
        len(a),
        int(((a == b) & (a >= 0)).sum()),
        int(((a != b) & (a >= 0) & (b >= 0)).sum()),
        int(((a < 0) | (b < 0)).sum()),
    )


def audit(root):
    gt = truth()
    cp, cs, uv, weak = detect(root, 0, 0, 100)
    results = []
    for name in ["holistic", "conventional", 0, 13, 26, 39, 59, 78]:
        if isinstance(name, str):
            folder = "run_band_holistic.zarr" if name == "holistic" else "run_band.zarr"
            gs = groups(CASE / "res" / folder, 0, 100)
        else:
            gs = synthetic(root.parent / "rank24" / f"0_{name}_-1.npz", name)
        pairs = propose(gs, 0.06)
        rows = paths(gs, pairs)
        scores = motion(gs, pairs)
        q = quality(rows, cp, cs, uv, weak, 0)
        base = labels(gs, gt)
        for rule, keep in [
            ("fixed", np.array([e <= 0.25 for _, _, e in pairs])),
            ("fit", scores <= 0.03),
        ]:
            for guard in [False, True]:
                mask = keep & (q <= 0.25) if guard else keep
                total, correct, switch, miss = measure(pairs, rows, base, mask)
                results.append(
                    dict(
                        source=name,
                        rule=rule,
                        guard=guard,
                        bridges=mask.sum(),
                        total=total,
                        correct=correct,
                        switch=switch,
                        miss=miss,
                    )
                )
        print(name, results[-1], flush=True)
        pd.DataFrame(results).to_csv(root / "guard.csv", index=False)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
