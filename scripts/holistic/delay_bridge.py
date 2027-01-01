"""Join disjoint track ends through three measured frames with exclusive peaks."""

import numpy as np
from scipy.spatial import cKDTree

from .motion_stereo import project
from .skip_track import intersect


def proposals(x, links, radius, span=4):
    """A gap must agree with two measured two-step velocities."""
    if span not in (2, 4):
        raise ValueError("Expected two or four intervals")
    factor = span / 2
    prev = {(u, j): (t, i) for t, i, u, j in links}
    nxt = {(t, i): (u, j) for t, i, u, j in links}
    ends = [[] for _ in x]
    starts = [[] for _ in x]
    for t, i in prev.keys() - nxt.keys():
        if t % 2 == 0:
            ends[t].append((i, prev[prev[t, i]][1]))
    for t, i in nxt.keys() - prev.keys():
        if t % 2 == 0:
            starts[t].append((i, nxt[nxt[t, i]][1]))
    for t in range(2, len(x) - span - 2, 2):
        if not ends[t] or not starts[t + span]:
            continue
        a, p = np.array(sorted(ends[t])).T
        b, q = np.array(sorted(starts[t + span])).T
        l = x[t][a]
        r = x[t + span][b]
        v = l - x[t - 2][p]
        w = x[t + span + 2][q] - r
        pairs = cKDTree(l + factor * v).sparse_distance_matrix(
            cKDTree(r), radius * 0.2 * factor, output_type="coo_matrix"
        )
        ii, jj = pairs.row, pairs.col
        step = (r[jj] - l[ii]) / factor
        err = np.maximum(
            np.linalg.norm(step - v[ii], axis=1), np.linalg.norm(step - w[jj], axis=1)
        )
        ok = (err < 0.2 * radius) & (np.linalg.norm(step, axis=1) < radius)
        ii, jj = ii[ok], jj[ok]
        if not len(ii):
            continue
        # Abstain at competing ends. No arbitrary tie breaking.
        single = (np.bincount(ii)[ii] == 1) & (np.bincount(jj)[jj] == 1)
        ii, jj = ii[single], jj[single]
        if len(ii):
            yield (
                t,
                a[ii],
                b[jj],
                np.stack(
                    [((span - k) * l[ii] + k * r[jj]) / span for k in range(1, span)],
                    axis=1,
                ),
            )


def recover(x, links, uv, used, cs, cp, radius, min_views=2, span=4):
    """Read-only proposal stage. Never reuse any occupied camera observation."""
    if min_views < 2:
        raise ValueError("Two or more cameras required")
    width = span - 1
    groups = list(proposals(x, links, radius, span))
    if not groups:
        return [], 0
    keys = [(t, i, j) for t, a, b, _ in groups for i, j in zip(a, b, strict=True)]
    pred = np.concatenate([g[3] for g in groups]).reshape(-1, 3)
    frames = np.repeat([k[0] for k in keys], width) + np.tile(
        np.arange(1, span), len(keys)
    )
    px = project(pred, cs, cp)
    ids = np.full(px.shape[:2], -1, int)
    for t in np.unique(frames):
        rows = np.flatnonzero(frames == t)
        for c, data in enumerate(uv[t]):
            free = np.ones(len(data), bool)
            claimed = used[t][:, c]
            free[claimed[claimed >= 0]] = False
            ix = np.flatnonzero(free)
            if not len(ix):
                continue
            d, k = cKDTree(data[ix]).query(px[rows, c], distance_upper_bound=1.5)
            valid = np.isfinite(d)
            counts = np.bincount(k[valid], minlength=len(ix) + 1)
            take = valid & (counts[k] == 1)
            ids[rows[take], c] = ix[k[take]]
    keep = ((ids >= 0).sum(1) >= min_views).reshape(-1, width).all(1)
    xyz = np.zeros_like(pred)
    for t in np.unique(frames):
        m = (frames == t) & np.repeat(keep, width)
        if m.any():
            xyz[m] = intersect(ids[m], uv[t], cs, cp)
    keep &= np.linalg.norm(xyz - pred, axis=1).reshape(-1, width).max(1) < radius * 0.08
    return [
        (keys[i], xyz[width * i : width * (i + 1)], ids[width * i : width * (i + 1)])
        for i in np.flatnonzero(keep)
    ], len(keys)


def append_gaps(x, links, accepted):
    out = list(links)
    extra = [[] for _ in x]
    for (t, i, j), pos, _ in accepted:
        nodes = [(t, i)]
        for u, pt in enumerate(pos, t + 1):
            nodes.append((u, len(x[u]) + len(extra[u])))
            extra[u].append(pt)
        nodes.append((t + len(pos) + 1, j))
        out.extend((*a, *b) for a, b in zip(nodes, nodes[1:]))
    return [np.vstack([p, *q]) if q else p for p, q in zip(x, extra, strict=True)], out
