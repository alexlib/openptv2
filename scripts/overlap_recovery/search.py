"""Blind linking between two sets of 3D track fragments.

Only observations at or outside the two boundaries are used to generate
candidates. The centre frame is reserved by default. Explicit sampling steps override this.
"""

import numpy as np
from scipy.spatial import cKDTree

from .swap import curve


def boundary(xyz, pixels, edges, frame, before):
    """Velocity from exterior secants, with no access to interior links."""
    direction = -1 if before else 1
    links = {}
    for f, i, g, j in edges:
        if f + 1 != g:
            continue
        if before and g <= frame:
            links[g, j] = i
        if not before and f >= frame:
            links[f, i] = j
    rows = np.array(
        [i for i in range(len(xyz[frame])) if (frame, i) in links], dtype=int
    )
    ids = rows.copy()
    xy = pixels[frame][rows] - 0.5
    pos = xyz[frame][rows]
    v = np.full((5, len(rows), 3), np.nan)
    uv = np.full((5, len(rows), 4, 2), np.nan)
    for step in range(1, 6):
        t = frame + direction * step
        if t not in xyz:
            break
        ids = np.array([links.get((t - direction, i), -1) for i in ids], dtype=int)
        ok = ids >= 0
        v[step - 1, ok] = (xyz[t][ids[ok]] - pos[ok]) / (direction * step)
        uv[step - 1, ok] = (pixels[t][ids[ok]] - 0.5 - xy[ok]) / (direction * step)

    def robust(u):
        return np.ma.median(np.ma.masked_invalid(u), axis=0).filled(np.nan)

    return rows, pos, robust(v), xy, robust(uv)


def pool(a, b, dt, k=6):
    """Union of forward and reverse neighbours. No identity labels or image access."""

    def query(p, q):
        idx = cKDTree(q).query(p, k=min(len(q), k))[1].reshape(len(p), -1)
        return np.repeat(np.arange(len(p)), idx.shape[1]), idx.ravel()

    i, j = query(a[1] + dt * a[2], b[1])
    y, x = query(b[1] - dt * b[2], a[1])
    return np.unique(np.column_stack((np.r_[i, x], np.r_[j, y])), axis=0).T


def contrast(images, xy):
    """7x7 local background. Invalid measurements remain missing."""
    _, h, w = images.shape
    out = np.full(xy.shape[:2], np.nan)
    x, y = xy.transpose(2, 0, 1)
    r, c = np.where((x >= 3) & (x < w - 4) & (y >= 3) & (y < h - 4))
    u, v = np.rint(xy[r, c]).astype(int).T
    dy, dx = np.mgrid[-3:4, -3:4].reshape(2, -1)
    patch = images[c[:, None], v[:, None] + dy, u[:, None] + dx]
    out[r, c] = np.clip((patch[:, 24] - np.median(patch, axis=1)) / 100, 0, 1)
    return out


def paths(a, b, i, j, dt, u, curved=True):
    if not curved:
        return a[3][i] * (1 - u) + b[3][j] * u
    return curve(a[3][i], b[3][j], a[4][i], b[4][j], dt, u)


def average(z, missing=0.0):
    valid = np.isfinite(z)
    n = valid.sum(axis=1)
    return np.divide(
        np.where(valid, z, 0.0).sum(axis=1),
        n,
        out=np.full(len(z), float(missing)),
        where=n > 0,
    )


def score(a, b, i, j, dt, read, steps=None):
    """Scores in pixel units or dimensionless. Lower is better."""
    delta = b[1][j] - a[1][i]
    v, w = a[2][i], b[2][j]
    error = np.sqrt(0.5 * ((delta - dt * v) ** 2 + (delta - dt * w) ** 2).sum(axis=1))
    # Use a block-level motion scale, with no dependence on truth or gap images.
    step = np.median(np.linalg.norm(a[2], axis=1))
    motion = error / max(0.1 * step * dt, 1e-6)
    d = b[3][j] - a[3][i]
    va, vb = a[4][i], b[4][j]
    accel = np.sqrt(
        ((d - 0.5 * dt * (va + vb)) ** 2 + (dt * (va - vb)) ** 2 / 12).sum(axis=2)
    )
    # Cameras without measured slopes contribute no acceleration evidence.
    smooth = average(accel, missing=np.nan)
    smooth = np.where(np.isfinite(smooth), smooth, 1 + motion)
    light = [[], [], []]
    reserve_midpoint = steps is None
    if steps is None:
        steps = sorted({max(1, round(u * dt / 6)) for u in [1, 2, 4, 5]})
    for t in steps:
        if t <= 0 or t >= dt or (reserve_midpoint and 2 * t == dt):
            continue
        images = read(t)
        line = paths(a, b, i, j, dt, t / dt, False)
        bent = paths(a, b, i, j, dt, t / dt)
        for mode, xy in enumerate((line, bent, adaptive(line, bent, d))):
            light[mode].append(contrast(images, xy))
    if not light[0]:
        raise ValueError("Need a non-central interior frame")
    straight, curved, shrunk = [average(np.concatenate(s, axis=1)) for s in light]
    proposed = smooth + 5 * (1 - shrunk)
    return dict(
        adaptive=proposed,
        margin=margin(i, j, proposed),
        motion=motion,
        smooth=smooth,
        straight=motion + 5 * (1 - straight),
        curved=motion + 5 * (1 - curved),
        combined=smooth + 5 * (1 - curved),
    )


def select(i, j, cost):
    """Greedy matching of unique endpoints in stable cost order."""
    used_a, used_b = set(), set()
    result = []
    for k in np.argsort(cost, kind="stable"):
        if not np.isfinite(cost[k]) or i[k] in used_a or j[k] in used_b:
            continue
        used_a.add(i[k])
        used_b.add(j[k])
        result.append(k)
    return np.asarray(result, dtype=int)


def adaptive(linear, cubic, displacement):
    """Shrink curvature when observed travel is small compared to six pixels."""
    d2 = np.sum(displacement**2, axis=-1, keepdims=True)
    return linear + (cubic - linear) * d2 / (d2 + 36.0)


def margin(i, j, cost):
    """Penalize an edge whose endpoints have alternatives at similar or lower cost."""

    def confidence(keys):
        first = np.full(int(keys.max()) + 1, np.inf)
        np.minimum.at(first, keys, cost)
        second = np.full_like(first, np.inf)
        # Tied minima are ambiguous.
        best = first[keys] == cost
        counts = np.bincount(keys[best], minlength=len(first))
        np.minimum.at(second, keys[~best], cost[~best])
        competitor = np.where(best & (counts[keys] == 1), second[keys], first[keys])
        return np.minimum(1.0, cost / np.maximum(1e-6, competitor))

    return cost + np.maximum(confidence(i), confidence(j))
