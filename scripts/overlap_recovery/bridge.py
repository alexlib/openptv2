"""Propose bridges between existing 3D tracklets, without reference identities."""

from collections.abc import Callable

import numpy as np
from scipy.spatial import cKDTree

Edge = tuple[int, int, int, int]


def _endpoint_motion(points, times, neighbour, endpoints):
    """Median of up to three observed velocities, always oriented forward."""
    steps = np.full((3, len(endpoints), 3), np.nan)
    rows = np.arange(len(endpoints))
    current = endpoints
    for step in steps:
        other = neighbour[current]
        valid = other >= 0
        rows, current, other = rows[valid], current[valid], other[valid]
        step[rows] = (points[other] - points[current]) / (
            times[other] - times[current]
        )[:, None]
        current = other
    return np.nanmedian(steps, axis=0), np.isfinite(steps[:, :, 0]).sum(axis=0)


def propose(
    xyz: dict[int, np.ndarray],
    edges: set[Edge],
    max_gap: int = 5,
    appearance: Callable[[int, int, int, int], float] | None = None,
    weight: float = 0.0,
    min_gap: int = 0,
    gate: float = 3.0,
    *,
    velocity_provider: Callable | None = None,
) -> list[tuple[float, int, int, int, int]]:
    """Return sorted (cost, frame, row, next_frame, next_row) additions only.

    min_gap and max_gap count missing frames, so zero still allows adjacent broken links.
    Each side needs at least one observed velocity. Frame keys need not be
    consecutive. Both endpoints must pass the motion gate. Costs are heuristic,
    dimensionless and lower is better. A missing appearance score contributes
    the typical distance of one. Any prefix is a conflict-free set of bridges.
    """
    if not np.isfinite(gate) or gate <= 0:
        raise ValueError("gate must be positive and finite")
    if min_gap < 0 or max_gap < min_gap or not np.isfinite(weight) or weight < 0:
        raise ValueError(
            "require 0 <= min_gap <= max_gap and finite nonnegative weight"
        )
    if not edges:
        return []

    frames = np.array(sorted(xyz), dtype=int)
    sizes = np.array([len(xyz[t]) for t in frames], dtype=int)
    offsets = np.cumsum(sizes) - sizes
    times = np.repeat(frames, sizes)
    points = np.concatenate([xyz[t] for t in frames]).astype(float, copy=False)
    t, i, u, j = np.fromiter(edges, dtype=np.dtype((np.int64, 4)), count=len(edges)).T
    if (t >= u).any():
        raise ValueError("expected forward links")

    def flatten(keys, rows):
        f = np.searchsorted(frames, keys)
        if (
            (f >= len(frames)).any()
            or (frames[f] != keys).any()
            or (rows < 0).any()
            or (rows >= sizes[f]).any()
        ):
            raise ValueError("edge references missing observation")
        return offsets[f] + rows

    a, b = flatten(t, i), flatten(u, j)
    prev = np.full(len(times), -1, dtype=int)
    nxt = prev.copy()
    prev[b], nxt[a] = a, b
    if (prev[b] != a).any() or (nxt[a] != b).any():
        raise ValueError("expected one-to-one links")

    # Estimate one-step prediction scatter directly from observed link triples.
    velocity = np.full_like(points, np.nan)
    velocity[a] = (points[b] - points[a]) / (u - t)[:, None]
    good = np.isfinite(velocity[a]).all(axis=1)
    if not good.any():
        return []
    typical = np.median(np.linalg.norm(velocity[a[good]], axis=1))
    triples = good & np.isfinite(velocity[b]).all(axis=1)
    changes = np.linalg.norm(velocity[a[triples]] - velocity[b[triples]], axis=1)
    scale = max(float(np.median(changes)) if changes.size else 0.0, 0.1 * typical, 1e-9)
    # Invalid observations still occupy their links but cannot supply velocity.
    prev[b[~good]] = -2
    nxt[a[~good]] = -2

    def groups(inward, outward):
        ends = np.flatnonzero((inward >= 0) & (outward == -1))
        if not ends.size:
            return {}
        motion, counts = _endpoint_motion(points, times, inward, ends)
        if velocity_provider is not None:
            local_rows = ends - offsets[np.searchsorted(frames, times[ends])]
            keys = list(zip(times[ends].tolist(), local_rows.tolist()))
            alternative = np.asarray(
                velocity_provider(xyz, edges, keys, backward=inward is prev)
            )
            if alternative.shape != motion.shape:
                raise ValueError("expected one forward velocity per endpoint")
            valid = np.isfinite(alternative).all(axis=1)
            motion[valid] = alternative[valid]
        groups_by_frame = {}
        bounds = np.searchsorted(ends, np.r_[offsets, len(points)])
        for frame, offset, lo, hi in zip(frames, offsets, bounds[:-1], bounds[1:]):
            if lo < hi:
                ids = ends[lo:hi]
                groups_by_frame[int(frame)] = (
                    ids - offset,
                    points[ids],
                    motion[lo:hi],
                    counts[lo:hi],
                )
        return groups_by_frame

    starts = groups(nxt, prev)
    trees = {f: cKDTree(data[1]) for f, data in starts.items()}
    candidates = []
    for f, (rows, p, v, count) in groups(prev, nxt).items():
        for dt in range(min_gap + 1, max_gap + 2):
            g = f + dt
            if g not in trees:
                continue
            cols, q, w, support = starts[g]
            predicted = p + dt * v
            radius = gate * scale * dt
            for r, matches in enumerate(trees[g].query_ball_point(predicted, radius)):
                for c in matches:
                    backward = np.linalg.norm(q[c] - dt * w[c] - p[r])
                    if backward > radius:
                        continue
                    forward = np.linalg.norm(predicted[r] - q[c])
                    score = np.hypot(forward, backward) / (np.sqrt(2) * scale * dt)
                    score += 0.12 * (dt - 1) + 0.1 * (6 - count[r] - support[c])
                    edge = (f, int(rows[r]), g, int(cols[c]))
                    if appearance is not None and weight:
                        distance = appearance(*edge)
                        if distance < 0:
                            raise ValueError("negative appearance distance")
                        score += weight * (distance if np.isfinite(distance) else 1.0)
                    candidates.append((float(score), *edge))

    result = []
    used_out, used_in = set(), set()
    for candidate in sorted(candidates):
        source, target = candidate[1:3], candidate[3:5]
        if source not in used_out and target not in used_in:
            result.append(candidate)
            used_out.add(source)
            used_in.add(target)
    return result
