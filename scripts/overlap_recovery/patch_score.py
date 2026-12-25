"""Interrogate a proposed path without knowing particle IDs.

Compare a local peak, a subpixel matched filter, and the additional light
explained by a tracer after fitting the closest independently tracked neighbour.
"""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from .support import view_reader


def shifted(library, cam, dx, dy):
    """Translate and crop a template in the coordinate frame of a 7x7 patch."""
    u, v = round(dx), round(dy)
    k = library.kernel(cam, dx - u, dy - v)
    out = np.zeros((7, 7))
    if abs(u) < 7 and abs(v) < 7:
        out[max(v, 0) : min(v + 7, 7), max(u, 0) : min(u + 7, 7)] = k[
            max(-v, 0) : min(7 - v, 7), max(-u, 0) : min(7 - u, 7)
        ]
    return out


def amplitudes(patch, kernel, neighbour=None):
    """Return peak, matched amplitude and marginal RMS improvement in peak units.

    The last score uses the exact two-column nonnegative least squares solution.
    Both fits ignore saturated pixels. The local median is held fixed.
    """
    signal = patch.astype(float) - np.median(patch)
    peak = max(0.0, signal[2:5, 2:5].max())
    valid = patch < 255
    y, a = signal[valid], kernel[valid]
    aa = a @ a
    if aa < 0.1:
        return peak, np.nan, np.nan
    ay = a @ y
    matched = max(0.0, ay / aa)
    if neighbour is None:
        return peak, matched, matched
    b = neighbour[valid]
    bb, ab, by = b @ b, a @ b, b @ y
    if bb < 0.1:
        return peak, matched, matched
    null_gain = max(0.0, by) ** 2 / bb
    gain = max(null_gain, matched**2 * aa)
    det = aa * bb - ab * ab
    if det > 1e-10 * aa * bb:
        u, v = (ay * bb - by * ab) / det, (by * aa - ay * ab) / det
        if u >= 0 and v >= 0:
            gain = max(gain, u * ay + v * by)
    return peak, matched, np.sqrt(max(0.0, gain - null_gain) / aa)


def patch_evidence(run_dir, pixels, edges, library):
    """Return four costs per edge. No truth inputs or refitting on evaluation frames."""
    views, order = view_reader(run_dir)
    interior = {(f, i) for f, i, g, j in edges} & {(g, j) for f, i, g, j in edges}
    rows = {}
    for f, i in sorted(interior):
        rows.setdefault(f, []).append(i)

    @lru_cache(maxsize=32)
    def visible(t, cam):
        xy = pixels[t][rows.get(t, []), cam] - 0.5
        return cKDTree(xy[np.isfinite(xy).all(axis=1)])

    @lru_cache(maxsize=8192)
    def sample(f, i, g, j):
        a, b = pixels[f][i] - 0.5, pixels[g][j] - 0.5
        samples = []
        for t in range(f + 1, g):
            images = views(t)
            _, h, w = images.shape
            for cam, (x, y) in enumerate(a + (b - a) * ((t - f) / (g - f))):
                if not (3 <= x < w - 4 and 3 <= y < h - 4):
                    continue
                u, v = round(x), round(y)
                patch = images[order[cam], v - 3 : v + 4, u - 3 : u + 4]
                kernel = library.kernel(cam, x - u, y - v)
                tree = visible(t, cam)
                dist, idx = tree.query([x, y], distance_upper_bound=3.5)
                neighbour = None
                if np.isfinite(dist):
                    neighbour = shifted(library, cam, *(tree.data[idx] - [u, v]))
                peak, fit, extra = amplitudes(patch, kernel, neighbour)
                centre = max(0.0, float(patch[3, 3]) - np.median(patch))
                # When clipping leaves no usable template, use the original centre test.
                samples.append(
                    [
                        centre,
                        peak,
                        fit if np.isfinite(fit) else centre,
                        extra if np.isfinite(extra) else centre,
                    ]
                )
        if not samples:
            return np.full(4, np.nan)
        return (1 - np.clip(np.array(samples) / 100, 0, 1)).mean(axis=0)

    return sample
