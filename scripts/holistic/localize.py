"""Localize raw spots without an OTF. Positions use pixel centers i+0.5."""

import numpy as np


def patches(image, uv, r):
    x, y = np.floor(uv).astype(int).T
    p = np.arange(-r, r + 1)
    return image[
        (y[:, None, None] + p[None, :, None]).clip(0, image.shape[0] - 1),
        (x[:, None, None] + p).clip(0, image.shape[1] - 1),
    ].astype(float)


def gradient_center(a, radius):
    """Intersect diagonal cell gradients using robust distance weights."""
    left = a[:, :-1, :-1]
    right = a[:, 1:, 1:]
    diag = right - left
    cross = a[:, :-1, 1:] - a[:, 1:, :-1]
    gx = diag + cross
    gy = diag - cross
    mag = np.hypot(gx, gy).clip(min=1e-9)
    nx, ny = -gy / mag, gx / mag
    grid = np.arange(a.shape[1] - 1) + 0.5 - a.shape[1] // 2
    x, y = np.meshgrid(grid, grid)
    b = nx * x + ny * y
    w0 = mag**2 * np.exp(-(x * x + y * y) / (2 * radius**2))
    w = w0

    def total(a):
        return a.sum((1, 2))

    for i in range(3):
        xx = total(w * nx * nx) + 1e-8
        yy = total(w * ny * ny) + 1e-8
        xy = total(w * nx * ny)
        px = total(w * nx * b)
        py = total(w * ny * b)
        det = (xx * yy - xy**2).clip(min=1e-12)
        cx = (px * yy - py * xy) / det
        cy = (py * xx - px * xy) / det
        residual = nx * cx[:, None, None] + ny * cy[:, None, None] - b
        w = w0 / (1 + (residual / 0.5) ** 2)
    return np.c_[cx, cy]


def peak3(a):
    m = a.shape[1] // 2
    log = np.log(a.clip(min=1))
    low = np.c_[log[:, m, m - 1], log[:, m - 1, m]]
    high = np.c_[log[:, m, m + 1], log[:, m + 1, m]]
    curvature = 2 * log[:, m, m, None] - low - high
    return np.where(
        curvature > 0.05, 0.5 * (high - low) / np.maximum(curvature, 0.05), np.nan
    )


def locate(image, uv, large=False):
    r = 6 if large else 3
    raw = patches(image, uv, r)
    bg = np.median(
        np.concatenate(
            [raw[:, 0], raw[:, -1], raw[:, 1:-1, 0], raw[:, 1:-1, -1]], axis=1
        ),
        axis=1,
    )
    a = np.maximum(0, raw - bg[:, None, None])
    grid = np.arange(-r, r + 1)
    origin = np.floor(uv) + 0.5
    result = {"stored": uv}

    def save(name, delta):
        pt = origin + delta
        valid = (np.linalg.norm(pt - uv, axis=1) < (2 if large else 0.8)) & (
            a.max((1, 2)) > 5
        )
        result[name] = np.where(valid[:, None], pt, uv)

    phase = np.exp(2j * np.pi * grid / len(grid))
    moments = np.stack([a.sum(1), a.sum(2)], axis=1)
    save("phase", np.angle((moments * phase).sum(2)) * len(grid) / (2 * np.pi))
    save("radial", gradient_center(a, 2.7 if large else 1.05))
    save("log3", peak3(a))
    # Across multiple intensity levels, attenuate neighboring spots.
    for power in (1, 2):
        w = a**power
        norm = w.sum((1, 2)).clip(min=1)
        save(
            "mass" + str(power), np.c_[w.sum(1) @ grid, w.sum(2) @ grid] / norm[:, None]
        )
    return result


def temporal(x, time, trusted, radius=0.25, tolerance=0.006):
    """Blend only ambiguous points with one compatible pair of trusted neighbors."""
    from scipy.spatial import cKDTree

    out = x.copy()
    for t in np.unique(time):
        rows = np.flatnonzero((time == t) & ~trusted)
        left = x[(time == t - 1) & trusted]
        right = x[(time == t + 1) & trusted]
        if not len(rows) or not len(left) or not len(right):
            continue
        a = cKDTree(left).query_ball_point(x[rows], radius)
        b = cKDTree(right).query_ball_point(x[rows], radius)
        for i, j, k in zip(rows, a, b):
            if not j or not k or len(j) * len(k) > 256:
                continue
            mids = ((left[j, None, :] + right[k]) / 2).reshape(-1, 3)
            good = mids[np.linalg.norm(mids - x[i], axis=1) < tolerance]
            if len(good) == 1:
                out[i] = (x[i] + good[0]) / 2
    return out
