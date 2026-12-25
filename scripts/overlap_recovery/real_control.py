"""Independent WP1/WP2 midpoint interpolation control on observable 2D tracklets.

Run with python -m scripts.overlap_recovery.real_control ~/Downloads/HiDImaging/CompleteTest
Twenty short and ten independent long windows per run, four quadrants pooled. The reference is a strict chain
of reciprocal centroid matches, not a known particle ID. Requiring continuous
visibility preferentially selects isolated, slowly moving images. Neither model
uses any inside-gap coordinates to predict. Endpoint pairing and evaluation
eligibility DO use the chain, so this measures conditional interpolation only.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def predict(before, left, right, after, span, history=2):
    """Linear and cubic Hermite midpoint from endpoints and exterior secants."""
    linear = (left + right) / 2
    cubic = linear + span / (8 * history) * ((left - before) - (after - right))
    return linear, cubic


def centroids(frame, bg):
    """Thresholded brightness centres in sensor coordinates, excluding seams."""
    im = cv2.subtract(frame, bg)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((im > 40).astype(np.uint8))
    x, y, w, h, area = stats.T
    keep = (area >= 2) & (area <= 20)
    for coord, width, size in ((x, w, im.shape[1]), (y, h, im.shape[0])):
        local = coord % (size // 2)
        keep &= (local >= 6) & (local + width <= size // 2 - 6)
    rows, cols = np.nonzero(labels)
    lab = labels[rows, cols]
    weights = im[rows, cols]

    def sums(values):
        return np.bincount(lab, weights=values, minlength=n)[keep]

    total = sums(weights)
    return np.column_stack([sums(weights * v) / total + 0.5 for v in (cols, rows)])


def matches(a, b):
    """Return reciprocal indices, requiring a 1.5x margin on both sides."""
    out = np.full(len(a), -1)
    if not len(a) or not len(b):
        return out
    d, j = cKDTree(b).query(a, k=2)
    r, i = cKDTree(a).query(b, k=2)
    best = j[:, 0]
    ok = (i[best, 0] == np.arange(len(a))) & (d[:, 0] <= 3)
    ok &= 1.5 * d[:, 0] < np.minimum(d[:, 1], r[best, 1])
    out[ok] = best[ok]
    return out


def traces(frames):
    """Return chains aligned on each centre-frame detection, NaN after a loss."""
    mid = len(frames) // 2
    arr = np.full((len(frames), len(frames[mid]), 2), np.nan)
    arr[mid] = frames[mid]
    for step in (-1, 1):
        idx = np.arange(len(frames[mid]))
        for t in range(mid + step, len(frames) if step > 0 else -1, step):
            lookup = matches(frames[t - step], frames[t])
            alive = idx >= 0
            idx[alive] = lookup[idx[alive]]
            alive = idx >= 0
            arr[t, alive] = frames[t][idx[alive]]
    return arr


def scores(chains, half):
    mid = len(chains) // 2
    left, right = chains[mid - half], chains[mid + half]
    linear, cubic = predict(
        chains[mid - half - 2], left, right, chains[mid + half + 2], 2 * half
    )

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    return np.column_stack(
        (
            norm(right - left) / (2 * half),
            norm(linear - chains[mid]),
            norm(cubic - chains[mid]),
        )
    )


def summarize(rows):
    errors = rows[:, 1:]
    return dict(
        n=len(rows),
        median=np.median(errors, axis=0).tolist(),
        p90=np.percentile(errors, 90, axis=0).tolist(),
        cubic_wins=float(np.mean(errors[:, 1] < errors[:, 0])),
    )


def inputs(img_dir):
    files = sorted(img_dir.glob("*.tif"))

    def read(n):
        frame = cv2.imread(str(files[n - 1]), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.shape != (1024, 1024) or frame.dtype != np.uint8:
            raise ValueError(f"Unexpected splitter image at {files[n - 1]}")
        return frame

    # Background sample is disjoint from all scoring and slope windows.
    bg = np.median([read(t) for t in range(1, 82, 2)], axis=0).astype(np.uint8)
    return read, bg


def study(img_dir):
    read, bg = inputs(img_dir)
    windows = [
        traces([centroids(read(t), bg) for t in range(m - 6, m + 7)])
        for m in range(200, 4800, 230)
    ]
    chains = np.concatenate(windows, axis=1)
    common = np.isfinite(chains).all(axis=(0, 2))
    for half in (1, 2, 4):
        rows = scores(chains, half)
        ok = np.isfinite(rows).all(axis=1)
        speed = rows[:, 0]
        yield dict(
            span=2 * half,
            anchors=len(rows),
            retained=summarize(rows[ok]),
            common=summarize(rows[common]),
            slow=summarize(rows[common & (speed < 0.5)]),
            fast=summarize(rows[common & (speed >= 0.5)]),
        )


def long_prediction(chains, half):
    """Choose common endpoints for one span and estimate each slope separately."""
    m = len(chains) // 2
    a, b = m - half, m + half
    keep = np.isfinite(chains[[a - 1, b + 1]]).all(axis=(0, 2))

    def slope(t, direction):
        dt = direction * np.arange(1, 6)
        secants = (chains[t + dt][:, keep] - chains[t, keep]) / dt[:, None, None]
        return np.nanmedian(secants, axis=0)

    p, q = chains[a, keep], chains[b, keep]
    straight = (p + q) / 2
    correction = (slope(a, -1) - slope(b, 1)) * half / 4
    return keep, np.stack(
        [straight, straight + correction / 2, straight + correction], axis=1
    )


def contrast(frame, predictions):
    """Mean-ready clipped contrast, counting outside-quadrant predictions as zero."""
    xy = predictions - 0.5
    size = np.array(frame.shape[::-1]) // 2
    # Straight chord is inside the observed quadrant. Reject any curved prediction
    # crossing its edge, or too close for a 7-by-7 neighbourhood.
    local = xy - (xy[:, :1] // size) * size
    ok = ((local >= 3) & (local < size - 4)).all(axis=2)
    out = np.zeros(ok.shape)
    x, y = np.rint(xy[ok]).astype(int).T
    dy, dx = np.mgrid[-3:4, -3:4].reshape(2, -1)
    patches = frame[y[:, None] + dy, x[:, None] + dx]
    out[ok] = np.clip((patches[:, 24] - np.median(patches, axis=1)) / 100, 0, 1)
    return out


def long_study(img_dir):
    read, bg = inputs(img_dir)
    batches = {3: [], 9: [], 18: []}
    anchors = 0
    for m in range(315, 4800, 460):
        raw = read(m)
        chains = traces([centroids(read(t), bg) for t in range(m - 23, m + 24)])
        anchors += chains.shape[1]
        for half, batch in batches.items():
            keep, pred = long_prediction(chains, half)
            error = np.linalg.norm(pred - chains[23, keep, None, :], axis=2)
            speed = np.linalg.norm(
                chains[23 + half, keep] - chains[23 - half, keep], axis=1
            ) / (2 * half)
            batch.append(np.column_stack((speed, error, contrast(raw, pred))))

    def stats(rows):
        errors = rows[:, 1:4]
        return dict(
            n=len(rows),
            median=np.median(errors, axis=0).tolist(),
            p90=np.percentile(errors, 90, axis=0).tolist(),
            mean_contrast=rows[:, 4:].mean(axis=0).tolist(),
        )

    for half, batch in batches.items():
        rows = np.concatenate(batch)
        yield dict(
            span=2 * half,
            anchors=anchors,
            retained=stats(rows),
            slow=stats(rows[rows[:, 0] < 0.5]),
            fast=stats(rows[rows[:, 0] >= 0.5]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    results = dict(
        reference="Matched 2D centroids, conditional on visibility and endpoint pairing. No experimental identity truth.",
        units="Euclidean midpoint error (pixels). Fast = chord speed >= 0.5 px/frame. Contrast = clipped centre excess over 7x7 median divided by 100.",
        short_methods=["linear", "cubic exterior 2-step secants"],
        long_methods=[
            "linear",
            "half cubic correction",
            "cubic exterior median 1-5 step secants",
        ],
        short={},
        long={},
    )
    for run in ("wp1", "wp2"):
        img = args.root / run / "test/img"
        results["short"][run] = list(study(img))
        results["long"][run] = list(long_study(img))
    print(json.dumps(results, indent=2, allow_nan=False))
