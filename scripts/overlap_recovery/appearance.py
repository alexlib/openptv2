"""Image evidence for tracklet joins in a four-view, 8-bit splitter recording.

Each row describes a candidate endpoint, never a forced decomposition of
a merged image. Neighbouring predictions and asymmetric or clipped cores
veto evidence. Unresolved, nearly coincident partners can still pass.
"""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import yaml
from scipy.spatial import cKDTree

_Y, _X = np.mgrid[-3:4, -3:4]
_RING = np.maximum(abs(_X), abs(_Y)) == 3
# Log integrated light, RMS width in pixels and fractional anisotropy.
_FLOOR = np.array([0.20, 0.06, 0.10])


def _measure(view, xy):
    h, w = view.shape
    out = np.full((len(xy), 3), np.nan, dtype=np.float32)
    idx = np.flatnonzero(((xy >= 3) & (xy < [w - 3.5, h - 3.5])).all(axis=1))
    if not len(idx):
        return out
    # Never use the same light as independent evidence for two endpoints.
    separation = cKDTree(xy[idx]).query(xy[idx], k=2)[0][:, 1]
    idx = idx[separation > 3]
    if not len(idx):
        return out
    x, y = np.rint(xy[idx]).astype(int).T[:, :, None, None]
    p = view[y + _Y, x + _X].astype(np.float32)
    bg = np.median(p[:, _RING], axis=1)[:, None, None]
    dx = x + _X - xy[idx, 0, None, None]
    dy = y + _Y - xy[idx, 1, None, None]
    core = dx**2 + dy**2 <= 2.5**2
    signal = np.maximum(p - bg - 10, 0) * core
    flux = signal.sum(axis=(1, 2))
    weights = signal / np.maximum(flux[:, None, None], 1)

    def moment(value):
        return (weights * value).sum(axis=(1, 2))

    mx, my = moment(dx), moment(dy)
    xx = moment(dx**2) - mx**2
    yy = moment(dy**2) - my**2
    cross = moment(dx * dy) - mx * my
    trace = xx + yy
    anisotropy = np.hypot(xx - yy, 2 * cross) / np.maximum(trace, 1e-6)
    good = (
        (signal.max(axis=(1, 2)) > 30)
        & ~((p == 255) & core).any(axis=(1, 2))
        & (np.hypot(mx, my) < 0.65)
        & (trace > 0.08)
        & (trace < 2.5)
        & (anisotropy < 0.85)
    )
    out[idx[good]] = np.column_stack(
        (np.log(flux[good]), np.sqrt(trace[good] / 2), anisotropy[good])
    )
    return out


def features(run_dir: Path, pixels: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Return (n,4,3) standardized descriptors from 1-based frame numbers.

    Pass the whole sequence together. The first eight supplied frames set
    per-camera medians and MAD scales. Missing frames or views are NaN.
    """
    if not pixels:
        return {}
    cfg = yaml.safe_load((run_dir / "parameters_Run1.yaml").read_text())
    pattern = cfg["sequence"]["base_name"][0]
    order = cfg["ptv"].get("splitter_order") or [0, 1, 3, 2]
    result = {}
    for frame in sorted(pixels):
        # OpenPTV target centers use index + 0.5 (segmentation.py).
        xy = np.asarray(pixels[frame], dtype=float) - 0.5
        if xy.ndim != 3 or xy.shape[1:] != (4, 2):
            raise ValueError("Expected pixels with shape (n, 4, 2)")
        path = run_dir / (pattern % frame)
        z = result[frame] = np.full((len(xy), 4, 3), np.nan, dtype=np.float32)
        if not len(xy) or not path.is_file():
            continue
        raw = iio.imread(path)
        if raw.ndim != 2 or raw.dtype != np.uint8 or any(n % 2 for n in raw.shape):
            raise ValueError("Expected even-sized, 8-bit grayscale splitter images")
        views = raw.reshape(2, raw.shape[0] // 2, 2, raw.shape[1] // 2)
        for cam, q in enumerate(order):
            z[:, cam] = _measure(views[q // 2, :, q % 2, :], xy[:, cam])

    calibration = np.concatenate(list(result.values())[:8])
    for cam in range(4):
        X = calibration[:, cam]
        X = X[np.isfinite(X).all(axis=1)]
        center = np.median(X, axis=0) if len(X) else np.zeros(3)
        scale = _FLOOR
        if len(X) >= 20:
            scale = np.maximum(scale, 1.4826 * np.median(abs(X - center), axis=0))
        for z in result.values():
            z[:, cam] = (z[:, cam] - center) / scale
    return result


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Typical unrelated pairs differ by about one unit. No common view gives NaN."""
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if not valid.any():
        return np.nan
    # Bound outliers and give flux higher weight than sampling-sensitive shape.
    delta = np.minimum(np.abs(a[valid] - b[valid]), 3)
    return float(np.median(delta @ [0.5, 0.3, 0.2]))
