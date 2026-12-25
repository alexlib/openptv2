"""Empirical phase-dependent single-image patches from development frames only."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import yaml
from scipy.ndimage import shift
from scipy.spatial import cKDTree

_Y, _X = np.mgrid[-3:4, -3:4]
_RING = np.maximum(abs(_Y), abs(_X)) == 3
_BINS = 5


def _samples(view, xy):
    """Select isolated unsaturated peaks. This is a proxy for single tracers."""
    xy = xy[np.isfinite(xy).all(axis=1)] - 0.5  # OpenPTV target convention
    dist = cKDTree(xy).query(xy, k=2)[0][:, 1]
    ij = np.rint(xy).astype(int)
    use = (dist > 6) & ((ij >= 3) & (ij < np.array(view.shape[::-1]) - 3)).all(axis=1)
    x, y = ij[use].T[:, :, None, None]
    phase = xy[use] - ij[use]
    p = view[y + _Y, x + _X].astype(np.float32)
    clipped = p.max(axis=(1, 2)) >= 255
    p = np.maximum(p - np.median(p[:, _RING], axis=1)[:, None, None], 0)
    peak = p.max(axis=(1, 2))
    p /= np.maximum(peak, 1)[:, None, None]
    # Exclude untracked neighbours near the perimeter and off-centre light.
    weights = np.maximum(p - 0.08, 0)
    weights /= np.maximum(weights.sum(axis=(1, 2)), 1)[:, None, None]
    center = np.column_stack([(weights * d).sum(axis=(1, 2)) for d in (_X, _Y)])
    ok = (
        ~clipped
        & (peak >= 60)
        & (p[:, 3, 3] >= 0.75)
        & (p[:, _RING].max(axis=1) < 0.25)
        & (np.linalg.norm(center - phase, axis=1) < 0.4)
    )
    return phase[ok], p[ok]


class Library:
    """Bilinear interpolation of phase medians, wrapped with pixel translations."""

    def __init__(self, samples):
        self.phase_counts = np.zeros((4, _BINS, _BINS), dtype=int)
        self._grid = np.empty((4, _BINS + 2, _BINS + 2, 7, 7))
        for cam, rows in enumerate(samples):
            if not rows:
                continue
            phases, patches = map(np.concatenate, zip(*rows))
            bins = np.clip(((phases + 0.5) * _BINS).astype(int), 0, _BINS - 1)
            for iy, ix in np.ndindex(_BINS, _BINS):
                sel = (bins[:, 0] == ix) & (bins[:, 1] == iy)
                self.phase_counts[cam, iy, ix] = sel.sum()
                if sel.any():
                    self._grid[cam, iy + 1, ix + 1] = np.median(patches[sel], axis=0)
        self.counts = self.phase_counts.sum(axis=(1, 2))
        if not self.counts.any():
            raise ValueError("No isolated tracer patches in training frames 1–100")
        for cam in np.flatnonzero(self.counts):
            grid = self._grid[cam]
            seen = np.argwhere(self.phase_counts[cam])
            for iy, ix in np.argwhere(self.phase_counts[cam] == 0):
                diff = np.array([iy, ix]) - seen
                k = np.argmin((diff**2).sum(axis=1))
                a, b = seen[k]
                grid[iy + 1, ix + 1] = shift(
                    grid[a + 1, b + 1], diff[k] / _BINS, order=1
                )
            # Crossing the phase boundary moves the centre by one whole pixel.
            grid[0, 1:-1] = shift(grid[-2, 1:-1], (0, -1, 0), order=0)
            grid[-1, 1:-1] = shift(grid[1, 1:-1], (0, 1, 0), order=0)
            grid[:, 0] = shift(grid[:, -2], (0, 0, -1), order=0)
            grid[:, -1] = shift(grid[:, 1], (0, 0, 1), order=0)
        if not self.counts.all():
            self._grid[self.counts == 0] = np.median(
                self._grid[self.counts > 0], axis=0
            )

    def kernel(self, cam, dx, dy):
        """Peak-normalized 7x7 at offsets from the central pixel, x right, y down."""
        if not (0 <= cam < 4 and -0.5 <= dx <= 0.5 and -0.5 <= dy <= 0.5):
            raise ValueError("Expected camera 0..3 and offsets within half a pixel")
        x = (dx + 0.5) * _BINS + 0.5
        y = (dy + 0.5) * _BINS + 0.5
        j, i = int(x), int(y)
        u, v = x - j, y - i
        g = self._grid[cam]
        p = (1 - v) * ((1 - u) * g[i, j] + u * g[i, j + 1]) + v * (
            (1 - u) * g[i + 1, j] + u * g[i + 1, j + 1]
        )
        return p / p.max()


def learn(run_dir: Path, pixels: dict[int, np.ndarray]) -> Library:
    """Learn from available 1-based frames 1–100, independent of later pixels.

    Counts are patch observations, including repeat sightings. Empty phase
    bins borrow a translated neighbour. Cameras with zero observations use
    the median of available cameras and retain a reported count of zero.
    """
    config = run_dir / "parameters_Run1.yaml"
    if not config.exists():
        config = run_dir / "parameters_Run2.yaml"
    cfg = yaml.safe_load(config.read_text())
    pattern = cfg["sequence"]["base_name"][0]
    order = cfg["ptv"].get("splitter_order") or [0, 1, 3, 2]
    samples = [[], [], [], []]
    for frame in range(1, 101):
        if frame not in pixels or not len(pixels[frame]):
            continue
        path = run_dir / (pattern % frame)
        if not path.is_file():
            continue
        raw = iio.imread(path)
        if raw.ndim != 2 or raw.dtype != np.uint8 or any(d % 2 for d in raw.shape):
            raise ValueError("Expected even-sized, 8-bit grayscale splitter images")
        views = raw.reshape(2, raw.shape[0] // 2, 2, raw.shape[1] // 2)
        for cam, q in enumerate(order):
            phase, p = _samples(views[q // 2, :, q % 2, :], pixels[frame][:, cam])
            if len(p):
                samples[cam].append((phase, p))
    return Library(samples)
