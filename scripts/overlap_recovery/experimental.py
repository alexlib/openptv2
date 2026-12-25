"""Read-only experimental four-view data and sealed, block-packed linkage."""

from functools import lru_cache
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import yaml
import zarr

from openptv2.storage.linkage_blocks import BlockSet


@lru_cache(maxsize=16)
def _layout(run_dir):
    config = run_dir / "parameters_Run1.yaml"
    if not config.exists():
        config = run_dir / "parameters_Run2.yaml"
    cfg = yaml.safe_load(config.read_text())
    order = tuple(cfg["ptv"].get("splitter_order") or [0, 1, 3, 2])
    if sorted(order) != list(range(4)):
        raise ValueError("Invalid quadrant order")
    return cfg["sequence"]["base_name"][0], order


def read_views(run_dir: Path, t: int) -> np.ndarray:
    """Read one raw frame in calibration camera order, without filtering."""
    if t < 1:
        raise ValueError("Expected a one-based frame")
    run_dir = Path(run_dir)
    pattern, order = _layout(run_dir)
    raw = iio.imread(run_dir / (pattern % t))
    if raw.shape != (1024, 1024) or raw.dtype != np.uint8:
        raise ValueError("Expected a 1024-square uint8 splitter frame")
    views = raw.reshape(2, 512, 2, 512)
    return np.stack([views[q // 2, :, q % 2, :] for q in order])


def _store_dir(run_dir):
    if (run_dir / "res/run.zarr/targets").is_dir():
        return run_dir
    # The original CompleteTest stores retain trajectories but no raw targets.
    # Only accept the full companion run if its raw images are the same files.
    base = run_dir.parents[1]
    if base.name == "CompleteTest" and run_dir.parent.name in {"wp1", "wp2"}:
        other = (
            base.with_name("CompleteTest-lesson-full") / run_dir.parent.name / "test"
        )
        if (other / "img").samefile(run_dir / "img") and _layout(other) == _layout(
            run_dir
        ):
            return other
    raise ValueError("No matching store with camera targets")


def load(run_dir: Path, first: int, last: int):
    """Return mm positions, in-window adjacent edges and observed local xy.

    Frame numbers are one-based inclusive. Targets use index + 0.5 for
    pixel centres, NaN for missing views. No smoothed positions or projections.
    """
    if first < 1 or last < first:
        raise ValueError("Expected 1 <= first <= last")
    source = _store_dir(Path(run_dir))
    store = zarr.open_group(source / "res/run.zarr", mode="r")
    meta = store["meta"].attrs
    if not meta.get("sealed") or meta.get("raw_units") != "mm":
        raise ValueError("Expected a sealed raw mm store")
    blocks = BlockSet(store["linkage/ptv_is"])
    cameras = [store[f"targets/cam_{j}"] for j in range(4)]
    corr = store["correspondences"]
    xyz, edges, pixels = {}, set(), {}
    forward = None
    for f in range(first, last + 1):
        key = f"frame_{f:06d}"
        c = corr[key][:]
        links = blocks.read(f)
        if links is None:
            raise ValueError(f"Missing linkage at {f}")
        pos = links["pos"]
        if c.shape != (len(pos), 7) or not np.array_equal(c[:, :3], pos):
            raise ValueError(f"Position mismatch at {f}")
        if forward is not None:
            src = np.flatnonzero(forward >= 0)
            dst = forward[src]
            prev = links["prev"]
            if (
                np.any(dst >= len(pos))
                or np.count_nonzero(prev >= 0) != len(src)
                or not np.array_equal(prev[dst], src)
            ):
                raise ValueError(f"Nonreciprocal links into {f}")
            edges.update((f - 1, int(i), f, int(j)) for i, j in zip(src, dst))
        forward = links["next"]
        xyz[f] = pos
        xy = np.full((len(c), 4, 2), np.nan)
        for j, cam in enumerate(cameras):
            targets = cam[key][:]
            ids = c[:, 3 + j]
            rows = ids != -1
            idx = ids[rows].astype(np.intp)
            if (
                np.any(idx < 0)
                or np.any(idx >= len(targets))
                or not np.array_equal(idx, ids[rows])
                or not np.array_equal(targets[idx, 0], idx)
            ):
                raise ValueError(f"Invalid target indices at {f}, camera {j}")
            xy[rows, j] = targets[idx, 1:3]
        pixels[f] = xy
    return xyz, edges, pixels
