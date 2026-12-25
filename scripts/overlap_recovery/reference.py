"""Read the frozen four-camera OpenPTV2 reference without consulting truth."""

from pathlib import Path

import numpy as np
import zarr


def load_reference(run_dir: Path, first: int, last: int):
    """Return mm positions, directed links and local target xy for an inclusive window.

    Frame numbers are one-based. Point and camera indices are zero-based.
    Only links internal to the window are returned. Missing views have NaN xy.
    """
    if first < 1 or last < first:
        raise ValueError("Expected 1 <= first <= last")
    store = zarr.open_group(Path(run_dir) / "res" / "run.zarr", mode="r")
    if store["meta"].attrs["raw_units"] != "mm":
        raise ValueError("Expected mm reference positions")
    xyz, edges, pixels = {}, set(), {}
    cameras = [store[f"targets/cam_{cam}"] for cam in range(4)]
    forward = None
    for frame in range(first, last + 1):
        key = f"frame_{frame:06d}"
        corr = store[f"correspondences/{key}"][:]
        links = store[f"linkage/ptv_is/{key}"]
        pos = links["pos"][:]
        prev = links["prev"][:]
        nxt = links["next"][:]
        if corr.shape != (len(pos), 7) or not np.array_equal(pos, corr[:, :3]):
            raise ValueError(f"Correspondence and linkage rows disagree at {frame}")
        if prev.shape != (len(pos),) or nxt.shape != (len(pos),):
            raise ValueError(f"Inconsistent link lengths at {frame}")
        if forward is not None:
            src = np.flatnonzero(forward >= 0)
            dst = forward[src]
            if (
                np.any(dst >= len(pos))
                or len(src) != np.count_nonzero(prev >= 0)
                or not np.array_equal(prev[dst], src)
            ):
                raise ValueError(f"Nonreciprocal links into frame {frame}")
            edges.update((frame - 1, int(i), frame, int(j)) for i, j in zip(src, dst))
        forward = nxt
        xyz[frame] = pos
        xy = np.full((len(pos), 4, 2), np.nan)
        for cam, camera in enumerate(cameras):
            targets = camera[key][:]
            ids = corr[:, 3 + cam]
            rows = np.flatnonzero(ids != -1)
            idx = ids[rows].astype(np.intp)
            if (
                np.any(idx < 0)
                or not np.array_equal(ids[rows], idx)
                or np.any(idx >= len(targets))
                or not np.array_equal(targets[idx, 0], idx)
            ):
                raise ValueError(
                    f"Invalid target indices at frame {frame}, camera {cam}"
                )
            xy[rows, cam] = targets[idx, 1:3]
        pixels[frame] = xy
    return xyz, edges, pixels
