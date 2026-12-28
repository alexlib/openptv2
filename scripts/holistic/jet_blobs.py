"""Audit binary camera streams and track all frames using day two calibration."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from openptv2.plugins.two_phase_tracking import track_store
from openptv2.recorrespond import correspond_frame, load_parameters
from openptv2.storage import RunStore

from .jet_runs import ROOT


def decode(words):
    left, right = words[:, 0] % 65536, words[:, 0] >> 16
    top, bottom = words[:, 1] % 65536, words[:, 1] >> 16
    n = words[:, 2] % 16777216
    x = (words[:, 2] >> 24) / 256 + words[:, 3] % 4096
    y = (words[:, 3] >> 12) / 256
    valid = (
        (left <= x)
        & (x <= right)
        & (top <= y)
        & (y <= bottom)
        & (right < 2304)
        & (bottom < 1720)
    )
    nx = right - left + 1
    ny = bottom - top + 1
    mask = (
        valid & (n >= 20) & (n <= 500) & (nx >= 5) & (ny >= 5) & (nx <= 30) & (ny <= 30)
    )
    # No integrated intensity recorded. Disable brightness discrimination.
    a = np.column_stack((x + 0.5, y + 0.5, n, nx, ny))[mask]
    return int((~valid).sum()), np.column_stack(
        (
            np.arange(len(a)),
            a[np.argsort(a[:, 1])],
            np.full(len(a), 1000),
            np.full(len(a), -1),
        )
    )


def stream(path, full=False):
    a = np.memmap(path, "<u4", "r")
    start = 15
    ids = []
    counts = []
    sample = []
    n = int(a[0])
    for i in range(n):
        _, idx, num = map(int, a[start : start + 3])
        end = start + 3 + 4 * num
        invalid, data = decode(a[start + 3 : end].reshape(num, 4))
        ids.append(idx)
        counts.append([num, len(data), invalid])
        if full or n // 2 - 50 <= i < n // 2 + 50:
            sample.append(data)
        start = end
    if start != len(a) or not np.all(np.diff(ids) == 1):
        raise ValueError(path)
    return ids, np.asarray(counts), sample


def main(root, names):
    cp, vp, cals, params = load_parameters(root / "wide6/r0/parameters_Run1.yaml")
    for name in names:
        path = ROOT / "15022019" / name
        frames, counts, views = zip(
            *(stream(path / f"b{j}_part0.dat", full=True) for j in range(4))
        )
        assert all(f == frames[0] for f in frames)
        n = len(frames[0])
        report = dict(
            first=frames[0][0],
            last=frames[0][-1],
            frames=n,
            records=int(np.sum(counts, axis=(0, 1))[0]),
            invalid=int(np.sum(counts, axis=(0, 1))[2]),
            median_counts=np.median(counts, axis=1).tolist(),
            sample=[frames[0][0], frames[0][-1]],
        )
        print(name, report, flush=True)
        dest = root / ("full_" + name)
        dest.mkdir()
        store = RunStore(dest / "run.zarr", mode="w")
        start = perf_counter()
        points = []
        for t in range(n):
            for c in range(4):
                store.write_targets(c, t + 1, views[c][t])
            p, ids = correspond_frame(store, t + 1, cp, cals, vp, min_cams=3)
            store.write_correspondences(t + 1, p, ids)
            points.append(len(p))
        report["points"] = sum(points)
        edges = track_store(store, list(range(1, n + 1)), params["track"], cals, cp)
        report.update(edges=len(edges), seconds=perf_counter() - start)
        (dest / "audit.json").write_text(json.dumps(report, indent=2))
        print(name, report, flush=True)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]).resolve(),
        sys.argv[2:] or ["Sequence8", "Sqeuence9", "Sequence10"],
    )
