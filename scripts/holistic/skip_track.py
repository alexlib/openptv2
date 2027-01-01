"""Stereo on anchor frames, exclusive local ray intersections between them."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import observation_rays
from openptv2.plugins.two_phase_tracking import (
    TwoPhaseTracker,
    TwoPhaseTrackerConfig,
    _links_to_linkage,
)
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .motion_stereo import project
from .skip_audit import votes
from .stream_peaks import points
from .stream_replay import capture, segments
from .stream_stereo import stereo, targets


def fill(pred, uv, cs, cp):
    ids = votes(project(pred, cs, cp), uv)
    rows = np.flatnonzero((ids >= 0).sum(1) >= 3)
    ids = ids[rows]
    h = np.zeros((len(rows), 3, 3))
    rhs = np.zeros((len(rows), 3, 1))
    for c in range(4):
        m = ids[:, c] >= 0
        if not m.any():
            continue
        o, d = observation_rays(uv[c][ids[m, c]], cs[c], cp)
        p = np.eye(3) - d[:, :, None] * d[:, None, :]
        h[m] += p
        rhs[m] += p @ o[:, :, None]
    xyz = np.linalg.solve(h, rhs)[:, :, 0]
    return xyz, ids, rows


def track(x, uv, cs, cp, radius):
    if len(x) % 2 != 1 or len(x) != len(uv):
        raise ValueError(
            "Require matching odd-length windows with both endpoints reconstructed"
        )
    tracker = TwoPhaseTracker(
        TwoPhaseTrackerConfig(v_max=radius, max_gap=1, bidirectional=True)
    )
    raw = tracker.track_frames(x[::2])
    links = []
    pairs = [[] for _ in x]
    for t, i, u, j in raw:
        if u == t + 1:
            pairs[2 * t + 1].append((i, j))
    seen = {}
    for t in range(1, len(x) - 1, 2):
        x[t] = np.empty((0, 3))
        seen[t] = np.empty((0, 4), int)
        if not pairs[t]:
            continue
        a, b = np.asarray(pairs[t]).T
        x[t], seen[t], keep = fill((x[t - 1][a] + x[t + 1][b]) / 2, uv[t], cs, cp)
        for r, k in enumerate(keep):
            links.extend([(t - 1, int(a[k]), t, r), (t, r, t + 1, int(b[k]))])
    return links, seen


def run(root, seq, first, skip=True):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    path = root / f"skip{seq}_{first}.zarr"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    cp, vp, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    s = RunStore(path, mode="w")
    frames = list(range(first, first + 45))
    x = []
    uv = []
    for n, (t, rec) in enumerate(zip(frames, capture(src, frames), strict=True)):
        for c, a in enumerate(rec):
            s.write_targets(c, t, targets(a))
        if not skip or n % 2 == 0:
            pos, ids = stereo(rec, cs, cp, vp, True)
            s.write_correspondences(t, pos, ids)
            x.append(pos)
            uv.append(None)
        else:
            x.append(None)
            uv.append([points(a, True) for a in rec])
    if skip:
        links, seen = track(x, uv, cs, cp, 1.3)
    else:
        links = TwoPhaseTracker(
            TwoPhaseTrackerConfig(v_max=0.65, max_gap=1, bidirectional=True)
        ).track_frames(x)
        seen = {}
    for t, ids in seen.items():
        s.write_correspondences(frames[t], x[t], ids)
    s.write_linkage_many(
        frames, _links_to_linkage(links, frames, list(map(len, x))), x, name="ptv_is"
    )
    wall = perf_counter() - start
    good = segments(links)
    return dict(
        seq=seq,
        first=first,
        wall=wall,
        links=sum(len(g) - 1 for g in good),
        long=sum(len(g) >= 20 for g in good),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    rows = []
    for seq in (6, 7):
        for first in (1, 2):
            rows.append(run(root, seq, first))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(root / "skip_wall.csv", index=False)
