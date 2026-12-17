"""How smooth are the trajectories in a store? Steps, accelerations and jumps.

A wrong link (two bubbles joined into one track, or a ghost in the middle of a track) shows as a jump: one step
far off the line the neighbours draw. Its second difference |x[i+1] - 2 x[i] + x[i-1]| is then far above the
triangulation noise. Real bubble accelerations at 10 Hz are small, so a large second difference means a jump.

    uv run python bench/track_quality.py STORE [STORE ...] [--jump-mm 10] [--min-len 10]

Positions in the stores are in mm (openptv2 run stores) or m (flowtracks stores, scaled here by --unit).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr


def load(store: Path, group: str = "trajectories", first: int | None = None, last: int | None = None):
    g = zarr.open(str(store), mode="r")[group]
    tj, tm, pos = g["trajid"][:], g["time"][:], g["pos"][:].astype(float)
    keep = np.ones(len(tm), bool) if first is None else (tm >= first) & (tm <= last)
    tj, tm, pos = tj[keep], tm[keep], pos[keep]
    order = np.lexsort((tm, tj))
    return tj[order], tm[order], pos[order]


def unit_scale(pos: np.ndarray) -> float:
    """1000 when positions are in metres (a bubble cloud a few metres wide has |x| < 5), else 1."""
    return 1000.0 if np.nanpercentile(np.abs(pos), 99) < 5 else 1.0


def second_differences(tj, tm, pos):
    """Second difference at every inner point of a track whose neighbours are one frame apart.

    Returns (index of the middle point, |d2| in the store's unit, step length before it)."""
    same = (tj[1:] == tj[:-1]) & (tm[1:] - tm[:-1] == 1)
    mid = np.flatnonzero(same[:-1] & same[1:]) + 1
    d2 = pos[mid + 1] - 2 * pos[mid] + pos[mid - 1]
    return mid, np.linalg.norm(d2, axis=1), np.linalg.norm(pos[mid] - pos[mid - 1], axis=1)


def report(store: Path, jump_mm: float, min_len: int, first=None, last=None) -> dict:
    tj, tm, pos = load(store, first=first, last=last)
    s = unit_scale(pos)
    pos = pos * s
    ids, start, n = np.unique(tj, return_index=True, return_counts=True)
    keep = np.isin(tj, ids[n >= min_len])
    tj, tm, pos = tj[keep], tm[keep], pos[keep]
    ids, n = np.unique(tj, return_counts=True)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)[(tj[1:] == tj[:-1]) & (np.diff(tm) == 1)]
    mid, a, _ = second_differences(tj, tm, pos)
    jumps = a > jump_mm
    jumpy_tracks = np.unique(tj[mid[jumps]])
    long = ids[n >= 50]
    out = {
        "store": store.name[:14],
        "tracks": len(ids),
        "points": len(tj),
        "median_len": float(np.median(n)),
        "tracks_ge50": len(long),
        "step_p50": float(np.median(step)),
        "step_p99": float(np.percentile(step, 99)),
        "d2_p50": float(np.median(a)),
        "d2_p90": float(np.percentile(a, 90)),
        "d2_p99": float(np.percentile(a, 99)),
        "d2_p999": float(np.percentile(a, 99.9)),
        "jumps": int(jumps.sum()),
        "jumps_per_1000pts": 1000 * jumps.sum() / max(len(a), 1),
        "jumpy_tracks": len(jumpy_tracks),
        "jumpy_share_of_points": float(np.isin(tj, jumpy_tracks).mean()),
        "points_in_clean_tracks_ge50": int(np.isin(tj, np.setdiff1d(long, jumpy_tracks)).sum()),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stores", nargs="+", type=Path)
    ap.add_argument("--jump-mm", type=float, default=10.0, help="second difference counted as a jump [mm]")
    ap.add_argument("--min-len", type=int, default=10, help="tracks shorter than this are left out")
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--last", type=int, default=None)
    args = ap.parse_args()
    rows = [report(p, args.jump_mm, args.min_len, args.first, args.last) for p in args.stores]
    keys = list(rows[0])
    w = max(len(k) for k in keys)
    print(f"tracks >= {args.min_len} points; jump = second difference > {args.jump_mm} mm")
    for k in keys:
        print(f"{k:{w}s} " + " ".join(f"{r[k]:>14.3f}" if isinstance(r[k], float) else f"{r[k]!s:>14s}"
                                       for r in rows))


if __name__ == "__main__":
    main()
