"""Independent check of the links of one rig with the tracks of the other rig.

Where both rigs see a bubble, each rig has its own copy of it (a few mm apart). Take a link of rig A, from frame t
to t+1. If A's point at t has a partner in rig B (B's nearest point within --near mm) and B's track goes on to
t+1, A's point at t+1 must be near B's point at t+1 too: the link "agrees". If it is far, the link "disagrees"
(farther than --far: one of the two rigs switched bubbles, a "switch"; between --near and --far it is mostly the
two rigs' copies drifting apart). Against a fixed rig B, fewer disagreeing links means fewer wrong links
in A; more agreeing links means more correct links kept.

    uv run python bench/cross_rig_links.py --b B_STORE A_STORE [A_STORE ...] [--first F --last L] [--near 6] [--lag 1]

With --lag L the step is t -> t+L on the same track instead of t -> t+1: a wrong join across a gap (points
filled in between) shows up as a switch at the lags that span it.

Both stores must be in the same world (the 8-camera calibration puts both rigs in one).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from track_quality import load, unit_scale


def by_frame(tm):
    order = np.argsort(tm, kind="stable")
    frames, start = np.unique(tm[order], return_index=True)
    stop = np.append(start[1:], len(order))
    return {int(f): order[a:b] for f, a, b in zip(frames, start, stop)}


def check(a_store: Path, b, near: float, far: float, first, last, lag: int = 1) -> dict:
    tjb, tmb, pb, fb, trees, nxt_b = b
    tja, tma, pa = load(a_store, first=first, last=last)
    pa = pa * unit_scale(pa)
    # partner in B of every A point
    partner = np.full(len(tja), -1)
    for f, idx in by_frame(tma).items():
        if f not in trees:
            continue
        d, j = trees[f].query(pa[idx], distance_upper_bound=near)
        ok = np.isfinite(d)
        partner[idx[ok]] = fb[f][j[ok]]
    link = np.flatnonzero((tja[lag:] == tja[:-lag]) & (tma[lag:] - tma[:-lag] == lag))  # A link i -> i+lag
    p = partner[link]
    has = p >= 0
    p_next = np.where(has, p, -1)
    for _ in range(lag):  # B's point lag frames later on the same track, or -1
        p_next = np.where(p_next >= 0, nxt_b[np.maximum(p_next, 0)], -1)
    testable = has & (p_next >= 0)
    i = link[testable]
    dist = np.linalg.norm(pa[i + lag] - pb[p_next[testable]], axis=1)
    agree = dist < near
    switch = dist > far
    return {
        "store": a_store.name[:14],
        "links": len(link),
        "testable": int(testable.sum()),
        "agree": int(agree.sum()),
        "disagree": int((~agree).sum()),
        "disagree_per_1000": 1000 * (~agree).sum() / max(testable.sum(), 1),
        "switch": int(switch.sum()),
        "switch_per_1000": 1000 * switch.sum() / max(testable.sum(), 1),
    }


def load_b(store: Path, near: float, first, last):
    tj, tm, p = load(store, first=first, last=last)
    p = p * unit_scale(p)
    nxt = np.full(len(tj), -1)
    same = (tj[1:] == tj[:-1]) & (np.diff(tm) == 1)
    nxt[:-1][same] = np.arange(1, len(tj))[same]
    fb = by_frame(tm)
    trees = {f: cKDTree(p[idx]) for f, idx in fb.items()}
    return tj, tm, p, fb, trees, nxt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a_stores", nargs="+", type=Path)
    ap.add_argument("--b", required=True, type=Path, help="the other rig's store (fixed reference)")
    ap.add_argument("--near", type=float, default=6.0, help="same bubble when closer than this [mm]")
    ap.add_argument("--far", type=float, default=15.0, help="another bubble when farther than this [mm]")
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--lag", type=int, default=1, help="step t -> t+lag on the same track (default 1)")
    args = ap.parse_args()
    b = load_b(args.b, args.near, args.first, args.last)
    rows = [check(s, b, args.near, args.far, args.first, args.last, args.lag) for s in args.a_stores]
    print(f"reference B: {args.b}; same bubble < {args.near} mm, switch > {args.far} mm")
    for k in rows[0]:
        print(f"{k:18s} " + " ".join(f"{r[k]:>12.2f}" if isinstance(r[k], float) else f"{r[k]!s:>12s}"
                                     for r in rows))


if __name__ == "__main__":
    main()
