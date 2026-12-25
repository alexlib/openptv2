"""Paired motion versus light audit at the strict stock budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import benchmark as bench
from .support import path_evidence


def conflicts(left, right):
    """Count differing assignments at common sources and common destinations."""

    def count(reverse):
        def mapping(edges):
            return {
                (e[2:] if reverse else e[:2]): (e[:2] if reverse else e[2:])
                for e in edges
            }

        a, b = mapping(left), mapping(right)
        return sum(a[k] != b[k] for k in a.keys() & b.keys())

    return dict(sources=count(False), targets=count(True))


def recovered(events, ids, base, added):
    """Identify each recovered event and the new links it requires."""
    nxt = {(f, i): (g, j) for f, i, g, j in base | added}
    result = {}
    for event in events:
        t, i, stop, pid, _ = event
        path = set()
        while t < stop and (t, i) in nxt:
            g, j = nxt[t, i]
            if ids[g][j] != pid:
                break
            if g > t + 1:
                path.add((t, i, g, j))
            t, i = g, j
        else:
            if t == stop:
                result[event] = path
    return result


def difference(a, b, other_full):
    """Only rank changes are needed if the whole path occurs in the other list."""
    exclusive = a.keys() - b.keys()
    return dict(
        events=len(exclusive),
        frames=sum(int(k[-1]) for k in exclusive),
        rank_only=sum(a[k] <= other_full for k in exclusive),
    )


def run(root):
    run_dir = root / "syn1/test"
    xyz, edges, pixels = bench.reference.load_reference(run_dir, 101, 400)
    cost = path_evidence(run_dir, pixels)
    truth = dict(np.load(root / "truth/truth.npz"))
    merged, clean = bench.visibility(root, truth)
    for lo in (101, 201, 301):
        hi = lo + 99
        x = {t: xyz[t] for t in range(lo, hi + 1)}
        base = {e for e in edges if lo <= e[0] and e[2] <= hi}
        budget = len(bench.stock(x, base, 0.4, True))
        ranks = [
            bench.rank_joins(x, base, evidence, weight)
            for evidence, weight in ((None, 0), (cost, 5))
        ]
        full = [{row[1:] for row in rows} for rows in ranks]
        accepted = [{row[1:] for row in rows[:budget]} for rows in ranks]
        info = dict(
            start=lo,
            budget=budget,
            full_size=list(map(len, full)),
            common_full=len(full[0] & full[1]),
            common_accepted=len(accepted[0] & accepted[1]),
            full_conflicts=conflicts(*full),
            accepted_conflicts=conflicts(*accepted),
            cutoffs=[float(r[budget - 1][0]) for r in ranks],
        )
        for tol in (0.50, 0.35):
            ids = bench.labels(x, truth, tol)
            events = bench.episodes(ids, merged, clean)
            motion, light = [recovered(events, ids, base, joins) for joins in accepted]
            print(
                json.dumps(
                    dict(
                        info,
                        mm=tol,
                        motion=len(motion),
                        light=len(light),
                        gains=difference(light, motion, full[0]),
                        losses=difference(motion, light, full[1]),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
