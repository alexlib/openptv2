"""Shadow comparison of pre-assignment rules on frozen Stage 21 proposals."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .anchorless import add, paths
from .comparison import truth
from .predict_retry import measure_gap
from .stream_stereo import exclusive


def rivals(start, ids, winners):
    # Windows that agree on the entire target tuple at a shared time are compatible.
    used = {}
    for i in np.flatnonzero(winners):
        for k, row in enumerate(ids[i]):
            node = tuple(row)
            for c, j in enumerate(row):
                if j >= 0:
                    key = start[i] + k, c, j
                    used[key] = node if used.get(key, node) == node else None
    lose = np.zeros(len(ids), bool)
    for i in np.flatnonzero(~winners):
        for k, row in enumerate(ids[i]):
            node = tuple(row)
            if any(
                used.get((start[i] + k, c, j), node) != node
                for c, j in enumerate(row)
                if j >= 0
            ):
                lose[i] = True
                break
    return lose


def filter_pool(d, mode):
    ids = d["ids"]
    if mode == "base":
        return np.ones(len(ids), bool)
    unused = (ids < 0).all(1)
    hit = d["strong"].copy()
    if mode not in ("strong", "absence_strong"):
        hit |= d["faint"]
    vote = (unused & (hit.sum(1) >= 3) & hit[:, 0] & hit[:, -1]).any(1)
    fixed = unused.sum(1) == ids.shape[-1] - 2
    empty = fixed & ~hit.any((1, 2)) & ~(unused & ~d["interior"].all(1)).any(1)
    if mode in ("absence", "absence_strong"):
        return ~empty
    conflict = rivals(d["start"], ids, vote)
    return ~(conflict & (empty if mode == "cautious" else fixed))


def nodes(chains):
    return {(t, ids) for chain in chains for t, ids, _ in chain}


def held(rows, lookup, free):
    hits = shift = 0
    bytime = [[] for _ in free]
    for t, ids in sorted(rows):
        bytime[t].append(lookup[t, ids])
    for p, v in zip(bytime, free, strict=True):
        if p:
            hits += len(exclusive(np.asarray(p), v, 1.5))
            shift += len(exclusive(np.asarray(p) + [8, 0], v, 1.5))
    return hits, shift


def protect(pool, keep, old):
    for i in np.flatnonzero(~keep):
        t, ids, _ = pool[i]
        if any((t + k, tuple(row)) in old for k, row in enumerate(ids)):
            keep[i] = True
    return keep


def edges(chains):
    return {
        (t, a, b) for chain in chains for (t, a, _), (_, b, _) in zip(chain, chain[1:])
    }


def run(
    path,
    gt,
    modes=(
        "base",
        "strong",
        "combined",
        "cautious",
        "absence",
        "protected",
        "protected_strong",
    ),
):
    s, first, omit = map(int, path.stem.split("_"))
    with np.load(path) as data:
        d = dict(data)
    pool = list(zip(d["start"], d["ids"], d["pos"], strict=True))
    if s and omit >= 0:
        lookup = {
            (t + k, tuple(row)): px[k]
            for (t, ids, _), px in zip(pool, d["px"], strict=True)
            for k, row in enumerate(ids)
        }
        free = [d[f"held{i}"] for i in range(d["n"])]
    elif not s:
        x = [d[f"x{i}"] for i in range(d["n"])]
        g = list(map(tuple, d["g"]))
    assert modes[0] == "base"
    old = set()
    for mode in modes:
        start = perf_counter()
        keep = (
            protect(pool, filter_pool(d, mode.replace("protected", "absence")), old)
            if mode.startswith("protected")
            else filter_pool(d, mode)
        )
        ms = 1000 * (perf_counter() - start)
        chains = list(paths([p for p, k in zip(pool, keep, strict=True) if k], 0))
        assembly_ms = 1000 * (perf_counter() - start) - ms
        now = nodes(chains)
        if mode == "base":
            old = now
            original = edges(chains)
        if mode.startswith("protected"):
            assert original <= edges(chains)
        row = dict(
            seq=s,
            first=first,
            omit=omit,
            mode=mode,
            windows=len(pool),
            discard=int((~keep).sum()),
            points=len(now),
            links=len(now) - len(chains),
            plus=len(now - old),
            minus=len(old - now),
            evidence_ms=float(d["ms"]),
            filter_ms=ms,
            assembly_ms=assembly_ms,
        )
        if s and omit >= 0:
            hits, control = held(now, lookup, free)
            new, shift = held(now - old, lookup, free)
            lost, _ = held(old - now, lookup, free)
            row.update(
                hits=hits,
                control=control,
                new_hits=new,
                new_shift=shift,
                lost_hits=lost,
            )
        elif not s:
            good, (sw, miss) = measure_gap(gt, *add(x, g, chains), first)
            if mode == "base":
                ref = good
            row.update(
                correct=len(good),
                switch=sw,
                unmatched=miss,
                gain=len(good - ref),
                lost=len(ref - good),
            )
        if mode == "base":
            file = "screen.csv" if s else "tight.csv"
            expected = (
                pd.read_csv(Path(__file__).parent / "anchor_results" / file)
                .query("seq==@s and first==@first and omit==@omit")
                .iloc[0]
            )
            assert (len(now), row["links"]) == (expected.points, expected.links)
            if s and omit >= 0:
                assert hits == expected.hits
            elif not s:
                assert len(good) == expected.correct
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1])
    gt = truth()
    pattern = sys.argv[2] + "_*.npz" if len(sys.argv) > 2 else "*.npz"
    for p in sorted(root.glob(pattern)):
        rows = list(run(p, gt))
        print(p, flush=True)
        pd.DataFrame(rows).to_csv(p.with_suffix(".csv"), index=False)
