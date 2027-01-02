"""Paired identity, point loss, and omitted camera tests."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .anchorless import add, paths, screen, windows
from .comparison import truth
from .gap_audit import score
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .mirror_birth import append, births
from .predict_retry import measure_gap
from .release import eligible, release
from .stream_replay import segments
from .stream_stereo import exclusive
from .tracklet_extension import extend


def baseline(root, seq, first, folder, omit, n=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    return extend_prepared(x, links, uv, own, cs, cp, r, allcs, data)


def extend_prepared(x, links, uv, own, cs, cp, r, allcs, data):
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    audit = {}
    owners = []
    z, graph, done, _ = measured(
        y, out, uv, ids, cs, cp, r, edges, 0.025, audit, owners
    )
    options = eligible(edges - done, audit)
    v, g, o, *_ = release(z, graph, uv, owners, cs, cp, r, options, "replace")
    seeds = births(v, g, uv, o, cs, cp, r)
    x, links = append(v, g, seeds)
    own = [list(a) for a in o]
    for _, _, row in seeds:
        for t, (_, ids) in row.items():
            own[t].append(ids)
    own = [np.asarray(a, int).reshape(-1, len(cs)) for a in own]
    return x, links, uv, own, cs, cp, r, allcs, data


def assess(
    row, chains, v, g, w, h, gt, first, seq, omit, data, allcs, cp, r, physics=True
):
    row["two_only"] = sum(
        all(sum(j >= 0 for j in ids) == 2 for _, ids, _ in chain) for chain in chains
    )
    row["slow"] = sum(
        np.linalg.norm(chain[-1][2] - chain[0][2]) < 0.05 * r for chain in chains
    )
    if not seq:
        if physics:
            row.update(score(gt, first, v, w, g, h))
        base, (a, b) = measure_gap(gt, v, g, first)
        test, (c, d) = measure_gap(gt, w, h, first)
        row.update(
            gain=len(test - base), loss=len(base - test), switch=c - a, miss=d - b
        )
    elif omit >= 0:
        which = [[] for _ in w]
        for i, chain in enumerate(chains):
            for t, _, _ in chain:
                which[t].append(i)
        support = np.zeros(len(chains), int)
        shifted = support.copy()
        for t, (old, new) in enumerate(zip(v, w, strict=True)):
            if len(old) == len(new):
                continue
            held = data[t][omit]
            px = project_pixels(new, allcs[omit], cp)
            free = np.ones(len(held), bool)
            free[exclusive(px[: len(old)], held, 1.5)[:, 1]] = False
            for offset, counter in [(0, support), (8, shifted)]:
                ix = exclusive(px[len(old) :] + [offset, 0], held[free], 1.5)[:, 0]
                counter[np.asarray(which[t])[ix]] += 1
        hits, control = int(support.sum()), int(shifted.sum())
        row.update(
            hits=hits,
            control=control,
            three=(support >= 3).sum(),
            zero=(support == 0).sum(),
            shift_three=(shifted >= 3).sum(),
        )


def run(root, gt, seq, first, folder, omit, n=None, *, mode="screen"):
    v, g, uv, o, cs, cp, r, allcs, data = baseline(root, seq, first, folder, omit, n)

    def generate(x, targets, owners):
        pool = list(windows(x, targets, owners, cs, cp, r))
        if mode == "anchor":
            return pool
        bounds = (-25, 30) if seq else (-24.61, 24.61)
        return screen(
            pool, targets, cs, cp, *bounds, limit=0.2 if mode == "tight" else 0.45
        )

    start = perf_counter()
    proposals = generate(v, uv, o)
    ms = 1000 * (perf_counter() - start)
    back = generate(v[::-1], uv[::-1], o[::-1])
    for views in (0, 1, 3) if mode == "anchor" else (0,):
        start = perf_counter()
        chains = list(paths(proposals, views))
        w, h = add(v, g, chains)
        elapsed = ms + 1000 * (perf_counter() - start)

        def keys(chains, reverse):
            return {
                tuple(
                    (len(v) - 1 - t if reverse else t, ids, tuple(p))
                    for t, ids, p in (chain[::-1] if reverse else chain)
                )
                for chain in chains
            }

        assert keys(chains, False) == keys(paths(back, views), True)
        row = dict(
            seq=seq,
            first=first,
            omit=omit,
            views=views,
            count=len(chains),
            points=sum(map(len, chains)),
            links=len(h) - len(g),
            ms=elapsed,
        )
        assess(row, chains, v, g, w, h, gt, first, seq, omit, data, allcs, cp, r)
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["anchor", "screen", "tight"])
    args_cli = parser.parse_args()
    root = args_cli.root.resolve()
    mode = args_cli.mode
    gt = truth()
    rows = []
    for args in (
        [(0, t, f, -1) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", -1, n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [
            (s, t, f, c)
            for c in range(-1, 4)
            for t, f in [(1, "band46"), (53, "stereo46")]
            for s in (6, 7)
        ]
    ):
        if mode == "tight" and args[0]:
            continue
        rows.extend(run(root, gt, *args, mode=mode))
        pd.DataFrame(rows).to_csv(
            root / f"{mode}.csv",
            index=False,
        )
