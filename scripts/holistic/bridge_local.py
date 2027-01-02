"""Natural-gap comparisons. Reserve observations before matching compact targets."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .bridge27 import chains, detect, propose, repair
from .bridge_compare import compare
from .bridge_guard import motion, paths
from .jet_check import lpt
from .motion_stereo import project
from .stream_stereo import exclusive


def prepare(gs, cp, cs, targets, first):
    a = np.vstack(gs)
    index = np.argsort(a[:, 1], kind="stable")
    cuts = np.searchsorted(a[index, 1], np.arange(first + 1, first + len(targets)))
    residual = np.full((len(a), len(cs), 2), np.nan)
    free = {}
    for t, ix in enumerate(np.split(index, cuts)):
        px = project(a[ix, 2:], cs, cp)
        free[first + t] = []
        for c, data in enumerate(targets[t]):
            i, j = exclusive(px[:, c], data, 1.5).T
            residual[ix[i], c] = data[j] - px[i, c]
            mask = np.ones(len(data), bool)
            mask[j] = False
            free[first + t].append(data[mask])
    return np.split(residual, np.cumsum(list(map(len, gs)))[:-1]), free


def accept(gs, pairs, cp, cs, residual, free, local, radius):
    if not pairs:
        return []
    # Stable conflict order independent of forward or backward traversal.
    pairs = sorted(pairs, key=lambda p: tuple(sorted((p[0], p[1]))))
    rows = paths(gs, pairs)
    mask = np.ones(len(rows), bool)
    mask[0] = mask[-1] = False
    cuts = np.flatnonzero(np.diff(rows[:, 0]))
    mask[cuts] = mask[cuts + 1] = False
    rows = rows[mask]
    k = rows[:, 0].astype(int)
    px = project(rows[:, 3:], cs, cp)
    if local:
        r = np.array(
            [np.vstack([residual[i][-5:], residual[j][:5]]) for i, j, _ in pairs]
        )
        good = np.isfinite(r[:, :, :, 0]).sum(1) >= 4
        px += np.nanmedian(np.where(good[:, None, :, None], r, 0.0), axis=1)[k]
    votes = np.zeros(len(rows), int)
    for t in np.unique(rows[:, 2]).astype(int):
        ix = np.flatnonzero(rows[:, 2] == t)
        for c, data in enumerate(free[t]):
            i, _ = exclusive(px[ix, c], data, radius).T
            votes[ix[i]] += 1
    accepted = np.ones(len(pairs), bool)
    accepted[k[votes < 2]] = False
    return [(i, j) for (i, j, _), ok in zip(pairs, accepted) if ok]


def trial(root, s, floor, targets, cp, cs, ref):
    src = root.parent / ("fast25" if floor == 55 else "audit26")
    gs = chains(np.load(src / f"tracks_{s}_53_-1{'' if floor == 55 else '_90'}.npy"))
    start = perf_counter()
    candidates = propose(gs, 0.15)
    scores = motion(gs, candidates)
    elapsed = perf_counter() - start
    rev = [g[::-1] * [1, -1, 1, 1, 1] for g in gs]
    reverse = propose(rev, 0.15)
    backwards = {(j, i): (e, z) for (i, j, e), z in zip(reverse, motion(rev, reverse))}
    assert len(backwards) == len(candidates)
    results = []
    for mode, data in targets.items():
        start = perf_counter()
        residual, free = prepare(gs, cp, cs, data, 53)
        prep = perf_counter() - start
        for rule in ("fixed", "fit"):

            def gate(e, z):
                return e <= 0.25 if rule == "fixed" else z <= 0.075

            pairs = [p for p, z in zip(candidates, scores) if gate(p[2], z)]
            assert {(i, j) for i, j, _ in pairs} == {
                key for key, v in backwards.items() if gate(*v)
            }
            for radius in (0.75, 1.5):
                for local in (False, True):
                    start = perf_counter()
                    keep = accept(gs, pairs, cp, cs, residual, free, local, radius)
                    ms = 1000 * (elapsed + prep + perf_counter() - start)
                    other = accept(
                        rev,
                        [(j, i, e) for i, j, e in pairs],
                        cp,
                        cs,
                        [r[::-1] for r in residual],
                        {-t: v for t, v in free.items()},
                        local,
                        radius,
                    )
                    assert set(keep) == {(j, i) for i, j in other}
                    repaired = repair(gs, keep)
                    a = np.vstack(repaired)
                    measured = sum(
                        ((g[1:, 5] + g[:-1, 5]) == 0).sum()
                        for g in repaired
                        if (g[:, 5] == 0).sum() >= 20
                    )
                    n, both, same, full, conflict = compare(a, ref)
                    results.append(
                        dict(
                            seq=s,
                            floor=floor,
                            mode=mode,
                            rule=rule,
                            radius=radius,
                            local=local,
                            bridges=n,
                            long_measured=measured,
                            both=both,
                            same=same,
                            full=full,
                            conflict=conflict,
                            ms=ms,
                        )
                    )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for s in (6, 7):
        a = lpt(root.parent / f"audit26/lpt{s}", 44)
        a[:, 1] += 52
        ref = np.vstack(chains(a))
        for floor in (90, 55):
            cp, cs, u, w = detect(root, s, 53, 45, jet_floor=floor)
            pooled = [[np.vstack([a, b]) for a, b in zip(v, z)] for v, z in zip(u, w)]
            rows.extend(
                trial(root, s, floor, {"strong": u, "pooled": pooled}, cp, cs, ref)
            )
            pd.DataFrame(rows).to_csv(root / "natural.csv", index=False)
            print(s, floor, flush=True)
