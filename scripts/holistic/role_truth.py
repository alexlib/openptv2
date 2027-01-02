"""Synthetic link labels frozen before any camera vote."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .anchor_trial import baseline
from .anchorless import add, paths, screen, windows
from .comparison import truth
from .link_ledger import BLOCKS
from .metrics import _match
from .natural_flux import EXTRA
from .predict_retry import measure_gap
from .role_test import build, detect, evidence


def labels(gt, first, x, chains):
    # Preserve the original ordering of all earlier points in one-to-one matching.
    y, _ = add(x, [], chains)
    labs = []
    for t, v in enumerate(y):
        m = gt["frame"] == first + t + 1
        k = _match(v, gt["pos_mm"][m], 0.03)
        labs.append(np.where(k < 0, -1, gt["particle_id"][m][k])[len(x[t]) :])
    offset = np.zeros(len(y), int)
    rows = []
    for chain in chains:
        a = []
        for t, _, _ in chain:
            a.append(labs[t][offset[t]])
            offset[t] += 1
        u, v = np.array(a[:-1]), np.array(a[1:])
        valid = (u >= 0) & (v >= 0)
        rows.append(
            ((valid & (u == v)).sum(), (valid & (u != v)).sum(), (~valid).sum())
        )
    return pd.DataFrame(rows, columns=["correct", "switch", "unmatched"])


def strict(root, gt, first):
    cp, cs, uv, weak = detect(root, 0, first, 5)
    for a, b in combinations(range(4), 2):
        chains = build(uv, cs, cp, (a, b), False)
        lab = labels(gt, first, [np.empty((0, 3))] * 5, chains)
        others = sorted(set(range(4)) - {a, b})
        ev = [evidence(chains, uv, weak, cs[c], cp, c, False) for c in others]
        for i, c in enumerate(others):
            d = lab.join(ev[i]).join(ev[1 - i].add_prefix("test_"))
            d.assign(
                seq=0,
                first=first,
                a=a,
                b=b,
                confirm=c,
                validate=others[1 - i],
                length=5,
            ).to_csv(root / f"roles_0_{first}_{a}{b}_{c}.csv", index=False)
        print(first, a, b, len(lab), flush=True)


def veto(row):
    return row.fixed & (row.visible == 2) & (row.votes == 0)


def paired(root, gt, first, folder):
    n = EXTRA.get(first, 13)
    cp, cs, uv, weak = detect(root, 0, first, n)
    x, g, data, o, _, _, r, _, _ = baseline(root, 0, first, folder, -1, n)
    for frame, other in zip(uv, data, strict=True):
        for a, b in zip(frame, other, strict=True):
            np.testing.assert_array_equal(a, b)
    chains = list(
        paths(
            screen(list(windows(x, uv, o, cs, cp, r)), uv, cs, cp, -24.61, 24.61, 0.2),
            0,
        )
    )
    row = labels(gt, first, x, chains)
    row["first"] = first
    row["weak_count"] = sum(len(p) for frame in weak for p in frame)
    row["fixed"] = False
    row["votes"] = 0
    row["visible"] = 0
    row["any_hit"] = False
    for pair in combinations(range(4), 2):
        ix = [
            i
            for i, ch in enumerate(chains)
            if all(
                tuple(np.flatnonzero(np.array(ids) >= 0)) == pair for _, ids, _ in ch
            )
        ]
        if not ix:
            continue
        row.loc[ix, "fixed"] = True
        for c in sorted(set(range(4)) - set(pair)):
            ev = evidence([chains[j] for j in ix], uv, weak, cs[c], cp, c, False)
            row.loc[ix, "any_hit"] |= ev.any_hit.to_numpy(bool)
            row.loc[ix, "votes"] += ev.real.to_numpy(int)
            row.loc[ix, "visible"] += ev.inside.to_numpy(int)
    v, h = add(x, g, chains)
    good, stats = measure_gap(gt, v, h, first)
    target = (
        pd.read_csv(Path(__file__).parent / "anchor_results/tight.csv")
        .query("first==@first")
        .iloc[0]
    )
    assert (len(good), *stats) == tuple(target[["correct", "switches", "unknown"]])
    assert row.correct.sum() == target.gain and row.unmatched.sum() == target.miss
    reject = veto(row)
    filtered = [ch for ch, drop in zip(chains, reject, strict=True) if not drop]
    after, counts = measure_gap(gt, *add(x, g, filtered), first)
    safe = [
        ch for ch, drop in zip(chains, reject & ~row.any_hit, strict=True) if not drop
    ]
    safe_good, safe_counts = measure_gap(gt, *add(x, g, safe), first)
    pd.DataFrame(
        [
            dict(
                first=first,
                safe_lost=len(good - safe_good),
                safe_gained=len(safe_good - good),
                safe_switch=safe_counts[0],
                safe_unmatched=safe_counts[1],
                before=len(good),
                correct=len(after),
                lost=len(good - after),
                gain=len(after - good),
                switch=counts[0],
                unmatched=counts[1],
                removed=reject.sum(),
                added_weak_peaks=row.weak_count.iloc[0],
            )
        ]
    ).to_csv(root / f"check_{first}.csv", index=False)
    print(first, len(chains), row.fixed.sum(), row.weak_count.iloc[0], flush=True)
    row.to_csv(root / f"paired_{first}.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    if sys.argv[2] == "strict":
        for first in (13, 39, 78, 0, 26, 59):
            strict(root, gt, first)
    else:
        for first, folder in {**BLOCKS, **dict.fromkeys(EXTRA, "geo14")}.items():
            paired(root, gt, first, folder)
