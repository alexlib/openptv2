"""Retrospective only. Trace true counterfactual endpoints and their camera peaks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .ghost_trial import targets
from .metrics import _match
from .motion_stereo import project


def feasible(views):
    """Can two particles each receive three distinct-camera targets?"""
    states = {(0, 0)}
    for a, b in views:
        choices = {(0, 0)}
        if a:
            choices.add((1, 0))
        if b:
            choices.add((0, 1))
        if a and b and len(a | b) > 1:
            choices.add((1, 1))
        states = {(i + x, j + y) for i, j in states for x, y in choices}
    return any(i >= 3 and j >= 3 for i, j in states)


def run(root):
    gt = truth()
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    rows = []
    audit = []
    for first, folder in [(78, "stereo_stb"), (13, "sym6_stb"), (39, "flank7_stb")]:
        store = RunStore(root.parent / folder / "stream.zarr", mode="r")
        df = pd.read_csv(root / f"0_{first}.csv")
        tab = {}
        labels = {}
        used = {}
        owner = {}
        trees = {}
        for t in range(0, 13, 2):
            x, ids = store.read_correspondences(t + first)
            m = gt["frame"] == first + t + 1
            p = gt["particle_id"][m]
            tab[t] = pd.DataFrame(gt["pos_mm"][m], index=p)
            k = _match(x, tab[t].values, 0.03)
            labels[t] = np.where(k >= 0, p[k], -1)
            owner[t] = ids
            used[t] = [set(col) for col in ids.T]
            trees[t] = [cKDTree(u) for u in targets(store, t + first)]
        for row in df[df.status == "switch"].itertuples():
            t = row.t
            a, b = labels[t][row.i], labels[t + 2][row.j]
            assert min(a, b) >= 0 and a != b
            flags = []
            for u, p, q, r in [(t + 2, a, b, row.j), (t, b, a, row.i)]:
                if p in labels[u]:
                    flags.append((1, 0, 0))
                    continue
                px = project(tab[u].loc[[p]].values.copy(), cs, cp)[0]
                hits = [
                    (c, j)
                    for c, point in enumerate(px)
                    for d, j in [trees[u][c].query(point)]
                    if d < 1.5
                ]
                other = project(tab[u].loc[[q]].values.copy(), cs, cp)[0]
                paired = 0
                views = []
                local = []
                for c, tree in enumerate(trees[u]):
                    l, h = tree.query_ball_point([px[c], other[c]], 1.5)
                    views.append((set(l), set(h)))
                    blocked = used[u][c] - {owner[u][r, c]}
                    local.append((set(l) - blocked, set(h) - blocked))
                    paired += int(bool(l and h and len(set(l + h)) >= 2))
                audit.append(
                    dict(
                        first=first,
                        partner=sum(owner[u][r, c] == j for c, j in hits),
                        paired=paired,
                        possible=feasible(views),
                        local=feasible(local),
                        free_any=sum(
                            any(
                                j not in used[u][c]
                                for j in tree.query_ball_point(px[c], 1.5)
                            )
                            for c, tree in enumerate(trees[u])
                        ),
                    )
                )
                flags.append(
                    (
                        0,
                        int(len(hits) >= 3),
                        int(sum(j not in used[u][c] for c, j in hits) >= 3),
                    )
                )
            present, visible, free = np.sum(flags, axis=0)
            rows.append(
                dict(
                    first=first,
                    shared=row.shared,
                    present=present,
                    missing_supported=visible,
                    missing_free=free,
                )
            )
    out = (
        pd.DataFrame(rows)
        .groupby(["first", "shared", "present", "missing_supported", "missing_free"])
        .size()
        .reset_index(name="bridges")
    )
    pd.DataFrame(audit).groupby(
        ["first", "partner", "paired", "free_any", "possible", "local"]
    ).size().reset_index(name="endpoints").to_csv(root / "ownership.csv", index=False)
    print(out.to_string(index=False))
    out.to_csv(root / "oracle.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
