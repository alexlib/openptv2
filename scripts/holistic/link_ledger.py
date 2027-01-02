"""Retrospective, identity-indexed diagnostics for every eligible adjacent link."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .comparison import MANIFEST, _world
from .delay_bridge import append_gaps, recover
from .delay_data import WINDOWS
from .delay_trial import prepare
from .metrics import _match
from .predictive import retry
from .stream_replay import segments

BLOCKS = {**WINDOWS, 59: "delay8_stb", 26: "ray9_stb", 0: "ray9test_stb"}


def stage10(root, seq, first, folder, omit=-1, length=None):
    x, links, uv, used, cs, cp, r, allcs, data = prepare(
        root, seq, first, folder, omit, length
    )
    return retry_prepared(seq, x, links, uv, used, cs, cp, r, allcs, data)


def retry_prepared(seq, x, links, uv, used, cs, cp, r, allcs, data):
    gaps, _ = recover(x, links, uv, used, cs, cp, r)
    gaps = retry(gaps, x, links, uv, used, cs, cp, r, 0.4 if seq else 0.05)
    pos, graph = append_gaps(x, links, gaps)
    extra = [[] for _ in x]
    for (t, _, _), _, ids in gaps:
        for k, row in enumerate(ids, t + 1):
            extra[k].append(row)
    owner = [np.vstack([v, *w]) if w else v for v, w in zip(used, extra, strict=True)]
    return pos, graph, uv, owner, cs, cp, r, allcs, data


def counts(df, uv):
    unique = np.zeros(len(df), int)
    any_peak = unique.copy()
    rendered = unique.copy()
    for c, obs in enumerate(uv, 1):
        prefix = f"cam{c}_"
        mask = df[prefix + "rendered"].to_numpy() == 1
        points = df.loc[mask, [prefix + "u", prefix + "v"]].values + 0.5
        rendered += mask
        unique[mask] += _match(points, obs, 1.5) >= 0
        any_peak[mask] += cKDTree(obs).query(points)[0] <= 1.5
    return unique, any_peak, rendered


def classify(kept, raw, anchor, center, views, shared):
    return np.select(
        [kept, raw, anchor & center, shared < 2, views < 2, ~anchor, ~center],
        [
            "correct",
            "short",
            "unlinked",
            "sparse",
            "contested",
            "anchor_missing",
            "center_missing",
        ],
        default="error",
    )


def ledger(pos, links, uv, truth, first):
    labels = []
    present = []
    support = []
    for t, (x, obs) in enumerate(zip(pos, uv, strict=True)):
        df = truth[first + t]
        assert df.track_id.is_unique and np.array_equal(
            df.track_id, truth[first].track_id
        )
        lab = _match(x, _world(df[["x", "y", "z"]].values), 0.03)
        labels.append(lab)
        present.append(np.bincount(lab[lab >= 0], minlength=len(df)) > 0)
        support.append(counts(df, obs))
    v, s, r = np.array(support).transpose(1, 0, 2)
    num = v.shape[1]
    raw = np.zeros((len(pos) - 1, num), bool)
    kept = np.zeros_like(raw)
    for t, i, u, j in links:
        a = labels[t][i]
        if a >= 0 and a == labels[u][j]:
            raw[t, a] = True
    for g in segments(links):
        for (t, i), (u, j) in zip(g, g[1:]):
            a = labels[t][i]
            if a >= 0 and a == labels[u][j]:
                kept[t, a] = True
    rows = []
    for t in range(len(pos) - 1):
        a = t + t % 2
        b = 2 * t + 1 - a
        views = np.minimum(v[t], v[t + 1])
        shared = np.minimum(s[t], s[t + 1])
        status = classify(kept[t], raw[t], present[a], present[b], views, shared)
        flank = (v[max(0, t - 3) : t] >= 3).any(0) & (v[t + 2 : t + 5] >= 3).any(0)
        temporal = (views >= 2) & flank
        reuse = (shared >= 2) & flank
        rows.append(
            pd.DataFrame(
                dict(
                    first=first,
                    t=t,
                    status=status,
                    anchor=present[a],
                    center=present[b],
                    three=views >= 3,
                    two=views >= 2,
                    temporal=temporal,
                    shared=reuse,
                    near=shared >= 2,
                    rendered=np.minimum(r[t], r[t + 1]) >= 2,
                )
            )
        )
    d = pd.concat(rows)
    assert not (d.status == "error").any()
    return (
        d.groupby(["first", "t", "status", "anchor", "center"])
        .agg(
            n=("two", "size"),
            **{
                k: (k, "sum")
                for k in ["three", "two", "temporal", "shared", "near", "rendered"]
            },
        )
        .reset_index()
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    df = pd.read_csv(MANIFEST)
    frames = {
        k: g.sort_values("track_id") for k, g in df.groupby("runtime_frame_0based")
    }
    out = []
    for first, folder in BLOCKS.items():
        x, links, uv, *_ = stage10(root, 0, first, folder)
        out.append(ledger(x, links, uv, frames, first))
        table = pd.concat(out)
        print(first, table.groupby("status").n.sum(), flush=True)
        table.to_csv(root / "ledger.csv", index=False)
    assert (
        table.n.sum() == 900000
        and table.loc[table.status == "correct", "n"].sum() == 784337
    )
