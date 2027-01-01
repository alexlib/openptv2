"""Compact temporal features on Stage 18 gap candidates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.storage import RunStore

from .link_ledger import BLOCKS
from .shared_peak import frame, supports
from .shared_trial import prepare_gaps
from .skip_track import intersect
from .stream_stereo import exclusive


def features(table):
    area = table[:, 3]
    return np.column_stack([area, table[:, 6] / area, table[:, 6]])


def history(node, c, adj, owners, records):
    values = []
    for direction in adj:
        current = node
        for _ in range(4):
            current = direction.get(current)
            if current is None:
                break
            t, i = current
            j = owners[t][i, c]
            if j >= 0:
                values.append(records[t][c][j])
    return np.median(values, axis=0) if len(values) >= 2 else None


def agreement(obs, owner, second):
    return abs(np.log(obs / owner)) - abs(np.log(obs / (owner + second)))


def run(root, seq, first, folder, omit, n=None):
    ends = {}
    v, g, o, uv, cs, cp, r, allcs, data, busy, batch = prepare_gaps(
        root, seq, first, folder, omit, n, gap_ends=ends
    )
    store = RunStore(
        root.parent / folder / (f"{seq}_all.zarr" if seq else "stream.zarr"), mode="r"
    )
    records = [
        [
            features(np.asarray(store.root[f"targets/cam_{c}/frame_{first + h:06d}"]))
            for c in range(4)
            if c != omit
        ]
        for h in range(len(v))
    ]
    if seq:
        for t, rec in enumerate(records):
            for k, c in enumerate(j for j in range(4) if j != omit):
                rec[k] = np.column_stack(
                    [rec[k], np.load(root / f"{seq}_{first + t}_{c}.npy")]
                )
    nxt = {(t, i): (u, j) for t, i, u, j in g}
    adj = (nxt, {b: a for a, b in nxt.items()})
    for h, items in enumerate(batch):
        if not items:
            continue
        refs, p = zip(*items, strict=True)
        pack = frame(np.array(p), v[h], o[h], busy[h], uv[h], cs, cp, r)
        if pack is None:
            continue
        rows, owner, common, ind, models, direction = pack
        hit = np.zeros(len(rows), int)
        if omit >= 0:
            held = data[h][omit]
            free = np.ones(len(held), bool)
            cam = allcs[omit]
            free[exclusive(project_pixels(v[h], cam, cp), held, 1.5)[:, 1]] = False
            hit[
                exclusive(project_pixels(models["ray"], cam, cp), held[free], 1.5)[:, 0]
            ] = 1
        for k in range(len(rows)):
            ratios = []
            votes = []
            raw = []
            balance = []
            flux = []
            pair = []
            for c in np.flatnonzero(common[k]):
                i = owner[k, c]
                j = o[h][i, c]
                obs = records[h][c][j]
                ref = history((h, i), c, adj, o, records)
                if ref is not None:
                    ratios.append(obs / ref)
                    raw.append(obs)
                    if seq:
                        start = refs[rows[k]]
                        flank = []
                        for node, links in [(start, adj[1]), (ends[start], adj[0])]:
                            for _ in range(4):
                                if node is None:
                                    break
                                t, b = node
                                idx = o[t][b, c]
                                if idx >= 0:
                                    flank.append(records[t][c][idx, -1])
                                node = links.get(node)
                        flux.append(obs[-1] / ref[-1])
                        if len(flank) >= 2:
                            extra = np.median(flank)
                            pair.append(extra)
                            balance.append(agreement(obs[-1], ref[-1], extra))
                if ind[k, c]:
                    other = o[h][i].copy()
                    other[c] = -1
                    est = project_pixels(
                        intersect(other[None], uv[h], cs, cp), cs[c], cp
                    )
                    proj = project_pixels(models["ray"][k : k + 1], cs[c], cp)
                    votes.append(supports(proj, est, uv[h][c][j])[0])
            row = dict(
                seq=seq,
                first=first,
                omit=omit,
                hit=int(hit[k]),
                vote=int(any(votes)),
                available=len(ratios),
            )
            if flux:
                row["flux"] = max(flux)
            if balance:
                row.update(balance=max(balance), expected=max(pair))
            if ratios:
                for key, val in zip(
                    [
                        "area",
                        "contrast",
                        "brightness",
                        "raw_area",
                        "raw_contrast",
                        "raw_brightness",
                    ],
                    np.r_[np.max(ratios, 0)[:3], np.max(raw, 0)[:3]],
                    strict=True,
                ):
                    row[key] = val
            yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for args in (
        [
            (s, t, f, c)
            for c in range(4)
            for t, f in [(1, "band46"), (53, "stereo46")]
            for s in (6, 7)
        ]
        + [(0, t, f, -1) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", -1, n) for t, n in [(52, 7), (72, 5), (91, 9)]]
    ):
        rows.extend(run(root, *args))
        print(args, len(rows), flush=True)
        pd.DataFrame(rows).to_csv(root / "candidates.csv", index=False)
