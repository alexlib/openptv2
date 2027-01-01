"""Paired evaluation on one-free-view gap instances after Stage 17."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import MANIFEST, _world
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .motion_stereo import project
from .release import eligible, release
from .shared_peak import frame, probes, supports
from .skip_track import intersect
from .stream_stereo import exclusive
from .tracklet_extension import extend


def prepare_gaps(root, seq, first, folder, omit, n=None, *, gap_ends=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    audit = {}
    owners = []
    z, graph, done, _ = measured(
        y, out, uv, ids, cs, cp, r, edges, 0.025, audit, owners
    )
    v, g, o, kept, removed, _, _ = release(
        z, graph, uv, owners, cs, cp, r, eligible(edges - done, audit), "replace"
    )

    def remap(a):
        t, i = a
        return t, i - sum(h == t and j < i for h, j in removed)

    left = {(remap(a), remap(b)) for a, b in edges - done - kept}
    if gap_ends is not None:
        gap_ends.update(left)
    busy, batch = probes(v, g, left)
    return v, g, o, uv, cs, cp, r, allcs, data, busy, batch


def run(root, gt, seq, first, folder, omit, n=None):
    v, g, o, uv, cs, cp, r, allcs, data, busy, batch = prepare_gaps(
        root, seq, first, folder, omit, n
    )
    if not seq:
        labs = []
        world = []
        for t, pos in enumerate(v):
            df = gt[first + t]
            p = _world(df[["x", "y", "z"]].values)
            world.append(p)
            labs.append(_match(pos, p, 0.03))
    counts = Counter()
    for h, items in enumerate(batch):
        if not items:
            continue
        refs, p = zip(*items, strict=True)
        counts["missing"] += len(p)
        pack = frame(np.array(p), v[h], o[h], busy[h], uv[h], cs, cp, r)
        if pack is None:
            continue
        rows, owner, common, ind, models, direction = pack
        counts["selected"] += len(rows)
        counts["multi"] += (common.sum(1) > 1).sum()
        counts["independent"] += (common == ind).all(1).sum()
        vote = np.zeros(len(rows), int)
        for c in range(len(cs)):
            ix = np.flatnonzero(ind[:, c])
            if not len(ix):
                continue
            other = o[h][owner[ix, c]].copy()
            peak = uv[h][c][other[:, c]]
            other[:, c] = -1
            est = project_pixels(intersect(other, uv[h], cs, cp), cs[c], cp)
            for sign in [0, -1, 1]:
                pred = project_pixels(
                    models["ray"][ix] + sign * 0.06 * direction[ix], cs[c], cp
                )
                yes = supports(pred, est, peak)
                counts["shift" + str(sign)] += yes.sum()
                if sign == 0:
                    vote[ix] += yes
            counts["tested"] += len(ix)
        counts["voted"] += (vote > 0).sum()
        if not seq:
            ids = np.array([labs[t][i] for t, i in (refs[k] for k in rows)])
            assert (ids >= 0).all()
            truth = world[h][ids]
            df = gt[first + h]
            counts["existing"] += np.isin(ids, labs[h]).sum()
            for c in range(len(cs)):
                ix = np.flatnonzero(common[:, c])
                other = labs[h][owner[ix, c]]
                ok = (other >= 0) & (other != ids[ix])
                counts["claims"] += len(ix)
                prefix = f"cam{c + 1}_"
                rendered = df[prefix + "rendered"].values == 1
                target = ids[ix]
                ok &= rendered[target] & rendered[other]
                pts = df[[prefix + "u", prefix + "v"]].values
                dist = np.linalg.norm(pts[target] - pts[other], axis=1)
                counts["distinct_rendered"] += ok.sum()
                counts["close"] += (ok & (dist <= 2)).sum()
            for name, pos in models.items():
                err = np.linalg.norm(pos - truth, axis=1)
                counts[name + "_good"] += (err <= 0.03).sum()
                counts[name + "_10"] += (err <= 0.01).sum()
                counts[name + "_um"] += 1000 * err.sum()
            # Same free ray, displaced depth. Query the same occupied target.
            for sign in [0, -1, 1]:
                pix = project(models["ray"] + sign * 0.06 * direction, cs, cp)
                support = np.zeros(len(rows), bool)
                for c in range(len(cs)):
                    ix = np.flatnonzero(common[:, c])
                    peaks = uv[h][c][o[h][owner[ix, c], c]]
                    support[ix] |= np.linalg.norm(pix[ix, c] - peaks, axis=1) <= 1
                counts["support" + str(sign)] += support.sum()
        else:
            held = data[h][omit]
            free = np.ones(len(held), bool)
            cam = allcs[omit]
            free[exclusive(project_pixels(v[h], cam, cp), held, 1.5)[:, 1]] = False
            for name, pos in models.items():
                px = project_pixels(pos, cam, cp)
                hits = exclusive(px, held[free], 1.5)
                counts[name + "_hits"] += len(hits)
                counts[name + "_voted_hits"] += (vote[hits[:, 0]] > 0).sum()
                counts[name + "_control"] += len(
                    exclusive(px + [8, 0], held[free], 1.5)
                )
    row = dict(seq=seq, first=first, frames=len(v), omit=omit, **counts)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = {
        k: g.sort_values("track_id")
        for k, g in pd.read_csv(MANIFEST).groupby("runtime_frame_0based")
    }
    rows = []
    for args in (
        [(0, t, f, -1) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", -1, n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [
            (s, t, f, c)
            for c in range(4)
            for t, f in [(1, "band46"), (53, "stereo46")]
            for s in (6, 7)
        ]
    ):
        rows.append(run(root, gt, *args))
        pd.DataFrame(rows).to_csv(root / "shift.csv", index=False)
