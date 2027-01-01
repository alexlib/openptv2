"""Check all bridge assignments, coordinates and retained segments in both orders."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .ghost_compete import allocate
from .ghost_trial import targets
from .metrics import _match
from .skip_track import track
from .stream_replay import segments


def catalogue(x, links, seen, step):
    raw = {}
    for (t, i, v, k), (w, h, u, j) in zip(links[::2], links[1::2], strict=True):
        assert (v, k) == (w, h)
        key = (t, i, j) if step == 1 else (len(x) - 1 - u, j, i)
        raw[key] = tuple(seen[v][k]), tuple(x[v][k])
    assert len(raw) * 2 == len(links)
    gs = segments(links)
    keep = set()
    for g in gs:
        for (t, i), (u, j) in zip(g[::2], g[2::2]):
            key = (t, i, j) if step == 1 else (len(x) - 1 - u, j, i)
            keep.add((*key, raw[key][0]))
    return raw, keep, len(gs)


def measure(x, links, gt, first):
    tab = []
    lab = []
    for t, p in enumerate(x):
        sel = gt["frame"] == first + t + 1
        xyz = gt["pos_mm"][sel]
        ids = gt["particle_id"][sel]
        tab.append(pd.DataFrame(xyz, index=ids))
        k = _match(p, xyz, 0.03)
        lab.append(np.where(k >= 0, ids[k], -1))
    good = set()
    jump = miss = 0
    for g in segments(links):
        for (t, i), (u, j) in zip(g, g[1:]):
            a, b = lab[t][i], lab[u][j]
            if min(a, b) < 0:
                miss += 1
            elif a != b:
                jump += 1
            else:
                good.add((t, a))
    delta = []
    estimate = []
    for t in range(1, len(x), 2):
        rows = np.array(
            [
                (i, k, j)
                for (_, i, v, k), (_, _, _, j) in zip(links[::2], links[1::2])
                if v == t
            ]
        )
        i, k, j = rows.T
        ids = lab[t - 1][i]
        m = (ids >= 0) & (ids == lab[t + 1][j])
        p = ids[m]
        delta.append(
            tab[t - 1].loc[p].values
            + tab[t + 1].loc[p].values
            - 2 * tab[t].loc[p].values
        )
        estimate.append(x[t - 1][i[m]] + x[t + 1][j[m]] - 2 * x[t][k[m]])
    a = np.concatenate(delta)
    b = np.concatenate(estimate)
    mag = np.linalg.norm(a, axis=1)
    top = mag >= np.quantile(mag, 0.9)
    return good, dict(
        correct=len(good),
        switch=jump,
        unmatched=miss,
        gain=(a * b).sum() / (a * a).sum(),
        top=(a[top] * b[top]).sum() / (a[top] ** 2).sum(),
    )


def run(root):
    gt = truth()
    out = []
    for seq, first, folder in [
        (0, 78, "stereo_stb"),
        (0, 13, "sym6_stb"),
        (6, 1, "band46"),
        (7, 1, "band46"),
        (6, 53, "stereo46"),
        (7, 53, "stereo46"),
    ]:
        cfg = (
            CASE / "parameters_band.yaml"
            if not seq
            else root.parent
            / "jet_cal"
            / ("conventional" if seq == 6 else "sequence7")
            / "parameters_Run1.yaml"
        )
        cp, _, cs, _ = load_parameters(cfg)
        s = RunStore(
            root.parent / folder / (f"{seq}_all.zarr" if seq else "stream.zarr"),
            mode="r",
        )
        frames = range(first, first + (45 if seq else 13))
        uv = [targets(s, t) for t in frames]
        pos = [
            s.read_correspondences(t)[0] if (t - first) % 2 == 0 else None
            for t in frames
        ]
        for symmetric in (False, True):
            row = dict(seq=seq, first=first, symmetric=symmetric)
            for step in (1, -1):
                x = pos[::step]
                start = perf_counter()
                links, seen = track(
                    x,
                    uv[::step],
                    cs,
                    cp,
                    1.3 if seq else 0.4,
                    allocate,
                    0.5,
                    True,
                    symmetric=symmetric,
                )
                elapsed = perf_counter() - start
                raw, keep, n = catalogue(x, links, seen, step)
                if step == 1:
                    fwd, original = raw, keep
                    if not symmetric:
                        base = keep
                    row.update(
                        seconds=elapsed,
                        bridges=len(keep),
                        segments=n,
                        added=len(keep - base),
                        removed=len(base - keep),
                    )
                    if not seq:
                        good, stats = measure(x, links, gt, first)
                        if not symmetric:
                            ref = good
                        row.update(
                            **stats, gained=len(good - ref), lost=len(ref - good)
                        )
                else:
                    row.update(
                        reversal=len(original ^ keep),
                        raw_changes=sum(
                            fwd.get(k) != raw.get(k) for k in fwd.keys() | raw.keys()
                        ),
                    )
                    if symmetric:
                        assert raw == fwd and keep == original
            out.append(row)
            print(row, flush=True)
            pd.DataFrame(out).to_csv(root / "symmetry.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
