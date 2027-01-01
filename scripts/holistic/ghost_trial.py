"""Paired bridge tests with test_STB identities and camera-blind jet anchors."""

import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .ghost_compete import allocate, consistent
from .metrics import _match
from .skip_audit import bridges, votes
from .skip_track import fill, refine, track
from .stream_replay import segments
from .stream_stereo import exclusive

METHODS = dict(greedy=votes, reserve=partial(allocate, joint=False), joint=allocate)


def methods(cs, cp):
    return dict(
        **METHODS, checked=partial(allocate, check=partial(consistent, cs=cs, cp=cp))
    )


def targets(s, t):
    return [
        np.asarray(s.root[f"targets/cam_{c}/frame_{t:06d}"])[:, 1:3] for c in range(4)
    ]


def synthetic(root):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    gt = truth()
    data = pd.read_csv(root / "genealogy.csv").query("mode=='stream'")
    s = RunStore(root.parent / "stereo_stb/stream.zarr", mode="r")
    frames = range(78, 91)
    uv = [targets(s, t) for t in frames]
    pos, ids = zip(*(s.read_correspondences(t) for t in frames))
    results = []
    for name, fn in methods(cs, cp).items():
        for weight, selective in [(0.0, False), (0.5, False), (0.5, True)]:
            x = list(pos)
            start = perf_counter()
            links, seen = track(x, uv, cs, cp, 0.4, fn, weight, selective)
            elapsed = perf_counter() - start
            labels = []
            borrowed = {}
            for t, p in enumerate(x):
                select = gt["frame"] == 79 + t
                k = _match(p, gt["pos_mm"][select], 0.03)
                labels.append(np.where(k >= 0, gt["particle_id"][select][k], -1))
                if t % 2:
                    rows = data.loc[data.frame == 78 + t, "row"].values
                    for c in range(4):
                        owners = {ids[t][r, c]: r for r in rows if ids[t][r, c] >= 0}
                        for i, j in enumerate(seen[t][:, c]):
                            if j in owners:
                                borrowed.setdefault((t, i), set()).add((t, owners[j]))
            good = set()
            rescued = set()
            switches = missing = 0
            for g in segments(links):
                for a, b in zip(g, g[1:]):
                    i, j = [labels[t][k] for t, k in (a, b)]
                    if min(i, j) < 0:
                        missing += 1
                    elif i != j:
                        switches += 1
                    else:
                        good.add((a[0], i))
                        for key in (a, b):
                            rescued.update(borrowed.get(key, ()))
            if name == "greedy" and not weight:
                base = good
            results.append(
                dict(
                    method=name,
                    weight=weight,
                    selective=selective,
                    correct=len(good),
                    switches=switches,
                    unmatched=missing,
                    gained=len(good - base),
                    lost=len(base - good),
                    ghost_sources=len(rescued),
                    seconds=elapsed,
                )
            )
            print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(root / "synthetic.csv", index=False)
    print("eligible ghosts", sum(data.frame % 2 == 1))


def jet(root):
    out = []
    for seq in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
        path = root.parent / "band46"
        s = RunStore(path / f"{seq}_all.zarr", mode="r")
        uv = [targets(s, t) for t in range(1, 47)]
        for omit in range(4):
            blind = RunStore(path / f"blind{seq}_{omit}.zarr", mode="r")
            x = [blind.read_correspondences(t)[0] for t in range(1, 47)]
            cams = [c for c in range(4) if c != omit]
            for t, pairs in enumerate(bridges(x, 1.3)):
                if not pairs:
                    continue
                a, b = np.array(pairs).T
                mid = (x[t - 1][a] + x[t + 1][b]) / 2
                for name, fn in methods([cs[c] for c in cams], cp).items():
                    xyz, ids, rows = fill(
                        mid, [uv[t][c] for c in cams], [cs[c] for c in cams], cp, fn
                    )
                    for weight, selective in [(0.0, False), (0.5, False), (0.5, True)]:
                        pred = project_pixels(
                            refine(
                                xyz,
                                mid[rows],
                                ids,
                                [uv[t][c] for c in cams],
                                [cs[c] for c in cams],
                                cp,
                                weight,
                                selective,
                            ),
                            cs[omit],
                            cp,
                        )

                        def support(shift):
                            return set(
                                rows[
                                    exclusive(pred + [shift, 0], uv[t][omit], 1.5)[:, 0]
                                ]
                            )

                        hits = support(0)
                        control = support(8)
                        kept = set(rows)
                        if name == "greedy" and not weight:
                            base = kept
                            original = hits
                        added = kept - base
                        out.append(
                            dict(
                                seq=seq,
                                omit=omit,
                                frame=t + 1,
                                method=name,
                                weight=weight,
                                selective=selective,
                                kept=len(kept),
                                supported=len(hits),
                                added=len(added),
                                added_hit=len(added & hits),
                                added_control=len(added & control),
                                lost=len(base - kept),
                                lost_hit=len(original - hits),
                            )
                        )
            print(seq, omit, flush=True)
            pd.DataFrame(out).to_csv(root / "jet.csv", index=False)
    print(
        pd.DataFrame(out)
        .groupby(["seq", "method", "weight", "selective"])
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    synthetic(root)
    jet(root)
