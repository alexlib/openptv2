"""Build with two cameras only. Record blind evidence for each of the other two."""

import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters

from .anchorless import paths, screen, windows
from .comparison import CASE
from .stream_peaks import Raster, points
from .stream_stereo import exclusive


def detect(root, seq, first, n, *, jet_floor=55):
    src = (
        root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        if seq
        else CASE
    )
    cp, _, cs, _ = load_parameters(
        src / ("parameters_Run1.yaml" if seq else "parameters_band.yaml")
    )
    w, h = (2304, 1720) if seq else (1024, 1024)
    detector = Raster(
        root.parent / "loc_all/peaks.so", w, h, 0, 7, capacity=100000, wide=bool(seq)
    )
    uv = []
    weak = []
    for t in range(first, first + n):
        uv.append([])
        weak.append([])
        for c in range(4):
            path = src / (
                f"img/cam{c}/{t:08d}.tif" if seq else f"img/cam{c + 1}/img{t:05d}.tif"
            )
            with Image.open(path) as im:
                detector.push(np.asarray(im))
            rec, lost = detector.finish()
            if lost:
                raise RuntimeError("peak buffer exhausted")
            floor, delta = (jet_floor, 15) if seq else (50, 20)
            strong = (rec["peak"] >= floor) & (
                rec["peak"].astype(int) - rec["bg"] >= delta
            )
            p = points(rec, bool(seq))
            uv[-1].append(p[strong])
            weak[-1].append(p[~strong])
    return cp, cs, uv, weak


def build(uv, cs, cp, pair, jet):
    targets = [[frame[c] for c in pair] for frame in uv]
    cams = [cs[c] for c in pair]
    x = [np.empty((0, 3))] * len(uv)
    ids = [np.empty((0, 2), int)] * len(uv)
    raw = list(windows(x, targets, ids, cams, cp, 1.3 if jet else 0.4, prune=True))
    bounds = (-25, 30, 0.45) if jet else (-24.61, 24.61, 0.2)
    return list(paths(screen(raw, targets, cams, cp, *bounds), 0))


def votes(t, track, hit, n):
    count = np.bincount(track[hit], minlength=n)
    first = np.full(n, t.max(initial=0) + 1)
    last = np.full(n, -1)
    np.minimum.at(first, track[hit], t[hit])
    np.maximum.at(last, track[hit], t[hit])
    return (count >= 3) & (last - first >= 4)


def evidence(chains, uv, weak, cam, cp, c, jet):
    xyz = np.array([p for chain in chains for _, _, p in chain])
    t = np.array([k for chain in chains for k, _, _ in chain])
    track = np.repeat(np.arange(len(chains)), list(map(len, chains)))
    px = project_pixels(xyz, cam, cp)
    inside = ((px >= 11) & (px < ([2293, 1709] if jet else [1013, 1013]))).all(1)
    out = dict(
        inside=np.bincount(track[inside], minlength=len(chains)) == np.bincount(track)
    )
    for key, offset in [("real", 0), ("shift", 8)]:
        strong = np.zeros(len(t), bool)
        extra = strong.copy()
        for k, frame in enumerate(uv):
            rows = np.flatnonzero(t == k)
            p = px[rows] + [offset, 0]
            strong[rows[exclusive(p, frame[c], 1.5)[:, 0]]] = True
            free = ~strong[rows]
            extra[rows[free][exclusive(p[free], weak[k][c], 1.5)[:, 0]]] = True
        out[key] = votes(t, track, strong | extra, len(chains))
        if not offset:
            out["strong"] = votes(t, track, strong, len(chains))
            out["any_hit"] = (
                np.bincount(track[strong | extra], minlength=len(chains)) > 0
            )
    return pd.DataFrame(out)


def run(root, seq, first, n):
    cp, cs, uv, weak = detect(root, seq, first, n)
    print(
        "detected",
        seq,
        first,
        [[len(p) for p in u] for u in (uv[0], weak[0])],
        flush=True,
    )
    for a, b in combinations(range(4), 2):
        start = perf_counter()
        chains = build(uv, cs, cp, (a, b), bool(seq))
        ms = 1000 * (perf_counter() - start)
        print(seq, first, a, b, len(chains), ms, flush=True)
        if not chains:
            continue
        others = sorted(set(range(4)) - {a, b})
        ev = [evidence(chains, uv, weak, cs[c], cp, c, bool(seq)) for c in others]
        for i, c in enumerate(others):
            df = ev[i].join(ev[1 - i].add_prefix("test_"))
            df = df.assign(
                seq=seq,
                first=first,
                a=a,
                b=b,
                confirm=c,
                validate=others[1 - i],
                length=list(map(len, chains)),
                ms=ms,
            )
            df.to_csv(root / f"roles_{seq}_{first}_{a}{b}_{c}.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for first in (1, 53):
        run(root, int(sys.argv[2]), first, 45)
