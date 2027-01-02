"""Serial direct image-to-track pilot with optional blind scoring."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters

from .anchor_trial import extend_prepared
from .anchorless import add, screen, windows
from .fast_graph import Graph
from .ghost_compete import allocate
from .link_ledger import retry_prepared
from .skip_track import track
from .stream_peaks import Raster, points
from .stream_replay import segments
from .stream_stereo import exclusive, stereo


def frames(src, root, first, n, parallel):
    detectors = [
        Raster(root.parent / "loc_all/peaks.so", 2304, 1720, 0, 7, wide=True)
        for _ in range(4)
    ]

    def read(c, t):
        detector = detectors[c]
        with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
            detector.push(np.asarray(im))
        data, lost = detector.finish()
        if lost:
            raise RuntimeError("detector overflow")
        return data

    if not parallel:
        for t in range(first, first + n):
            yield [read(c, t) for c in range(4)]
        return
    with ThreadPoolExecutor(max_workers=4) as pool:

        def submit(t):
            return [pool.submit(read, c, t) for c in range(4)]

        pending = submit(first)
        for t in range(first, first + n):
            current = [f.result() for f in pending]
            if t + 1 < first + n:
                pending = submit(t + 1)
            yield current


def run(root, s, first, n, omit=-1, parallel=False, *, floor=55, bridge_radius=None):
    src = root.parent / "jet_cal" / ("conventional" if s == 6 else "sequence7")
    start = perf_counter()
    cp, vp, allcs, _ = load_parameters(src / "parameters_Run1.yaml")
    selected = [i for i in range(4) if i != omit]
    cs = [allcs[i] for i in selected]
    uv, weak, held = [], [], []
    x, ids = [None] * n, [None] * n
    stereo_s = 0
    for k, records in enumerate(frames(src, root, first, n, parallel)):
        rec = []
        weak.append([])
        for c, data in enumerate(records):
            strong = (data["peak"] >= floor) & (
                data["peak"].astype(int) - data["bg"] >= 15
            )
            if c == omit:
                held.append(points(data[strong], True))
                rec.append(data[:0])
            else:
                rec.append(data[strong])
                weak[-1].append(points(data[~strong], True))
        uv.append([points(rec[c], True) for c in selected])
        if k % 2 == 0:
            begin = perf_counter()
            v, j = stereo(rec, allcs, cp, vp, True)
            if omit >= 0:
                ok = (j >= 0).sum(1) == 3
                v, j = v[ok], j[ok]
            x[k], ids[k] = v, j[:, selected]
            stereo_s += perf_counter() - begin
    a = perf_counter()
    g, seen = track(x, uv, cs, cp, 1.3, allocate, 0.5, True, symmetric=True)
    for t, j in seen.items():
        ids[t] = j
    v, g, _, owners, *_ = extend_prepared(
        *retry_prepared(s, x, g, uv, ids, cs, cp, 1.3, allcs, None)
    )
    b = perf_counter()
    pixels = []
    pool = screen(
        list(windows(v, uv, owners, cs, cp, 1.3, prune=True)),
        uv,
        cs,
        cp,
        -25,
        30,
        0.45,
        pixels=pixels,
    )
    c = perf_counter()
    if pool:
        graph = Graph(*map(np.asarray, zip(*pool, strict=True)))
    else:
        graph = Graph(
            np.empty(0, int), np.empty((0, 5, len(cs)), int), np.empty((0, 5, 3))
        )
        pixels = [np.empty((0, 5, len(cs), 2))]
    used, base = graph.assemble()
    keep = graph.select(used, pixels[0], uv, weak, True)
    final, runs = graph.assemble(keep)
    assert np.all(final[used])
    w, links = add(v, g, graph.chains(runs))
    end = perf_counter()
    tracks = segments(links)
    out = np.array(
        [(i, t + first, *w[t][j]) for i, ch in enumerate(tracks) for t, j in ch]
    )
    dest = root / f"tracks_{s}_{first}_{omit}.npy"
    if floor != 55:
        dest = root / f"tracks_{s}_{first}_{omit}_{floor}.npy"
    np.save(dest.with_suffix(".parallel.npy") if parallel else dest, out)
    elapsed = perf_counter() - start
    if parallel:
        np.testing.assert_array_equal(np.load(dest), out)
    row = dict(
        seq=s,
        first=first,
        omit=omit,
        n=n,
        seconds=elapsed,
        stereo=stereo_s,
        input=a - start - stereo_s,
        tracking=b - a,
        search=c - b,
        assembly=end - c,
        save=elapsed - (end - start),
        links=len(out) - len(tracks),
        base_added=sum(len(ch) - 1 for ch in base),
        added=sum(len(ch) - 1 for ch in runs),
        extra_points=int(sum(final) - sum(used)),
    )
    if omit >= 0:
        hits = shift = 0
        for t, u in enumerate(held):
            existing = np.vstack([v[t], graph.pos[used & (graph.t == t)]])
            free = np.ones(len(u), bool)
            free[exclusive(project_pixels(existing, allcs[omit], cp), u, 1.5)[:, 1]] = (
                False
            )
            p = graph.pos[final & ~used & (graph.t == t)]
            if len(p):
                px = project_pixels(p, allcs[omit], cp)
                hits += len(exclusive(px, u[free], 1.5))
                shift += len(exclusive(px + [8, 0], u[free], 1.5))
        row.update(hits=hits, shift=shift)
    if bridge_radius is not None:
        from .direct_bridge import save_repair

        path = dest.with_suffix(".parallel.npy") if parallel else dest
        row.update(save_repair(path, out, cp, cs, uv, weak, first, bridge_radius))
        row["total_seconds"] = perf_counter() - start
    print(row, flush=True)
    return row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    if "parallel" in sys.argv:
        for s in (6, 7, 7, 6):
            rows.append(run(root, s, 53, 45, parallel=True))
            pd.DataFrame(rows).to_csv(root / "parallel.csv", index=False)
        sys.exit(0)
    for t, n in [(53, 45), (46, 7)]:
        for s in (6, 7):
            for omit in [-1] if n == 45 else range(-1, 4):
                rows.append(run(root, s, t, n, omit))
                pd.DataFrame(rows).to_csv(root / "direct.csv", index=False)
