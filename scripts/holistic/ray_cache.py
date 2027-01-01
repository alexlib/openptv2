"""Collect nine-frame ray observations for fixed Stage 8 joins."""

import sys
from pathlib import Path

import numpy as np

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .delay_bridge import recover
from .delay_data import WINDOWS
from .ghost_compete import allocate
from .ghost_trial import targets
from .metrics import _match
from .motion_stereo import project
from .skip_track import track
from .stream_stereo import exclusive


def config(root, seq):
    cfg = (
        CASE / "parameters_band.yaml"
        if not seq
        else root.parent
        / "jet_cal"
        / ("conventional" if seq == 6 else "sequence7")
        / "parameters_Run1.yaml"
    )
    cp, _, cs, _ = load_parameters(cfg)
    return cs, cp


def collect(root, seq, first, folder, omit, gt):
    cs, cp = config(root, seq)
    full = RunStore(
        root.parent / folder / (f"{seq}_all.zarr" if seq else "stream.zarr"), mode="r"
    )
    store = (
        full
        if omit < 0
        else RunStore(
            root.parent
            / ("promotion46" if first == 53 else folder)
            / f"blind{seq}_{omit}.zarr",
            mode="r",
        )
    )
    n = 45 if seq else 13
    cams = [i for i in range(4) if i != omit]
    cal = [cs[i] for i in cams]
    data = [targets(full, t + first) for t in range(n)]
    uv = [[v[i] for i in cams] for v in data]
    if omit >= 0:
        for t in range(n):
            blind = targets(store, first + t)
            for c in cams:
                np.testing.assert_array_equal(blind[c], data[t][c])
    x = [None] * n
    used = [None] * n
    labels = {}
    tab = []
    for t in range(n):
        if not seq:
            m = gt["frame"] == first + t + 1
            ids = gt["particle_id"][m]
            tab.append(dict(zip(ids, gt["pos_mm"][m])))
        if t % 2 == 0:
            x[t], idx = store.read_correspondences(t + first)
            used[t] = idx[:, cams]
            if not seq:
                k = _match(x[t], gt["pos_mm"][m], 0.03)
                labels[t] = np.where(k >= 0, ids[k], -1)
    radius = 1.3 if seq else 0.4
    links, seen = track(x, uv, cal, cp, radius, allocate, 0.5, True, symmetric=True)
    for t, ids in seen.items():
        used[t] = ids
    accepted, _ = recover(x, links, uv, used, cal, cp, radius)
    prev = {(u, j): i for t, i, u, j in links}
    nxt = {(t, i): j for t, i, u, j in links}
    paths = []
    pixels = []
    ref = []
    times = []
    for (t, i, j), pos, ids in accepted:
        if not seq:
            a = labels[t][i]
            if a < 0 or a != labels[t + 4][j]:
                continue
            ref.append([tab[u][a] for u in range(t - 2, t + 7)])
        l = prev[t, i]
        r = nxt[t + 4, j]
        nodes = [prev[t - 1, l], l, i, None, None, None, j, r, nxt[t + 5, r]]
        path = []
        peaks = []
        for k, row in enumerate(nodes):
            u = t - 2 + k
            path.append(pos[k - 3] if row is None else x[u][row])
            ix = ids[k - 3] if row is None else used[u][row]
            peaks.append(
                [uv[u][c][v] if v >= 0 else [np.nan, np.nan] for c, v in enumerate(ix)]
            )
        paths.append(path)
        pixels.append(peaks)
        times.append(t + 2)
    record = dict(paths=paths, pixels=pixels, times=times, ref=ref)
    if seq:
        for t in range(n):
            held = data[t][omit]
            taken = exclusive(project(x[t], [cs[omit]], cp)[:, 0], held, 1.5)
            record[f"held{t}"] = np.delete(held, taken[:, 1], axis=0)
    np.savez(root / f"{seq}_{first}_{omit}.npz", **record)
    print(seq, first, omit, len(paths), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    for first, folder in {
        **WINDOWS,
        59: "delay8_stb",
        26: "ray9_stb",
        0: "ray9test_stb",
    }.items():
        collect(root, 0, first, folder, -1, gt)
    for seq in (6, 7):
        for c in range(4):
            collect(root, seq, 1, "band46", c, None)
            collect(root, seq, 53, "stereo46", c, None)
