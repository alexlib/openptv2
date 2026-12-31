"""One-step bidirectional experimental endpoint recovery. Hold view 3 out of the update."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import zarr
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.storage.linkage_blocks import BlockSet

from .projection import fit


def read(path, blob=False, n=100):
    z = zarr.open_group(str(path / ("run.zarr" if blob else "res/run.zarr")), mode="r")
    blocks = BlockSet(z["linkage/ptv_is"])
    data = []
    offset = 0
    previous = None
    for t in range(1, n + 1):
        block = blocks.read(t)
        if blob:
            ids = np.arange(len(block["pos"])) + offset
            offset += len(ids)
            row = np.flatnonzero(block["prev"] >= 0)
            if len(row):
                origin = block["prev"][row]
                if previous is None or not np.array_equal(previous["next"][origin], row):
                    raise ValueError("inconsistent temporal link")
                ids[row] = previous["trajid"][origin]
            block["trajid"] = ids
            previous = block
        data.append(
            np.column_stack(
                [block["trajid"], np.full(len(block["pos"]), t), block["pos"]]
            )
        )
    return np.vstack(data)


def lpt(path, last=99):
    data = []
    offset = 0
    for f in sorted((path / "out/ConvergeTrack").glob(f"*_{last}.csv")):
        df = pd.read_csv(f, usecols=range(5))
        if len(df) == 0:
            continue
        a = df.to_numpy(dtype=float)
        ids = np.unique(a[:, 0], return_inverse=True)[1]
        a[:, 0] = ids + offset
        a[:, 1] += 1
        offset += ids.max() + 1
        data.append(a)
    return np.vstack(data)


def chains(a):
    a = a[a[:, 0] >= 0]
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    cut = np.where((np.diff(a[:, 0]) != 0) | (np.diff(a[:, 1]) != 1))[0] + 1
    return [g for g in np.split(a, cut) if len(g) >= 5]


def summary(data):
    gs = chains(data)
    vel = np.vstack([np.diff(g[:, 2:], axis=0) for g in gs]) if gs else None
    return dict(
        median_dy_mm=float(np.median(vel[:, 1])) if gs else None,
        chains=len(gs),
        positions=sum(len(g) for g in gs),
        links=sum(len(g) - 1 for g in gs),
        long=sum(len(g) >= 20 for g in gs),
    )


def patch(img, xy):
    v = np.round(xy - 0.5).astype(int)
    x, y = v.T
    mask = (x >= 7) & (x < img.shape[1] - 7) & (y >= 7) & (y < img.shape[0] - 7)
    dy, dx = np.mgrid[-7:8, -7:8]
    x = x.clip(7, img.shape[1] - 8)
    y = y.clip(7, img.shape[0] - 8)
    a = img[y[:, None, None] + dy, x[:, None, None] + dx].astype(float)
    bg = np.median(a[:, dx**2 + dy**2 >= 36], axis=1)
    signal = a - bg[:, None, None]
    wt = np.maximum(signal - 10, 0) * (dx**2 + dy**2 <= 25)
    scale = np.maximum(wt.sum((1, 2)), 1.0)
    uv = (
        v
        + 0.5
        + np.column_stack([(wt * axis).sum((1, 2)) / scale for axis in (dx, dy)])
    )
    contrast = signal[:, dx**2 + dy**2 <= 9].max(axis=1)
    return uv, mask & (contrast >= 20), contrast


def evaluate(path, raw):
    start = perf_counter()
    project = fit(path, None, None)
    gs = chains(raw)
    proposals = {}
    retained = np.vstack(gs) if gs else np.empty((0, 5))
    for g in gs:
        for sign, seg in [(1, g), (-1, g[::-1])]:
            f = int(seg[-1, 1]) + sign
            if 1 <= f <= 100:
                pred = seg[-1, 2:] + (seg[-1, 2:] - seg[-4, 2:]) / 3
                proposals.setdefault(f, []).append(pred)
    rows = []
    proposals_saved = []
    for f, group in sorted(proposals.items()):
        p = np.stack(group)
        uv = project(p)
        imgs = [
            np.asarray(Image.open(path / f"img/cam{i}/{f:08d}.tif")) for i in range(4)
        ]
        hits = [patch(imgs[i], uv[:, i]) for i in range(3)]
        sel = np.logical_and.reduce([h[1] for h in hits])
        if not sel.any():
            continue
        target = np.stack([h[0] for h in hits], axis=1)[sel]
        p = p[sel]
        u = uv[sel, :3]
        jac = np.stack(
            [(project(p + d)[:, :3] - u) / 0.001 for d in np.eye(3) * 0.001], axis=-1
        )
        delta = (
            np.linalg.pinv(jac.reshape(-1, 6, 3)) @ (target - u).reshape(-1, 6, 1)
        )[:, :, 0]
        q = p + delta
        v = project(q)
        accept = (np.linalg.norm(delta, axis=1) < 0.15) & (
            np.linalg.norm(v[:, :3] - target, axis=2).max(axis=1) < 2
        )
        busy = retained[retained[:, 1] == f, 2:]
        accept &= cKDTree(busy).query(q)[0] > 0.2
        j = np.flatnonzero(accept)
        j = j[cKDTree(q[j]).query(q[j], k=2)[0][:, 1] > 0.2]
        if not len(j):
            continue
        # Only compare complete patches with both controls in bounds.
        u3, v3 = np.round(v[j, 3] - 0.5).astype(int).T
        j = j[
            (u3 >= 31)
            & (u3 < imgs[3].shape[1] - 31)
            & (v3 >= 7)
            & (v3 < imgs[3].shape[0] - 7)
        ]
        if not len(j):
            continue
        for k in j:
            proposals_saved.append([f, *q[k], *v[k, 3]])
        for shift in [0, -24, 24]:
            _, hit, contrast = patch(imgs[3], v[j, 3] + [shift, 0])
            for k, h, c in zip(j, hit, contrast):
                rows.append([f, k, shift, h, c])
    r = np.array(rows).reshape(-1, 5)
    if proposals_saved:
        np.savetxt(
            path / "candidates.csv",
            np.column_stack([proposals_saved, r[r[:, 2] == 0, 3:]]),
            delimiter=",",
            header="frame,x_mm,y_mm,z_mm,u_cam3,v_cam3,hit,contrast",
        )
    return dict(
        seconds=perf_counter() - start,
        proposed=sum(map(len, proposals.values())),
        accepted=len(rows) // 3,
        confirmed=int(r[r[:, 2] == 0, 3].sum()),
        control_hits=int(r[r[:, 2] != 0, 3].sum()),
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    result = {}
    for name in sys.argv[2:]:
        path = base / name
        if name.startswith("full_"):
            d = json.loads((path / "audit.json").read_text())
            d.update(summary(read(path, True, d["frames"])))
            result[name] = d
            print(name, d, flush=True)
            continue
        stb = (path / "out").exists()
        raw = lpt(path) if stb else read(path)
        d = summary(raw)
        d.update(json.loads((path / "time.json").read_text()))
        if not stb:
            d["extension"] = evaluate(path, raw)
        print(name, d, flush=True)
        result[name] = d
    (base / "metrics.json").write_text(json.dumps(result, indent=2))
