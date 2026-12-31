"""Real four-camera comparison on fixed assigned detections and late tracks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .jet_check import read
from .localize import locate
from .localize_stb import robust
from .volume_field import polynomial, reconstruct


def observations(root, seq):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    s = RunStore(src / "res/run.zarr", mode="r")
    link = read(src)
    ts = []
    tracks = []
    parts = []
    for t in range(1, 101):
        block = link[link[:, 1] == t]
        x, ids = s.read_correspondences(t)
        dist, j = cKDTree(x).query(block[:, 2:])
        assert max(dist) < 1e-6
        ids = ids[j]
        m = (ids >= 0).all(1) & (block[:, 0] >= 0)
        if not m.any():
            continue
        cams = []
        for c in range(4):
            uv = np.array([(z.x, z.y) for z in s.read_targets(c, t)])[ids[m, c]]
            with Image.open(src / f"img/cam{c}/{t:08d}.tif") as f:
                cams.append(locate(np.asarray(f), uv, True))
        ts.extend([t] * m.sum())
        tracks.extend(block[m, 0])
        parts.append({k: np.stack([a[k] for a in cams], 1) for k in cams[0]})
    ts = np.array(ts)
    tracks = np.array(tracks)
    order = np.lexsort((ts, tracks))
    ts = ts[order]
    tracks = tracks[order]
    return ts, tracks, parts, order, cs, cp


def run(root, seq):
    ts, tracks, parts, order, cs, cp = observations(root, seq)
    train = ts <= 48
    test = (ts >= 53) & ~np.isin(tracks, tracks[train])
    mid = (
        np.where(
            (tracks[2:] == tracks[:-2]) & (ts[2:] - ts[:-2] == 2) & test[:-2] & test[2:]
        )[0]
        + 1
    )
    results = []
    for name in parts[0]:
        uv = np.concatenate([a[name] for a in parts])[order]
        errors = []
        fixed = []
        for c in range(4):
            kept = [i for i in range(4) if i != c]
            pos = reconstruct(uv[:, kept], [cs[i] for i in kept], cp)
            delta = uv[:, c] - project_pixels(pos, cs[c], cp)
            prediction = polynomial(pos[train], delta[train], pos[test])
            errors.append(np.linalg.norm(delta[test], axis=1))
            fixed.append(np.linalg.norm(delta[test] - prediction, axis=1))
        x = reconstruct(uv, cs, cp)
        for method, z in [(name, x), (name + "_robust", robust(x, uv, cs, cp, 0.6))]:
            second_diff = (
                np.linalg.norm(z[mid + 1] + z[mid - 1] - 2 * z[mid], axis=1) * 1000
            )
            results.append(
                dict(
                    method=method,
                    seq=seq,
                    n=test.sum(),
                    tracks=len(set(tracks[test])),
                    triples=len(mid),
                    px=np.median(errors),
                    px90=np.percentile(errors, 90),
                    corrected=np.median(fixed),
                    corrected90=np.percentile(fixed, 90),
                    second=np.median(second_diff),
                    second90=np.percentile(second_diff, 90),
                    locking=np.abs(np.exp(2j * np.pi * uv[test]).mean((0, 1))).mean(),
                )
            )
    df = pd.DataFrame(results)
    print(df.round(3).to_string(index=False), flush=True)
    df.to_csv(root / f"jet{seq}.csv", index=False)


if __name__ == "__main__":
    for seq in (6, 7):
        run(Path(sys.argv[1]).resolve(), seq)
