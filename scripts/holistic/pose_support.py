"""Inspect multiview support and local smoothness for matched batch runs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .jet_check import chains, read
from .motion_stereo import jacobian, project


def refine(x, uv, cams, cp):
    j = jacobian(x[None], cams, cp).reshape(-1, 3)
    y = (uv - project(x[None], cams, cp)[0]).ravel()
    return x + np.linalg.lstsq(j, y, rcond=None)[0]


def run(root):
    audit = []
    diffs = []
    for seq in (1, 2):
        additions = pd.read_csv(root / "centroids.csv")
        for name in ("baseline", "seq"):
            src = root / f"{name}{seq}"
            cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
            store = RunStore(src / "res/run.zarr", mode="r")
            a = read(src)
            obs = {}
            pts = {}
            for t in range(53, 99):
                x, ids = store.read_correspondences(t)
                block = a[a[:, 1] == t]
                dist, j = cKDTree(x).query(block[:, 2:])
                assert np.max(dist) < 1e-6
                for key, i in zip(block[:, 0], j):
                    if key >= 0:
                        obs[int(key), t] = ids[i]
                for c in range(4):
                    pts[t, c] = np.array([(p.x, p.y) for p in store.read_targets(c, t)])
            for g in chains(a[(a[:, 1] >= 53) & (a[:, 1] <= 98)]):
                track = int(g[0, 0])
                frames = g[:, 1].astype(int)
                count = np.array([(obs[track, t] >= 0).sum() for t in frames])
                audit.append(
                    dict(
                        seq=seq,
                        run=name,
                        track=track,
                        first=frames[0],
                        links=len(g) - 1,
                        strong=(np.minimum(count[:-1], count[1:]) >= 3).sum(),
                        four=(np.minimum(count[:-1], count[1:]) >= 4).sum(),
                    )
                )
                if name != "seq":
                    continue
                for k, t in enumerate(frames[1:-1], 1):
                    q = additions.query("seq==@seq and t==@t and track==@track")
                    if not len(q):
                        continue
                    ids = obs[track, t]
                    cameras = list(np.where(ids >= 0)[0])
                    uv = [pts[t, c][ids[c]] for c in cameras]
                    x = g[k, 2:]
                    mid = (g[k - 1, 2:] + g[k + 1, 2:]) / 2
                    for r in q.itertuples():
                        assert r.cam not in cameras
                        cameras.append(r.cam)
                        uv.append([r.u, r.v])
                    y = refine(x, np.array(uv), [cs[c] for c in cameras], cp)
                    diffs.append(
                        dict(
                            seq=seq,
                            track=track,
                            t=t,
                            old=np.linalg.norm(x - mid),
                            new=np.linalg.norm(y - mid),
                            change=np.linalg.norm(x - y),
                        )
                    )
    d = pd.DataFrame(audit)
    print(d.groupby(["seq", "run"])[["links", "strong", "four"]].sum())
    d.to_csv(root / "support.csv", index=False)
    f = pd.DataFrame(diffs)
    f.to_csv(root / "smoothness.csv", index=False)
    print(
        f.groupby("seq")[["old", "new", "change"]].median(),
        len(f),
        (f.new < f.old).sum(),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
