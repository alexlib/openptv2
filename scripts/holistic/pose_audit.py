"""Track yield and five-frame raw evidence in views unused by each 3D window."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .jet_check import chains, read, summary
from .reassign_pixels import peak
from .temporal_pixels import evidence, paths


def run(root):
    rows = []
    stats = []
    for seq in (1, 2):
        src = root / f"baseline{seq}"
        new = root / f"seq{seq}"
        cp, _, corrected, _ = load_parameters(new / "parameters_Run1.yaml")
        original = load_parameters(src / "parameters_Run1.yaml")[2]

        @lru_cache(maxsize=36)
        def image(t, c):
            with Image.open(src / "img" / f"cam{c}" / f"{t:08d}.tif") as f:
                return np.asarray(f)

        for name, p in [("original", src), ("pose", new)]:
            store = RunStore(p / "res/run.zarr", mode="r")
            a = read(p)
            obs = {}
            trees = {}
            counts = np.zeros(5, int)
            for t in range(51, 101):
                x, ids = store.read_correspondences(t)
                pts = a[a[:, 1] == t]
                dist, j = cKDTree(x).query(pts[:, 2:])
                assert max(dist) < 1e-6 and len(set(j)) == len(x)
                for key, ix in zip(pts[:, 0], j):
                    if key >= 0:
                        obs[int(key), t] = ids[ix]
                if 53 <= t <= 98:
                    counts += np.bincount((ids >= 0).sum(1), minlength=5)
                for c in range(4):
                    trees[t, c] = cKDTree(
                        [(z.x, z.y) for z in store.read_targets(c, t)]
                    )
            for region, subset in [
                ("all", a),
                ("late", a[(a[:, 1] >= 53) & (a[:, 1] <= 98)]),
            ]:
                stats.append(
                    dict(
                        seq=seq,
                        run=name,
                        region=region,
                        **summary(subset),
                        **(
                            {f"views{k}": counts[k] for k in [2, 3, 4]}
                            if region == "late"
                            else {}
                        ),
                    )
                )
            tasks = []
            for g in chains(a):
                key = int(g[0, 0])
                for i in range(2, len(g) - 2):
                    t = int(g[i, 1])
                    if not 53 <= t <= 98:
                        continue
                    used = np.stack([obs[key, f] for f in range(t - 2, t + 3)])
                    for c in np.flatnonzero((used < 0).all(0)):
                        tasks.append(
                            (c, t, key, g[i - 2 : i + 3, 2:], (used[2] >= 0).sum())
                        )
            for c, t, key, x, n in sorted(tasks, key=lambda r: r[:3]):
                pred = project_pixels(x, corrected[c], cp)
                old = project_pixels(x, original[c], cp)
                dist = trees[t, c].query(pred[2])[0]
                info = dict(
                    seq=seq,
                    run=name,
                    t=t,
                    c=c,
                    track=key,
                    views=n,
                    u=pred[2, 0],
                    v=pred[2, 1],
                    distance=dist,
                )
                for kind, uv in paths(pred, old).items():
                    if kind.startswith("ring"):
                        continue
                    vals = np.array(
                        [peak(image(t + k - 2, c), *z) for k, z in enumerate(uv)]
                    )
                    ev = evidence(vals)
                    info[kind] = ev["passed"] if ev["complete"] else np.nan
                # Matched 8-pixel controls on the same held camera.
                ring = []
                for kind, uv in paths(pred, old).items():
                    if kind.startswith("ring"):
                        ev = evidence(
                            np.array(
                                [
                                    peak(image(t + k - 2, c), *z)
                                    for k, z in enumerate(uv)
                                ]
                            )
                        )
                        if ev["complete"]:
                            ring.append(ev["passed"])
                info["ring"] = np.mean(ring) if ring else np.nan
                if pd.notna(info["moving"]) and info["moving"]:
                    x0, y0 = np.floor(pred[2]).astype(int)
                    im = image(t, c)
                    info["near_max"] = im[
                        max(0, y0 - 12) : y0 + 13, max(0, x0 - 12) : x0 + 13
                    ].max()
                rows.append(info)
            print(seq, name, len(tasks), flush=True)
    stats = pd.DataFrame(stats)
    stats.to_csv(root / "tracking.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(root / "pixels.csv", index=False)
    clean = df.dropna(subset=["moving", "old", "stationary", "reverse", "ring"]).copy()
    flags = ["moving", "old", "stationary", "reverse"]
    clean[flags] = clean[flags].astype(int)
    print(stats.to_string(index=False))
    print(
        clean.groupby(["seq", "run", "c"])[
            ["moving", "old", "stationary", "reverse", "ring"]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
