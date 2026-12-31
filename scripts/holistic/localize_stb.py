"""Re-localize a fixed set of synthetic 4-view observations. Labels are for scoring."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .localize import locate, temporal
from .motion_stereo import jacobian, project
from .volume_field import reconstruct


def extract(root, frames):
    s = RunStore(CASE / "res/run_band.zarr", mode="r")
    gt = truth()
    for t in frames:
        dst = root / f"{t}.npz"
        if dst.exists():
            continue
        x, ids = s.read_correspondences(t)
        labels = np.load(root.parent / "motion_trials/stb" / f"{t:02}.npz")["0.03"]
        m = (ids >= 0).all(1)
        idx = gt["frame"] == t + 1
        target = np.full((m.sum(), 3), np.nan)
        ok = labels[m] >= 0
        target[ok] = (
            pd.DataFrame(gt["pos_mm"][idx], index=gt["particle_id"][idx])
            .loc[labels[m][ok]]
            .values
        )
        assert np.max(np.linalg.norm(target[ok] - x[m][ok], axis=1)) <= 0.030001
        cams = []
        for c in range(4):
            uv = np.array([(z.x, z.y) for z in s.read_targets(c, t)])[ids[m, c]]
            with Image.open(CASE / f"img/cam{c + 1}/img{t:05d}.tif") as f:
                cams.append(locate(np.asarray(f), uv))
        np.savez(
            dst,
            ids=labels[m],
            target=target,
            **{key: np.stack([a[key] for a in cams], 1) for key in cams[0]},
        )
        print(t, len(target), flush=True)


def robust(x, uv, cs, cp, scale=0.08):
    for k in range(3):
        j = jacobian(x, cs, cp)
        e = uv - project(x, cs, cp)
        w = 1 / np.sqrt(1 + (np.linalg.norm(e, axis=2) / scale) ** 2)
        x = (
            x
            + (
                np.linalg.pinv((j * w[:, :, None, None]).reshape(-1, 8, 3))
                @ (e * w[:, :, None]).reshape(-1, 8, 1)
            )[:, :, 0]
        )
    return x


def evaluate(root, frames, name):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    entries = [dict(np.load(root / f"{t}.npz")) for t in frames]
    ids = np.concatenate([r["ids"] for r in entries])
    time = np.concatenate([np.full(len(r["ids"]), t) for r, t in zip(entries, frames)])
    ix = np.lexsort((time, ids))
    ids, time = ids[ix], time[ix]
    obs = {
        k: np.concatenate([r[k] for r in entries])[ix] for k in entries[0] if k != "ids"
    }
    target = obs.pop("target")
    valid = ids >= 0
    mid = (
        np.where(valid[:-2] & (ids[:-2] == ids[2:]) & (time[2:] - time[:-2] == 2))[0]
        + 1
    )
    rows = []

    def score(k, x):
        e = (x - target) * 1000
        pos = np.linalg.norm(e[valid], axis=1)
        vel = np.linalg.norm((e[mid + 1] - e[mid - 1]) / 2, axis=1)
        acc = np.linalg.norm(e[mid + 1] - 2 * e[mid] + e[mid - 1], axis=1)
        rows.append(
            dict(
                method=k,
                n=len(pos),
                triples=len(mid),
                **{
                    f"{key}{percent}": np.percentile(val, percent)
                    for key, val in [("x", pos), ("v", vel), ("a", acc)]
                    for percent in [50, 90, 99]
                },
            )
        )

    controls = []
    j = (
        np.flatnonzero(valid[:-6] & (ids[6:] == ids[:-6]) & (time[6:] - time[:-6] == 6))
        + 3
    )

    def control(k, z):
        # Oracle control only. The tracker never sees these labels.
        if not len(j):
            return
        idx = j[:, None] + np.arange(-1, 2)
        for label, y in [
            ("base", z[idx]),
            ("mean3", (z[idx - 1] + 2 * z[idx] + z[idx + 1]) / 4),
            (
                "quadratic5",
                (
                    17 * z[idx]
                    + 12 * (z[idx - 1] + z[idx + 1])
                    - 3 * (z[idx - 2] + z[idx + 2])
                )
                / 35,
            ),
        ]:
            e = 1000 * (y - target[idx])
            controls.append(
                dict(
                    method=k,
                    filter=label,
                    n=len(j),
                    x=np.median(np.linalg.norm(e[:, 1], axis=1)),
                    v=np.median(np.linalg.norm((e[:, 2] - e[:, 0]) / 2, axis=1)),
                    a=np.median(
                        np.linalg.norm(e[:, 2] - 2 * e[:, 1] + e[:, 0], axis=1)
                    ),
                )
            )

    for k, uv in obs.items():
        x = reconstruct(uv, cs, cp)
        score(k, x)
        if k == "stored":
            control(k, x)
        if k in ["stored", "log3", "radial", "mass2"]:
            z = robust(x, uv, cs, cp)
            score(k + "_robust", z)
            control(k + "_robust", z)
            if k == "log3":
                trusted = (np.linalg.norm(uv - project(z, cs, cp), axis=2) < 0.04).sum(
                    1
                ) >= 3
                y = temporal(z, time, trusted)
                score(k + "_temporal", y)
                changed = valid & np.any(y != z, axis=1)
                for label, data in [("before", z), ("after", y)]:
                    d = np.linalg.norm(data[changed] - target[changed], axis=1) * 1000
                    rows[-1][label] = np.median(d) if len(d) else np.nan
                rows[-1]["changed"] = changed.sum()
    pd.DataFrame(controls).to_csv(root / f"{name}_oracle.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    df.to_csv(root / f"{name}.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True)
    frames = list(range(int(sys.argv[2]), int(sys.argv[3]) + 1))
    extract(root, frames)
    evaluate(root, frames, sys.argv[4])
