"""Calibrate only cam1 from early three-view trajectories; save isolated runs."""

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .temporal_alignment import fit


def pose(cal, cp, x, uv, rotation):
    c = deepcopy(cal)
    p = np.array(cal.get_pos())
    r = np.array(cal.get_angles())
    scale = np.array([0.01] * 3 + ([] if rotation else [2.0] * 3))

    def residual(b):
        delta = scale * b
        c.set_angles(r + delta[:3])
        if not rotation:
            c.set_pos(p + delta[3:])
        return np.r_[(project_pixels(x, c, cp) - uv).ravel(), 0.5 * b]

    result = least_squares(
        residual, np.zeros(len(scale)), loss="soft_l1", f_scale=0.6, max_nfev=120
    )
    if not result.success:
        raise RuntimeError(result.message)
    residual(result.x)
    return c


def train(rows, targets, c, cp):
    xy = []
    d = []
    for t, g in rows.groupby("t"):
        pred = g[["u", "v"]].values
        pts = targets[t]
        xy.append(np.repeat(pred, len(pts), axis=0))
        d.append((pts[None] - pred[:, None]).reshape(-1, 2))
    _, coef, _ = fit(np.vstack(xy), np.vstack(d))
    pts = []
    obs = []
    for t, g in rows.groupby("t"):
        uv = g[["u", "v"]].values
        dist, j = cKDTree(targets[t]).query(uv + np.c_[uv, np.ones(len(uv))] @ coef)
        chosen = np.argsort(dist)
        used = set()
        for k in chosen:
            if dist[k] > 3 or j[k] in used:
                continue
            used.add(j[k])
            pts.append(g[["X", "Y", "Z"]].values[k])
            obs.append(targets[t][j[k]])
    if len(obs) < 12:
        raise ValueError("Insufficient fitting pairs")
    return (
        {
            name: pose(c, cp, np.array(pts), np.array(obs), name == "rotation")
            for name in ("rotation", "pose")
        },
        coef,
        len(obs),
    )


def score(rows, targets, cp, models, coef):
    xyz = rows[["X", "Y", "Z"]].values
    results = {}
    for key, cal in models.items():
        pred = project_pixels(xyz, cal, cp)
        if key == "affine":
            pred += np.c_[pred, np.ones(len(pred))] @ coef
        err = np.array(
            [np.linalg.norm(targets[t] - u, axis=1).min() for u, t in zip(pred, rows.t)]
        )
        results[key] = [
            float(np.median(err)),
            float(np.percentile(err, 90)),
            int((err <= 1).sum()),
        ]
    return results


def run(root, seq):
    src = root.parent / "jet_dec28" / ("hp1" if seq == 1 else "seq2") / "r0"
    cfg = "parameters_Run1.yaml"
    cp, _, cs, _ = load_parameters(src / cfg)
    store = RunStore(src / "res/run.zarr", mode="r")
    rows = pd.read_csv(root.parent / "temporal_trials" / f"paths{seq}.csv").query(
        "kind=='moving' and usable and complete and c==1"
    )
    targets = {
        t: np.array([(p.x, p.y) for p in store.read_targets(1, t)])
        for t in rows.t.unique()
    }
    dev = rows.query("shared==2 and t<=48")
    models, coef, n = train(dev.query("t<=28"), targets, cs[1], cp)
    val = score(dev.query("t>=33"), targets, cp, models, coef)
    choice = min(models, key=lambda k: val[k][0])
    models, coef, m = train(dev, targets, cs[1], cp)
    chosen = models[choice]
    dst = root / f"seq{seq}"
    dst.mkdir(parents=True)
    shutil.copytree(src / "cal", dst / "cal")
    shutil.copytree(src / "img", dst / "img", symlinks=True)
    shutil.copy2(src / cfg, dst / cfg)
    (dst / "res").mkdir()
    chosen.write(str(dst / "cal/cam1.tif.ori"), str(dst / "cal/cam1.tif.addpar"))
    saved = load_parameters(dst / cfg)[2][1]
    verify = rows.query("t>=53")
    report = dict(
        validation=val,
        choice=choice,
        train=n,
        refit=m,
        test=len(verify),
        metrics=score(
            verify,
            targets,
            cp,
            dict(original=cs[1], affine=cs[1], **models, saved=saved),
            coef,
        ),
        angles=(np.array(saved.get_angles()) - cs[1].get_angles()).tolist(),
        position=(np.array(saved.get_pos()) - cs[1].get_pos()).tolist(),
    )
    print(seq, report, flush=True)
    (dst / "pose.json").write_text(json.dumps(report, indent=2))
    return dst


def batch_run(path):
    with open(path / "stdout.log", "w") as log:
        subprocess.run(
            [
                "openptv2-batch",
                str(path / "parameters_Run1.yaml"),
                "--first",
                "1",
                "--last",
                "100",
                "--tracker",
                "two_phase",
                "--direction",
                "both",
                "--holistic-rounds",
                "0",
                "--no-shared-correction",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )


def baseline(root, seq):
    src = root.parent / "jet_dec28" / ("hp1" if seq == 1 else "seq2") / "r0"
    dst = root / f"baseline{seq}"
    dst.mkdir(parents=True)
    for folder in ("cal", "img"):
        shutil.copytree(src / folder, dst / folder, symlinks=True)
    shutil.copy2(src / "parameters_Run1.yaml", dst / "parameters_Run1.yaml")
    (dst / "res").mkdir()
    return dst


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for seq in (1, 2):
        for path in (baseline(root, seq), run(root, seq)):
            batch_run(path)
