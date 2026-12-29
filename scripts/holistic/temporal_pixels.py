"""Predict held-out five-frame image paths from three other cameras."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .motion_recovery import batch
from .reassign import choose, owner
from .reassign_pixels import peak


def paths(new, old):
    angles = np.arange(16) * np.pi / 8
    result = dict(
        moving=new,
        stationary=np.repeat(new[2:3], 5, axis=0),
        reverse=new[::-1],
        old=old,
    )
    for i, a in enumerate(angles):
        result[f"ring{i}"] = new + 8 * np.array([np.cos(a), np.sin(a)])
    return result


def evidence(values):
    ok = np.isfinite(values)
    hits = values >= 20
    sides = hits[[0, 1, 3, 4]]
    return dict(
        complete=ok.all(),
        center=hits[2],
        side=sides.sum(),
        passed=hits[2] and sides.sum() >= 3,
    )


def run(root, seq):
    src = (
        root.parent
        / {
            1: "jet_dec28/hp1/r0",
            2: "jet_dec28/seq2/r0",
            6: "jet_cal/conventional",
            7: "jet_cal/sequence7",
        }[seq]
    )
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    store = RunStore(src / "res/run.zarr", mode="r")

    @lru_cache(maxsize=24)
    def image(c, t):
        with Image.open(src / "img" / f"cam{c}" / f"{t:08}.tif") as im:
            return np.asarray(im)

    rows = []
    for t in range(3, 99):
        x, ids = store.read_correspondences(t)
        d = batch(
            t,
            store,
            cs,
            cp,
            False,
            release_pairs=True,
            bounds=(-200, 200, -60, 60) if seq in (1, 2) else None,
        )
        if d is None:
            continue
        cand = d["ids"]
        own = owner(ids, cand)
        held = np.argmin(cand, axis=1)
        valid = (own >= 0) & (ids[own, held] < 0) & ((ids[own] >= 0).sum(1) == 2)
        shared = ((cand == ids[own]) & (cand >= 0)).sum(1)
        for c in range(4):
            ix = choose(
                cand,
                own,
                np.column_stack([own, own]),
                np.where(valid & (held == c), d["rms"] ** 2, np.inf),
            )
            for h in ix:
                cost = d["fit"][h] + 0.25 * d["penalty"][h]
                best = np.argmin(cost)
                usable = np.isfinite(cost[best])
                v = d["world"][h, best] if usable else np.zeros(3)
                offsets = np.arange(-2, 3)[:, None] * v
                new = project_pixels(d["x"][h] + offsets, cs[c], cp)
                old = project_pixels(x[own[h]] + offsets, cs[c], cp)
                speed = np.linalg.norm(new[3] - new[1]) / 2
                inputs = []
                for cam in range(4):
                    if cam == c:
                        continue
                    predicted = project_pixels(d["x"][h] + offsets, cs[cam], cp)
                    samples = np.array(
                        [
                            peak(image(cam, t + i - 2), *p)
                            for i, p in enumerate(predicted)
                        ]
                    )
                    inputs.append(evidence(samples))
                info = dict(
                    inputs=sum(r["passed"] for r in inputs),
                    inputs_center=sum(r["center"] for r in inputs),
                    X=d["x"][h, 0],
                    Y=d["x"][h, 1],
                    Z=d["x"][h, 2],
                    Vx=v[0],
                    Vy=v[1],
                    Vz=v[2],
                    seq=seq,
                    t=t,
                    c=c,
                    original=own[h],
                    shared=shared[h],
                    detected=d["hit"][h] <= 1,
                    usable=usable,
                    speed=speed,
                    cost=cost[best],
                    u=new[2, 0],
                    v=new[2, 1],
                    du=(new[3, 0] - new[1, 0]) / 2,
                    dv=(new[3, 1] - new[1, 1]) / 2,
                )
                for kind, p in paths(new, old).items():
                    values = np.array(
                        [peak(image(c, t + i - 2), *point) for i, point in enumerate(p)]
                    )
                    rows.append(
                        dict(
                            **info,
                            kind=kind,
                            **evidence(values),
                            **{f"p{i}": a for i, a in enumerate(values)},
                        )
                    )
    out = pd.DataFrame(rows)
    if out.empty:
        print(seq, "no candidates")
        return
    out.to_csv(root / f"paths{seq}.csv", index=False)
    active = out[(out.kind == "moving")]
    print(seq, active.groupby("shared")[["usable", "center"]].agg(["size", "sum"]))
    valid = out[out.usable & out.complete].copy()
    valid.loc[valid.kind.str.startswith("ring"), "kind"] = "ring"
    print(
        valid.groupby(["shared", "kind"])[["center", "side", "passed"]]
        .agg(["size", "sum"])
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True)
    for name in sys.argv[2:]:
        run(root, int(name))
