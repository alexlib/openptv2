"""Use only stored camera detections for three extra recordings."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.correspondences import match_frame_correspondences
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .bridge27 import propose
from .curve_trial import flank_errors, median_offset, predict
from .field_trial import score
from .ghost_compete import allocate
from .motion_stereo import project
from .search_field import apply, fit
from .skip_track import track
from .stream_replay import segments


def sample(store, t):
    arrays = [store.read_targets(c, t) for c in range(4)]
    return arrays, [np.array([v.pos() for v in a]).reshape(-1, 2) for a in arrays]


def flank(store, start, cp, cs, vp):
    uv, x = [], []
    for k in range(13):
        a, u = sample(store, start + k)
        uv.append(u)
        x.append(
            np.asarray(match_frame_correspondences(a, cp, cs, vp)[0])
            if k % 2 == 0
            else None
        )
    links, _ = track(x, uv, cs, cp, 1.3, allocate, 0.5, True, symmetric=True)
    gs = [
        np.array([(idx, t + start, *x[t][j]) for t, j in seg])
        for idx, seg in enumerate(segments(links))
    ]
    return gs, uv


def collect(root, *, confirm=False):
    cp, vp, cs, _ = load_parameters(
        root.parent / "jet_cal/conventional/parameters_Run1.yaml"
    )
    for s, name in [(8, "Sequence8"), (9, "Sqeuence9"), (10, "Sequence10")]:
        folder = root.parent / "jet_dec28" / f"full_{name}"
        n = json.loads((folder / "audit.json").read_text())["frames"]
        store = RunStore(folder / "run.zarr", mode="r")
        centers = np.linspace(16, n - 15, 5, dtype=int)
        if confirm:
            centers = (centers[:-1] + centers[1:]) // 2
        for mid in centers:
            left, u = flank(store, mid - 15, cp, cs, vp)
            right, v = flank(store, mid + 3, cp, cs, vp)
            gs = left + right
            pairs = [
                (i, j)
                for i, j, e in propose(gs, 0.15)
                if e <= 0.25 and gs[i][-1, 1] == mid - 3 and gs[j][0, 1] == mid + 3
            ]
            print(s, mid, len(left), len(right), len(pairs), flush=True)
            if not pairs:
                continue
            l = np.array([gs[i][-5:, 2:] for i, j in pairs])
            r = np.array([gs[j][:5, 2:] for i, j in pairs])
            err = flank_errors(l, r, cs, cp, u[-5:] + v[:5])
            local = median_offset(err)
            x = predict(l, r, 6, 2, 5)
            px = project(x.reshape(-1, 3), cs, cp).reshape(len(l), 5, 4, 2)
            test = [sample(store, t)[1] for t in range(mid - 2, mid + 3)]
            np.savez(
                root / f"extra{s}_{mid}.npz",
                x=x,
                px=px,
                local=local,
                err=err,
                **{
                    f"p{t}_{c}": a
                    for t, frame in enumerate(test)
                    for c, a in enumerate(frame)
                },
            )


def evaluate(root):
    with np.load(root / "train6.npz") as d:
        model = [fit(d["x"], d["r"][:, c]) for c in range(4)]
    rows = []
    for path in sorted(root.glob("extra*.npz")):
        s, t = map(int, path.stem[5:].split("_"))
        with np.load(path) as f:
            data = dict(f)
        px = data["px"]
        field = np.stack(
            [apply(m, data["x"].reshape(-1, 3)) for m in model], 1
        ).reshape(px.shape)
        local = data["local"][:, None]
        for method, delta in [
            ("none", 0),
            ("world2", field),
            ("local", local),
            ("blend", (local + field) / 2),
            ("shift", local + [8, 0]),
        ]:
            rows.append(
                dict(seq=s, mid=t, n=len(px), method=method, **score(px + delta, data))
            )
    df = pd.DataFrame(rows)
    df.to_csv(root / "transfer.csv", index=False)
    print(
        df.groupby(["seq", "method"]).agg(
            {"n": "sum", "tight": "sum", "wide": "sum", "cost": "mean"}
        )
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if "collect" in sys.argv:
        collect(root, confirm="confirm" in sys.argv)
    evaluate(root)
