"""Cross-sequence validation of camera search offsets on missing jet frames."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .bridge27 import chains, detect, propose
from .bridge_local import prepare
from .curve_trial import flank_errors, median_offset, predict
from .motion_stereo import project
from .search_field import apply, fit
from .stream_stereo import exclusive


def records(root, s, first, n):
    cp, cs, uv, weak = detect(root, s, first, n, jet_floor=90)
    return cp, cs, [[np.vstack([x, y]) for x, y in zip(u, w)] for u, w in zip(uv, weak)]


def collect(root, s):
    cp, cs, data = records(root, s, 53, 45)
    gs = chains(np.load(root.parent / "audit26" / f"tracks_{s}_53_-1_90.npy"))
    residual, _ = prepare(gs, cp, cs, data, 53)
    x = np.vstack(gs)[:, 2:]
    np.savez(root / f"train{s}.npz", x=x, r=np.vstack(residual), px=project(x, cs, cp))
    for a, b in [(19, 25), (43, 51), (73, 77)]:
        folder = root.parent / ("bridge27" if a == 73 else "curve28")
        first = 53 if a == 73 else a - 18
        gs = sum(
            [chains(np.load(folder / f"tracks_{s}_{t}_-1_90.npy")) for t in (first, b)],
            [],
        )
        pairs = [
            (i, j)
            for i, j, e in propose(gs, 0.15, maxgap=max(5, b - a - 1))
            if e <= 0.25 and gs[i][-1, 1] == a and gs[j][0, 1] == b
        ]
        left = np.array([gs[i][-5:, 2:] for i, j in pairs])
        right = np.array([gs[j][:5, 2:] for i, j in pairs])
        _, _, targets = records(root, s, a - 4, b - a + 9)
        err = flank_errors(left, right, cs, cp, targets[:5] + targets[-5:])
        local = median_offset(err)
        x = predict(left, right, b - a, 2, 5)
        px = project(x.reshape(-1, 3), cs, cp).reshape(len(x), b - a - 1, 4, 2)
        np.savez(
            root / f"test{s}_{b - a - 1}.npz",
            x=x,
            px=px,
            local=local,
            err=err,
            **{
                f"p{t}_{c}": v
                for t, frame in enumerate(targets[5:-5])
                for c, v in enumerate(frame)
            },
        )


def score(px, targets):
    d = np.full(px.shape[:-1], 1.5)
    for t in range(px.shape[1]):
        for c in range(4):
            p = px[:, t, c]
            data = targets[f"p{t}_{c}"]
            i, j = exclusive(p, data, 1.5).T
            d[i, t, c] = np.linalg.norm(p[i] - data[j], axis=1)
    return dict(
        tight=((d < 0.5).sum(2) >= 3).all(1).sum(),
        wide=((d < 1.5).sum(2) >= 3).all(1).sum(),
        cost=d.mean(),
        **{f"cam{c}": d[:, :, c].mean() for c in range(4)},
    )


def evaluate(root, s):
    source = 13 - s
    with np.load(root / f"train{source}.npz") as f:
        x, r, p = f["x"], f["r"], f["px"]
    models = {
        (key, k): [fit(x if key == "world" else p[:, c], r[:, c], k) for c in range(4)]
        for key in ("world", "pixel")
        for k in (2, 3)
    }
    rows = []
    for gap in (3, 5, 7):
        with np.load(root / f"test{s}_{gap}.npz") as f:
            data = dict(f)
        px = data["px"]
        local = data["local"][:, None]
        variants = {"none": 0, "global": np.nanmedian(r, axis=0), "local": local}
        for (key, k), model in models.items():
            variants[key + str(k)] = np.stack(
                [
                    apply(
                        m,
                        data["x"].reshape(-1, 3)
                        if key == "world"
                        else px[:, :, c].reshape(-1, 2),
                    )
                    for c, m in enumerate(model)
                ],
                1,
            ).reshape(px.shape)
        field = variants["world2"]
        variants["shuffled"] = field[np.random.default_rng(31).permutation(len(field))]
        variants["blend"] = (local + field) / 2
        for method, delta in variants.items():
            rows.append(
                dict(
                    train=source,
                    test=s,
                    gap=gap,
                    n=len(px),
                    method=method,
                    **score(px + delta, data),
                )
            )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if "collect" in sys.argv:
        for s in (6, 7):
            collect(root, s)
    df = pd.DataFrame(evaluate(root, 7) + evaluate(root, 6))
    df.to_csv(root / "results.csv", index=False)
    print(
        df.groupby(["test", "method"]).agg(
            {"tight": "sum", "wide": "sum", "cost": "mean"}
        )
    )
