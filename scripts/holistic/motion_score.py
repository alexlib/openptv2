"""Select component weights on development frames only and evaluate the fixed rule."""

import json
import sys
from pathlib import Path

import numpy as np


def load(folder, split, labels=True):
    files = sorted(folder.glob("*.npz"))
    frames = [f for f in files if (int(f.stem) < 50) == (split == "dev")]
    assert len(frames) == 46
    names = ["pos", "motion_views", "views", "quality", "err", "control"] + (
        ["0.03", "0.1"] if labels else []
    )
    out = []
    for f in frames:
        with np.load(f) as data:
            row = {k: data[k] for k in names}
            row["frame"] = np.full(len(row["pos"]), int(f.stem))
            out.append(row)
    return {k: np.concatenate([r[k] for r in out]) for k in out[0]}


def terms(a):
    return [
        a["pos"] ** 2,
        a["quality"],
        np.where(a["motion_views"] >= 3, np.minimum(a["err"], 1.25) ** 2, 0),
        np.where(a["motion_views"] >= 3, np.minimum(a["control"], 1.25) ** 2, 0),
    ]


def report(score, y, cut):
    keep = score <= cut
    return dict(
        true=int((keep & y).sum()),
        false=int((keep & ~y).sum()),
        retention=keep[y].mean(),
        rejection=1 - keep[~y].mean(),
    )


def select(a, y, kind):
    p, q, v, r = terms(a)
    opts = [0.0625, 0.25, 1.0, 4.0]
    best = None
    for u in opts if "quality" in kind else [0]:
        for w in opts if ("speed" in kind or "shuffle" in kind) else [0]:
            z = p + u * q + w * (r if "shuffle" in kind else v)
            if kind == "motion":
                z = q + v
            cut = np.quantile(z[y], 0.99)
            loss = np.count_nonzero(z[~y] <= cut)
            if best is None or loss < best[0]:
                best = (loss, u, w, cut)
    return best[1:]


def score(a, u, w, kind):
    p, q, v, r = terms(a)
    if kind == "motion":
        return q + v
    return p + u * q + w * (r if "shuffle" in kind else v)


def main(folder):
    dev = load(folder / "stb", "dev")
    test = load(folder / "stb", "test")
    result = {}
    for tol in ["0.03", "0.1"]:
        y = test[tol] >= 0
        r = dict(
            true=int(y.sum()),
            false=int((~y).sum()),
            coverage=float((test["motion_views"] >= 3).mean()),
        )
        print(tol, r)
        for kind in [
            "geometry",
            "motion",
            "speed",
            "quality",
            "quality+speed",
            "quality+shuffle",
        ]:
            u, w, cut = select(dev, dev[tol] >= 0, kind)
            z = score(test, u, w, kind)
            stats = report(z, y, cut)
            equal = report(z, y, np.quantile(z[y], 0.99))
            r[kind] = dict(u=u, w=w, cut=cut, locked=stats, equal=equal)
            print(
                kind,
                u,
                w,
                round(cut, 4),
                stats["true"],
                stats["false"],
                round(stats["retention"], 6),
                round(stats["rejection"], 4),
                equal["false"],
            )
        result[tol] = r
    for name in ["jet6", "jet7"]:
        a = load(folder / name, "test", False)
        m = a["motion_views"] >= 3
        z = dict(
            n=len(m),
            covered=int(m.sum()),
            median=float(np.median(a["err"][m])),
            shuffled=float(np.median(a["control"][m])),
        )
        result[name] = z
        print(name, z)
    (folder / "scores.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
