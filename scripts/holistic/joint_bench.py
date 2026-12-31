"""Compare joint fitting with identical windows and a fixed measurement."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .joint_center import Q, center
from .localize_predict import extract
from .localize_stb import robust
from .localize_tracks import linked
from .volume_field import polynomial, reconstruct


def synthetic(root, start):
    a, cs, cp = linked(root, range(start, start + 13))
    t, tr = a["t"], a["track"]
    j = np.flatnonzero((tr[:-6] >= 0) & (tr[:-6] == tr[6:]) & (t[6:] - t[:-6] == 6)) + 3
    idx = j[:, None] + np.arange(-1, 2)
    labels = a["ids"][idx]
    valid = (labels >= 0).all(1) & (labels == labels[:, 1:2]).all(1)
    truth = a["target"][idx][valid] * 1000
    true_a = truth[:, 2] + truth[:, 0] - 2 * truth[:, 1]
    big = np.linalg.norm(true_a, axis=1) >= np.percentile(
        np.linalg.norm(true_a, axis=1), 90
    )
    rows = []
    u, inv = np.unique(idx, return_inverse=True)
    ix = u[:, None] + np.arange(-2, 3)
    for name in ["stored", "radial", "log3"]:
        uv = a[name]
        x = reconstruct(uv, cs, cp)
        if name != "stored":
            x = robust(x, uv, cs, cp)
        y = {
            "quad": Q[0] @ x[ix],
            "joint": center(x, uv[:, :, None, :], cs, cp, ix, 0.08)[:, 0],
        }
        y["relative"] = center(x, uv[:, :, None, :], cs, cp, ix, 0.08, True)[:, 0]
        if name == "radial":
            y["mix"] = center(x, np.stack([uv, a["log3"]], 2), cs, cp, ix, 0.08)[:, 0]
        for method, z in y.items():
            pred = z[inv.reshape(idx.shape)][valid] * 1000
            e = pred - truth
            acc = pred[:, 2] + pred[:, 0] - 2 * pred[:, 1]
            row = dict(
                start=start,
                locator=name,
                method=method,
                n=len(e),
                gain=(true_a[big] * acc[big]).sum() / (true_a[big] ** 2).sum(),
            )
            for k, q in [
                ("x", e[:, 1]),
                ("v", (e[:, 2] - e[:, 0]) / 2),
                ("a", acc - true_a),
                ("high_a", (acc - true_a)[big]),
            ]:
                row[k], row[k + "99"] = np.percentile(
                    np.linalg.norm(q, axis=1), [50, 99]
                )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(root / f"joint{start}.csv", index=False)
    print(df.round(4).to_string(index=False), flush=True)


def jet(root):
    groups = {}
    for seq in [6, 7]:
        g, data, cs, cp = extract(root, seq, raw=True)
        tr, t = g.track.values, g.t.values
        j = np.flatnonzero((tr[:-4] == tr[4:]) & (t[4:] - t[:-4] == 4)) + 2
        ix = j[:, None] + np.arange(-2, 3)
        cams = [cs[i] for i in [0, 1, 3]]
        results = {}
        for name in ["stored", "radial", "log3"]:
            uv = data[name][:, :3]
            x = reconstruct(uv, cams, cp)
            p = project_pixels(x, cs[2], cp)
            z = {
                "quad": Q[0] @ x[ix],
                "joint": center(x, uv[:, :, None, :], cams, cp, ix, 0.6)[:, 0],
            }
            z["relative"] = center(x, uv[:, :, None, :], cams, cp, ix, 0.6, True)[:, 0]
            if name == "stored":
                z["mix"] = center(
                    x, np.stack([uv, data["radial"][:, :3]], 2), cams, cp, ix, 0.6
                )[:, 0]
            results[name] = (
                x,
                p,
                {k: (v, project_pixels(v, cs[2], cp)) for k, v in z.items()},
            )
        groups[seq] = results, data["stored"][:, 3], tr[j], j
    rows = []
    for seq, (results, y, tracks, j) in groups.items():
        train, ref, _, _ = groups[13 - seq]
        for name, (x, p, z) in results.items():
            a, b, _ = train[name]
            # Identical correction across estimators within a locator.
            corr = polynomial(a, ref - b, x[j])
            for method, (v, pix) in z.items():
                raw = np.linalg.norm(y[j] - pix, axis=1)
                err = np.linalg.norm(y[j] - pix - corr, axis=1)
                if method == "quad":
                    base = err
                per = pd.DataFrame(dict(base=base, err=err)).groupby(tracks).median()
                delta = (per.err - per.base).values
                ci = np.percentile(
                    np.median(
                        np.random.default_rng(11).choice(delta, (3000, len(delta))), 1
                    ),
                    [2.5, 97.5],
                )
                rows.append(
                    dict(
                        seq=seq,
                        locator=name,
                        method=method,
                        n=len(err),
                        raw=np.median(raw),
                        med=np.median(err),
                        p90=np.percentile(err, 90),
                        p99=np.percentile(err, 99),
                        wins=sum(delta < 0),
                        tracks=len(delta),
                        change=np.median(delta),
                        lo=ci[0],
                        hi=ci[1],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(root / "jointjet.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "jet":
        jet(root)
    else:
        synthetic(root, int(sys.argv[2]))
