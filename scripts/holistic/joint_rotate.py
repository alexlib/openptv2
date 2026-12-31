"""Rotate the held-out camera on four-view tracked jet observations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .joint_center import Q, center
from .localize_jet import observations
from .volume_field import polynomial, reconstruct


def run(root):
    rows = []
    for seq in [6, 7]:
        t, tr, parts, order, cs, cp = observations(root, seq)
        train = t <= 48
        test = (t >= 53) & ~np.isin(tr, tr[train])
        j = np.flatnonzero(test[:-4] & (tr[:-4] == tr[4:]) & (t[4:] - t[:-4] == 4)) + 2
        ix = j[:, None] + np.arange(-2, 3)
        uv = {
            k: np.concatenate([a[k] for a in parts])[order]
            for k in ["stored", "radial"]
        }
        for c in range(4):
            kept = [i for i in range(4) if i != c]
            cams = [cs[i] for i in kept]
            y = uv["stored"][:, c]
            for name in uv:
                v = uv[name][:, kept]
                x = reconstruct(v, cams, cp)
                pred = project_pixels(x, cs[c], cp)
                corr = polynomial(x[train], (y - pred)[train], x[j])
                z = {"quad": Q[0] @ x[ix]}
                for mode in ["joint", "relative"]:
                    fit = center(
                        x, v[:, :, None, :], cams, cp, ix, 0.6, mode == "relative"
                    )
                    rev = center(
                        x,
                        v[:, :, None, :],
                        cams,
                        cp,
                        ix[:, ::-1],
                        0.6,
                        mode == "relative",
                    )
                    np.testing.assert_allclose(
                        fit,
                        rev * np.array([1, -1, 1])[None, :, None],
                        atol=1e-9,
                        rtol=0,
                    )
                    z[mode] = fit[:, 0]
                for method, pos in z.items():
                    e = np.linalg.norm(
                        y[j] - project_pixels(pos, cs[c], cp) - corr, axis=1
                    )
                    rows.append(
                        dict(
                            seq=seq,
                            cam=c,
                            locator=name,
                            method=method,
                            n=len(e),
                            tracks=len(set(tr[j])),
                            med=np.median(e),
                            p90=np.percentile(e, 90),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(root / "rotate.csv", index=False)
    print(
        df.pivot(
            index=["seq", "cam", "locator", "n", "tracks"],
            columns="method",
            values="med",
        ).round(4)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
