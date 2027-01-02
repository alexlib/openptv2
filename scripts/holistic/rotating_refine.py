"""Conditional held-camera test of residual sharing through the 3D projection Jacobian."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters

from .motion_stereo import jacobian
from .stream_stereo import exclusive


def refine(j, residual, omit, ridge):
    """Estimate displacements in mm using only other cameras at this instant."""
    good = np.isfinite(residual[..., 0])
    good[:, omit] = False
    a = np.where(good[..., None, None], j, 0.0).reshape(len(j), -1, 3)
    y = np.where(good[..., None], residual, 0.0).reshape(len(j), -1, 1)
    at = a.transpose(0, 2, 1)
    step = np.linalg.solve(at @ a + ridge * np.eye(3), at @ y)
    return np.where((good.sum(1) >= 2)[:, None], (j[:, omit] @ step)[:, :, 0], 0.0)


def pool(j, r, omit, ridge):
    """One regularized translation across the gap, scored in the unused view."""
    good = np.isfinite(r[..., 0])
    good[:, :, omit] = False
    a = np.where(good[..., None, None], j, 0.0).reshape(len(j), -1, 3)
    y = np.where(good[..., None], r, 0.0).reshape(len(j), -1, 1)
    at = a.transpose(0, 2, 1)
    shift = np.linalg.solve(at @ a + ridge * np.eye(3), at @ y)
    return np.where(
        (good.any(1).sum(1) >= 2)[:, None, None],
        (j[:, :, omit] @ shift[:, None])[..., 0],
        0.0,
    )


def trial(path, cp, cs):
    with np.load(path) as f:
        data = dict(f)
    x = data["x"]
    px = data["px"] + data["local"][:, None]
    seq = int(path.stem.split("_")[0].replace("test", "").replace("extra", ""))
    rows = []
    jac = np.stack([jacobian(z, cs, cp) for z in x.transpose(1, 0, 2)], 1)
    residual = np.full_like(px, np.nan)
    for t in range(x.shape[1]):
        for c in range(4):
            uv = data[f"p{t}_{c}"]
            i, k = exclusive(px[:, t, c], uv, 0.75).T
            residual[i, t, c] = uv[k] - px[i, t, c]
    for c in range(4):
        for mode, ridge in [
            ("local", 0),
            ("instant", 100),
            ("instant", 1000),
            ("instant", 4000),
            ("pool", 1000),
            ("pool", 4000),
            ("pool", 12000),
        ]:
            estimates = px[:, :, c].copy()
            if mode == "pool":
                estimates += pool(jac, residual, c, ridge)
            for t in range(x.shape[1]):
                uv = data[f"p{t}_{c}"]
                guess = estimates[:, t]
                if mode == "instant":
                    guess += refine(jac[:, t], residual[:, t], c, ridge)
                i, k = exclusive(guess, uv, 1.5).T
                d = np.full(len(x), 1.5)
                d[i] = np.linalg.norm(guess[i] - uv[k], axis=1)
                rows.append(
                    dict(
                        seq=seq,
                        window=path.stem,
                        t=t,
                        omit=c,
                        mode=mode,
                        ridge=ridge,
                        n=len(x),
                        tight=(d < 0.5).sum(),
                        wide=len(i),
                        cost=d.sum(),
                    )
                )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    cp, _, cs, _ = load_parameters(
        root.parent / "jet_cal/conventional/parameters_Run1.yaml"
    )
    df = pd.DataFrame(
        [
            row
            for pattern in ("test*.npz", "extra*.npz")
            for path in sorted(root.glob(pattern))
            for row in trial(path, cp, cs)
        ]
    )
    df.to_csv(root / "rotate.csv", index=False)
    print(df.groupby(["seq", "mode", "ridge"])[["n", "tight", "wide", "cost"]].sum())
