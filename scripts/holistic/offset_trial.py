"""Compare stationary and drifting per-track offsets on fixed gap predictions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .field_trial import score


def corrections(err, gap):
    mask = np.isfinite(err[..., 0])
    count = mask.sum(1)
    centered = np.where((count >= 4)[:, None, :, None], err, 0.0)
    median = np.nanmedian(centered, axis=1)[:, None]
    t = np.arange(5.0) - (gap + 1) / 2 - 4
    t = np.r_[t, -t[::-1]][None, :, None, None]
    times = (np.arange(1, gap + 1) - (gap + 1) / 2)[None, :, None, None]
    out = {"local": median}
    for method in ["mean", "robust"]:
        delta = np.nan_to_num(err - median)
        if method == "robust":
            delta *= np.minimum(
                1, 0.25 / np.maximum(1e-8, np.linalg.norm(delta, axis=3, keepdims=True))
            )
        w = (mask & (count >= 4)[:, None, :])[..., None]
        avg = (w * delta).sum(1, keepdims=True) / w.sum(1, keepdims=True).clip(min=1)
        dt = t - (t * w).sum(1, keepdims=True) / w.sum(1, keepdims=True).clip(min=1)
        slope = (dt * w * delta).sum(1, keepdims=True) / (dt**2 * w).sum(
            1, keepdims=True
        ).clip(min=1)
        valid = ((mask[:, :5].sum(1) >= 2) & (mask[:, 5:].sum(1) >= 2))[
            :, None, :, None
        ]
        out[method] = median + avg
        out[method + "_trend"] = (
            median + avg + np.where(valid, slope * (times - (t - dt)[:, :1]), 0)
        )
    return out


def evaluate(root, pattern):
    rows = []
    for path in sorted(root.glob(pattern)):
        with np.load(path) as f:
            d = dict(f)
        px = d["px"]
        gap = px.shape[1]
        seq = int(path.stem.split("_")[0].replace("test", "").replace("extra", ""))
        variants = corrections(d["err"], gap)
        np.testing.assert_array_equal(d["local"], variants["local"][:, 0])
        rev = corrections(d["err"][:, ::-1], gap)
        for name, delta in variants.items():
            np.testing.assert_allclose(delta, rev[name][:, ::-1], atol=1e-12)
            rows.append(
                dict(
                    seq=seq,
                    window=path.stem,
                    n=len(px),
                    method=name,
                    **score(px + delta, d),
                )
            )
    df = pd.DataFrame(rows)
    print(
        df.groupby(["seq", "method"]).agg(
            {"n": "sum", "tight": "sum", "wide": "sum", "cost": "mean"}
        )
    )
    return df


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    pd.concat([evaluate(root, p) for p in ("extra*.npz", "test*.npz")]).to_csv(
        root / "trend.csv", index=False
    )
