"""Matched normal, brighter and overlapping spots with compact flank histories."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .appearance_trial import agreement
from .compact_signal import signal
from .shared_peak import supports
from .stream_peaks import Raster, points


def run(root):
    rng = np.random.default_rng(19)
    n = 4096
    detector = Raster(root.parent / "loc_all/peaks.so", 1024, 1024, 50, 20, wide=True)
    grid = np.stack(np.meshgrid(np.arange(16) + 0.5, np.arange(16) + 0.5), -1)
    a = rng.uniform(7.5, 8.5, (n, 2))
    direction = rng.uniform(0, 2 * np.pi, n)
    axis = np.stack([np.cos(direction), np.sin(direction)], 1)
    sigma = rng.uniform(0.7, 1.1, (n, 1, 1))
    p, q = rng.uniform(85, 155, (2, n, 1, 1))
    err = rng.normal(size=(n, 2))
    guess = rng.normal(size=(n, 2)) * 0.08

    def spot(x):
        return np.exp(-((grid - x[:, None, None, :]) ** 2).sum(-1) / (2 * sigma**2))

    def extract(tiles):
        image = (
            np.clip(np.rint(tiles), 0, 255)
            .astype(np.uint8)
            .reshape(64, 64, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(1024, 1024)
            .copy()
        )
        detector.push(image)
        rec, lost = detector.finish()
        assert not lost
        xy = points(rec, True)
        i = (xy[:, 0] // 16 + 64 * (xy[:, 1] // 16)).astype(int)
        one = np.bincount(i, minlength=n)[i] == 1
        data = np.full((n, 3), np.nan)
        data[i[one]] = np.column_stack([xy[one] % 16, signal(image, rec)[one]])
        return data

    def flank(power):
        return np.nanmedian(
            [
                extract(
                    spot(rng.uniform(7.5, 8.5, (n, 2)))
                    * power
                    * rng.lognormal(0, 0.12, (n, 1, 1))
                    + rng.normal(5, 1.5, (n, 16, 16))
                )[:, 2]
                for _ in range(4)
            ],
            axis=0,
        )

    owner = flank(p)
    second = flank(q)
    noise = rng.normal(5, 1.5, (n, 16, 16))
    gain = rng.lognormal(0, 0.12, (n, 1, 1))
    for sep in [0.4, 0.8, 1.2, 1.6]:
        b = a + axis * sep
        for case, tiles in [
            ("single", p * spot(a)),
            ("bright", (p + q) * spot(a)),
            ("overlap", p * spot(a) + q * spot(b)),
        ]:
            data = extract(noise + gain * tiles)
            valid = np.isfinite(data[:, 2])
            budget = agreement(data[:, 2], owner, second) > 0
            for sd in [0.05, 0.20]:
                geom = supports(b + guess, a + sd * err, data[:, :2])
                yield dict(
                    separation=sep,
                    case=case,
                    sd=sd,
                    n=n,
                    valid=valid.sum(),
                    geometry=geom.sum(),
                    budget=budget.sum(),
                    both=(geom & budget).sum(),
                )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    pd.DataFrame(run(root)).to_csv(root / "control.csv", index=False)
