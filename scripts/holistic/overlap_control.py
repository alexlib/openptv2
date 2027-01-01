"""Matched two-spot and single-spot controls through the compiled detector."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .shared_peak import supports
from .stream_peaks import Raster, points


def run(root):
    n = 4096
    rng = np.random.default_rng(18)
    detector = Raster(root.parent / "loc_all/peaks.so", 1024, 1024, 50, 20)
    a = rng.uniform(7.5, 8.5, (n, 2))
    angle = rng.uniform(0, 2 * np.pi, n)
    axis = np.stack([np.cos(angle), np.sin(angle)], 1)
    sigma = rng.uniform(0.7, 1.1, (n, 1, 1))
    weight = rng.uniform(0.25, 0.75, (n, 1, 1))
    power = rng.uniform(160, 235, (n, 1, 1))
    grid = np.stack(np.meshgrid(np.arange(16) + 0.5, np.arange(16) + 0.5), -1)
    noise = rng.normal(5, 1.5, (n, 16, 16))
    err = rng.normal(size=(n, 2))
    guess = rng.normal(size=(n, 2)) * 0.08

    def spot(p):
        return np.exp(-((grid - p[:, None, None, :]) ** 2).sum(-1) / (2 * sigma**2))

    for distance in [0.4, 0.8, 1.2, 1.6]:
        b = a + distance * axis
        for case in ["single", "overlap"]:
            image = (
                spot(a)
                if case == "single"
                else (1 - weight) * spot(a) + weight * spot(b)
            )
            tiles = np.clip(np.rint(noise + power * image), 0, 255).astype(np.uint8)
            detector.push(
                tiles.reshape(64, 64, 16, 16)
                .transpose(0, 2, 1, 3)
                .reshape(1024, 1024)
                .copy()
            )
            rec, lost = detector.finish()
            assert lost == 0
            xy = points(rec)
            i = (xy[:, 0] // 16 + 64 * (xy[:, 1] // 16)).astype(int)
            one = np.bincount(i, minlength=n)[i] == 1
            peak = xy[one] % 16
            ix = i[one]
            pred = b[ix] + guess[ix]
            close = np.linalg.norm(peak - pred, axis=1) < 1
            for sd in [0.05, 0.2]:
                vote = supports(pred, a[ix] + sd * err[ix], peak)
                yield dict(
                    distance=distance,
                    case=case,
                    owner_noise=sd,
                    tiles=n,
                    single_peak=len(ix),
                    close=close.sum(),
                    support=vote.sum(),
                )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    pd.DataFrame(run(root)).to_csv(root / "control.csv", index=False)
