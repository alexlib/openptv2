"""Rank competing complete pairings by a six-position fit across a gap."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .crossing_trial import scene


def scores(points, times, cubic=False):
    # points shape (hypotheses, six times, xyz). Penalize excessive curvature.
    design = np.stack([np.ones(6), times, 0.5 * times**2], axis=1)
    penalty = [0, 0, 2.5**2]
    if cubic:
        design = np.column_stack([design, times**3 / 6])
        penalty.append(6.25**2)
    coeff = np.linalg.solve(design.T @ design + np.diag(penalty), design.T)
    residual = points - (design @ coeff) @ points
    regularizer = ((coeff @ points) ** 2 * np.array(penalty)[None, :, None]).sum((1, 2))
    return (residual**2).sum((1, 2)) + regularizer


def pair_scores(x):
    times = np.array([0, 1, 2, len(x) - 3, len(x) - 2, len(x) - 1]) - (len(x) - 1) / 2
    obs = np.stack([*x[:3], *x[-3:]], axis=1)
    results = []
    for flip in (0, 1):
        p = obs.copy()
        p[:, 3:] = obs[np.arange(len(obs)) ^ flip, 3:]
        left = (p[:, 2] - p[:, 0]) / 2
        right = (p[:, 5] - p[:, 3]) / 2
        dt = times[3] - times[2]
        delta = p[:, 3] - p[:, 2] - 0.5 * dt * (left + right)
        curved = np.sqrt(
            (delta**2).sum(1) + (0.25 * dt) ** 2 * ((left - right) ** 2).sum(1)
        )
        results.append(
            np.stack([curved, scores(p, times), scores(p, times, True)])
            .reshape(3, -1, 2)
            .sum(-1)
        )
    return results[1] - results[0]


def run():
    for seed in (31415, 27182):
        for missing in (1, 2, 4):
            for noise in (0.001, 0.005):
                for accel in (0.0, 0.002):
                    x, _ = scene(missing, noise, accel, seed)
                    for kind in ("quadratic", "jerk"):
                        if kind == "jerk":
                            jerk = (
                                np.random.default_rng(seed + 8).normal(size=x[0].shape)
                                * 0.0008
                            )
                            x = [
                                v + jerk * ((t - (len(x) - 1) / 2) ** 3 / 6)
                                if len(v)
                                else v
                                for t, v in enumerate(x)
                            ]
                        for mode, diff in zip(
                            ("curved", "fit", "cubic"), pair_scores(x), strict=True
                        ):
                            for count in (250, 350, 500):
                                accepted = diff[np.argsort(-abs(diff))[:count]]
                                yield dict(
                                    seed=seed,
                                    missing=missing,
                                    noise=noise,
                                    acceleration=accel,
                                    kind=kind,
                                    mode=mode,
                                    pairs=count,
                                    wrong=int((accepted < 0).sum()),
                                    ties=int((accepted == 0).sum()),
                                )


if __name__ == "__main__":
    pd.DataFrame(run()).to_csv(Path(sys.argv[1]) / "fit.csv", index=False)
