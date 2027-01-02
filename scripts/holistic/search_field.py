"""Robust polynomial correction of search centers, leaving 3D calibration intact."""

from itertools import combinations_with_replacement

import numpy as np


def design(x, degree):
    cols = [np.ones(len(x))]
    for n in range(1, degree + 1):
        for ix in combinations_with_replacement(range(x.shape[1]), n):
            cols.append(x[:, ix].prod(1))
    return np.column_stack(cols)


def fit(x, r, degree=2):
    ok = np.isfinite(r).all(1)
    x, r = x[ok], r[ok]
    mu = x.mean(0)
    sigma = x.std(0).clip(min=1e-6)
    a = design((x - mu) / sigma, degree)
    if len(a) < 2 * a.shape[1]:
        raise ValueError("insufficient observations")
    w = np.ones((len(a), 1))
    for _ in range(4):
        coef = np.linalg.lstsq(a * w, r * w, rcond=None)[0]
        w = np.sqrt(
            0.2 / np.linalg.norm(r - a @ coef, axis=1, keepdims=True).clip(min=0.2)
        )
    return mu, sigma, coef, degree


def apply(model, x):
    mu, sigma, coef, degree = model
    y = design((x - mu) / sigma, degree) @ coef
    return y / np.maximum(1, np.linalg.norm(y, axis=1, keepdims=True) / 1.5)
