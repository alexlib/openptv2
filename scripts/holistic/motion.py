"""Paired test_STB diagnostic. Run python -m scripts.holistic.motion FOLDER.

FOLDER is the OpenLPT ConvergeTrack folder. No smoothing or interpolation.
For centre t, first differences use (x[t+1]-x[t-1])/2 and second differences
use x[t-1]-2*x[t]+x[t+1] for truth and both reconstructions. These are
discrete differences, not independent measurements of physical derivatives.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import comparison
from .metrics import _match, _ratio, _summary


def _support(window, f, pos, centres, tol):
    track = np.full(len(f), -1, dtype=np.int64)
    xyz = np.full_like(pos, np.nan, dtype=float)
    for t, (ids, p) in window.items():
        rows = np.flatnonzero(f == t)
        match = _match(p, pos[rows], tol)
        valid = match >= 0
        assigned = rows[match[valid]]
        track[assigned] = ids[valid]
        xyz[assigned] = p[valid]
    good = (
        (track[centres] >= 0)
        & (track[centres - 1] == track[centres])
        & (track[centres + 1] == track[centres])
    )
    return good, xyz


def _differences(x, i):
    return (x[i], (x[i + 1] - x[i - 1]) / 2, x[i - 1] - 2 * x[i] + x[i + 1])


def _norm(v):
    return np.linalg.norm(v, axis=1)


def compare(baseline, candidate, truth, tol=0.03):
    """Compare full zero-based runs on identical correctly recovered triples.

    Truth follows comparison.truth() and is one-based. Position errors are
    evaluated at the centre of each common triple, once. Full-run length
    filtering and scoring times follow comparison.score. Ties in error count
    as neither wins nor losses. Results are descriptive, since triples overlap.
    """
    a, b = comparison._window(baseline), comparison._window(candidate)
    row = np.flatnonzero((truth["frame"] >= min(a)) & (truth["frame"] <= max(a)))
    row = row[np.lexsort((truth["frame"][row], truth["particle_id"][row]))]
    f = truth["frame"][row]
    pid = truth["particle_id"][row]
    pos = truth["pos_mm"][row].astype(float, copy=False)
    if np.any((np.diff(f) == 0) & (pid[1:] == pid[:-1])):
        raise ValueError("Duplicate truth identity within frame")
    contiguous = (np.diff(f) == 1) & (pid[1:] == pid[:-1])
    centres = np.flatnonzero(contiguous[:-1] & contiguous[1:]) + 1
    ga, xa = _support(a, f, pos, centres, tol)
    gb, xb = _support(b, f, pos, centres, tol)
    both = ga & gb
    i = centres[both]
    result = dict(
        tolerance_mm=tol,
        eligible_triples=len(centres),
        baseline_triples=int(ga.sum()),
        candidate_triples=int(gb.sum()),
        common_triples=len(i),
        baseline_only=int((ga & ~gb).sum()),
        candidate_only=int((gb & ~ga).sum()),
        neither=int((~ga & ~gb).sum()),
    )
    names = ("position_mm", "velocity_mm_per_frame", "acceleration_mm_per_frame2")
    for name, y, u, v in zip(
        names, _differences(pos, i), _differences(xa, i), _differences(xb, i)
    ):
        left, right = _norm(u - y), _norm(v - y)
        result[name] = dict(
            baseline_error=_summary(left),
            candidate_error=_summary(right),
            candidate_wins=int(np.sum(right < left)),
            ties=int(np.sum(right == left)),
            median_paired_error_change=float(np.median(right - left))
            if len(i)
            else None,
        )
    all_acc = _norm(_differences(pos, centres)[2])

    def p99(values):
        return float(np.percentile(values, 99)) if len(values) else None

    threshold = p99(all_acc)
    tail = all_acc >= threshold if len(all_acc) else np.empty(0, bool)
    common = p99(all_acc[both])
    result["acceleration_tail"] = dict(
        eligible_p99=threshold,
        common_truth_p99=common,
        baseline_p99=p99(_norm(_differences(xa, i)[2])),
        candidate_p99=p99(_norm(_differences(xb, i)[2])),
        eligible_tail=int(tail.sum()),
        baseline_tail_recall=_ratio((ga & tail).sum(), tail.sum()),
        candidate_tail_recall=_ratio((gb & tail).sum(), tail.sum()),
        common_tail=int((tail & both).sum()),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    left = comparison.lpt(args.folder)
    right = comparison.stored(comparison.CASE / "res/run_band_holistic.zarr")
    out = compare(left, right, comparison.truth())
    print(
        json.dumps(
            dict(baseline="OpenLPT", candidate="run_band_holistic", **out),
            indent=2,
            allow_nan=False,
        )
    )
