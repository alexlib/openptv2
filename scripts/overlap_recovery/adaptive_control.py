"""Fixed chord-length control on fresh windows of the same WP recordings.

python -m scripts.overlap_recovery.adaptive_control ~/Downloads/HiDImaging/CompleteTest
The 47-frame windows exclude both earlier real_control samples. Background
estimation and the continuous-track selection rule are unchanged.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .real_control import centroids, inputs, long_prediction, traces

# Shift 1800, 3400 and 3950 to avoid earlier short/long windows.
CENTRES = (1000, 1400, 1780, 2400, 2700, 3000, 3390, 3700, 3940, 4700)


def blend(line, cubic, displacement):
    d2 = np.sum(displacement**2, axis=-1, keepdims=True)
    return line + (d2 / (d2 + 36.0)) * (cubic - line)


def paired(chains, half):
    m = len(chains) // 2
    keep, pred = long_prediction(chains, half)
    delta = chains[m + half, keep] - chains[m - half, keep]
    line, cubic = pred[:, 0], pred[:, 2]
    fitted = np.stack([line, cubic, blend(line, cubic, delta)], axis=1)
    errors = np.linalg.norm(fitted - chains[m, keep, None, :], axis=2)
    fast = np.linalg.norm(delta, axis=1) >= half
    return {"all": errors, "slow": errors[~fast], "fast": errors[fast]}


def stats(errors):
    if len(errors) == 0:
        return dict(n=0, median=None, p90=None, wins=[0, 0], losses=[0, 0])
    med, tail = np.percentile(errors, [50, 90], axis=0)
    diff = errors[:, 2:] - errors[:, :2]
    return dict(
        n=len(errors),
        median=med.tolist(),
        p90=tail.tolist(),
        wins=(diff < 0).sum(axis=0).tolist(),
        losses=(diff > 0).sum(axis=0).tolist(),
    )


def collect(batch):
    windows = {m: stats(errors) for m, errors in batch.items()}

    def wins(metric):
        scores = np.array([r[metric] for r in windows.values() if r["n"]])
        scores = scores.reshape(-1, 3)
        better = scores[:, 2:] < scores[:, :2]
        return [*better.sum(axis=0).tolist(), int(better.all(axis=1).sum())]

    return dict(
        eligible_windows=sum(r["n"] > 0 for r in windows.values()),
        pooled=stats(np.concatenate(list(batch.values()))),
        median_window_wins=wins("median"),
        p90_window_wins=wins("p90"),
        windows=windows,
    )


def study(img_dir):
    read, bg = inputs(img_dir)
    groups = {span: {k: {} for k in ("all", "slow", "fast")} for span in (6, 18, 36)}
    anchors = {}
    for m in CENTRES:
        chains = traces([centroids(read(t), bg) for t in range(m - 23, m + 24)])
        anchors[m] = chains.shape[1]
        for span, group in groups.items():
            for k, errors in paired(chains, span // 2).items():
                group[k][m] = errors
    return dict(
        anchors=anchors,
        spans={
            span: {k: collect(v) for k, v in group.items()}
            for span, group in groups.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = dict(
        methods=["linear", "cubic", "adapted"],
        adaptation="Fraction D²/(D²+36) of cubic correction, D = endpoint displacement in pixels.",
        reference="Matched 2D chains. Evaluation conditioned on visibility and pairing. No identity truth.",
        units="Median and p90 Euclidean midpoint error in pixels. Fast chord speed >= 0.5 px/frame.",
        counts="Paired wins/losses of adapted vs [linear,cubic], ties excluded. Window wins vs [linear,cubic,both].",
        runs={wp: study(args.root / wp / "test/img") for wp in ("wp1", "wp2")},
    )
    print(json.dumps(output, allow_nan=False, indent=2))
