"""Predict hidden midpoint observations on already linked nine-frame tracks.

Reproduce with python -m scripts.holistic.real_check --save
from the worktree root. By default the CLI prints one JSON record per line.
The 50% blend and strength sweep are exploratory follow-ups on the same
windows as the original strength 2 fit. A blend averages predicted 3D
positions before projection. All percentiles pool valid camera observations.
The stored links are fixed and may depend on midpoint detections. This tests
conditional interpolation, not blind identity recovery or 3D accuracy.

On the recorded WP1 and WP2 samples, the default joint fit reduced median
error but increased both the 90th and 95th percentiles versus linear.
Blending reduced the tail penalty. No tested strength removed it in the
pooled experimental results. Among 3,407 real views, 139 linear, 200 joint
and 174 blended predictions exceeded 0.5 px at strength 2. The synthetic
joint fit improved the 90th percentile but worsened the 95th. None of the
selected input chains shared an identical camera centroid at the same time,
so this comparison tests temporal multi-view fitting alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.overlap_recovery import experimental, reference

from .joint import measurements, optimize
from .projection import fit

STRENGTHS = (0.5, 1.0, 2.0, 4.0, 8.0)


def _window(loader, run_dir, center, limit):
    frames = range(center - 4, center + 5)
    xyz, edges, pixels = loader(run_dir, frames.start, frames.stop - 1)
    step = {(t, i): j for t, i, _, j in edges}
    chains = []
    for start in range(len(xyz[frames.start])):
        chain = [start]
        for t in frames[:-1]:
            j = step.get((t, chain[-1]))
            if j is None:
                break
            chain.append(j)
        if len(chain) == len(frames):
            chains.append(chain)
    if not chains:
        raise ValueError(f"No complete chains around frame {center}")
    rng = np.random.default_rng(center)
    idx = rng.choice(len(chains), size=min(limit, len(chains)), replace=False)
    rows = np.asarray(chains)[idx].T
    x = np.stack([xyz[t][r] for t, r in zip(frames, rows)], axis=1).astype(float)
    uv = np.stack([pixels[t][r] for t, r in zip(frames, rows)], axis=1).astype(float)
    target = uv[:, 4].copy()
    uv[:, 4] = np.nan
    x[:, 4] = (x[:, 3] + x[:, 5]) / 2
    return x, uv, target, len(chains)


def _errors(project, x, uv, target):
    outside = np.arange(-4, 5) != 0
    design = np.vander(np.arange(-4, 5)[outside], 4, increasing=True)
    weights = np.linalg.pinv(design)[0]
    # Same second-difference strength in mm, assuming each available
    # camera contributes one isotropic position observation.
    w = np.isfinite(uv).all(axis=-1).sum(axis=2)[:, :, None]
    d2 = np.diff(np.eye(9), n=2, axis=0)
    smooth = np.linalg.solve(w * np.eye(9) + 4 * (d2.T @ d2), w * x)
    predictions = {
        "smooth": smooth[:, 4],
        "linear": x[:, 4].copy(),
        "cubic": np.einsum("t,ntd->nd", weights, x[:, outside]),
    }
    for strength in STRENGTHS:
        suffix = "" if strength == 2.0 else f"_s{strength:g}"
        joint = optimize(x, uv, project, strength=strength, coupled=True)[:, 4]
        predictions["joint" + suffix] = joint
        predictions["blend" + suffix] = 0.5 * (joint + predictions["linear"])
    observed = np.isfinite(target).all(axis=-1)
    errors = {}
    for name, midpoint in predictions.items():
        distances = np.linalg.norm(project(midpoint) - target, axis=-1)[observed]
        if not len(distances) or not np.isfinite(distances).all():
            raise ValueError(f"Invalid predictions for {name}")
        errors[name] = distances
    return errors


def _summary(errors):
    return {
        name: dict(
            views=len(e),
            median_px=float(np.median(e)),
            p90_px=float(np.percentile(e, 90)),
            p95_px=float(np.percentile(e, 95)),
            p99_px=float(np.percentile(e, 99)),
            above_half_px=int(np.count_nonzero(e > 0.5)),
        )
        for name, e in errors.items()
    }


def evaluate(root, limit=150):
    for label, run, loader, centers in [
        (
            "synthetic",
            "Synthetic-CompleteTest/syn1",
            reference.load_reference,
            (150, 250, 350),
        ),
        ("wp1", "CompleteTest/wp1", experimental.load, (150, 2150, 4150)),
        ("wp2", "CompleteTest/wp2", experimental.load, (150, 2150, 4150)),
    ]:
        path = root / run / "test"
        project = fit(path, None, None)
        pool = []
        n = eligible = repeats = 0
        for center in centers:
            x, uv, target, count = _window(loader, path, center, limit)
            errors = _errors(project, x, uv, target)

            duplicate = int(
                np.isfinite(uv).all(axis=-1).sum() - len(measurements(uv, True)[1])
            )
            repeats += duplicate
            pool.append(errors)
            n += len(x)
            eligible += count
            yield dict(
                dataset=label,
                center=center,
                eligible=count,
                chains=len(x),
                repeated_centroids=duplicate,
                scores=_summary(errors),
            )
        pooled = {k: np.concatenate([e[k] for e in pool]) for k in pool[0]}
        yield dict(
            dataset=label,
            center=None,
            eligible=eligible,
            chains=n,
            repeated_centroids=repeats,
            scores=_summary(pooled),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path.home() / "Downloads/HiDImaging"
    )
    parser.add_argument(
        "--save", action="store_true", help="Save the companion JSON file"
    )
    args = parser.parse_args()
    if args.save:
        report = dict(
            protocol="Fixed complete nine-frame chains. Hide all midpoint views and replace midpoint xyz with linear interpolation. Draw 150 chains per window without replacement, seeded by center frame.",
            methods="Joint fits use the indicated strength, default 2. Blend averages linear and joint in 3D. Smooth uses view-count-weighted positions with second-difference strength 2. Cubic fits the eight visible positions.",
            limitations="Conditional prediction on already linked chains. Percentiles pool observed camera views. The sweep and blend reuse the initial test windows and are exploratory.",
            strengths=STRENGTHS,
            results=list(evaluate(args.root)),
        )
        Path(__file__).with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    else:
        for result in evaluate(args.root):
            print(json.dumps(result), flush=True)
