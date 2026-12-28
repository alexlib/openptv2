"""Oracle two-tracer centroid stress test, using a real camera model.

The simulated instrument returns one shared centroid for a projected
separation <= 1.8 px. Each retained pair must have exactly two clean cameras
at every frame. Identities, shared membership and noisy initial 3D knots
are supplied. This tests position estimation, not discovery or association.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .joint import optimize


def observe(pixels, flux, noise, rng):
    """One noise draw per measured centroid, with known positive flux."""
    shared = np.linalg.norm(pixels[1] - pixels[0], axis=-1) <= 1.8
    centre = np.average(pixels, axis=0, weights=flux)
    uv = pixels + rng.normal(0, noise, pixels.shape)
    uv[:, shared] = centre[shared] + rng.normal(0, noise, (shared.sum(), 2))
    return uv, shared


def trial(project, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(-8, 9)
    # Reject unsuitable geometries before adding any noise or fitting.
    for _ in range(100):
        centre = rng.uniform(-4, 4, 3) + t[:, None] * rng.uniform(-0.06, 0.06, 3)
        centre[:, 0] += 0.02 * np.sin(0.3 * t)
        sep = np.zeros_like(centre)
        sep[:, rng.integers(1, 3)] = 0.1 + 0.005 * np.sin(0.2 * t)
        sep[:, 0] = 0.016 * np.sin(0.3 * t + rng.uniform(0, 2 * np.pi))
        sep += rng.normal(0, 0.004, 3)
        truth = np.stack([centre - sep / 2, centre + sep / 2])
        pixels = project(truth.reshape(-1, 3)).reshape(2, len(t), 4, 2)
        if np.all(
            ((np.linalg.norm(pixels[1] - pixels[0], axis=-1) <= 1.8).sum(axis=1)) == 2
        ):
            break
    else:
        raise RuntimeError("No two-clean-view configuration")
    flux = np.array([1.0, rng.uniform(1.5, 3.0)])
    uv, shared = observe(pixels, flux, 0.06, rng)
    start = truth + rng.normal(0, 0.03, truth.shape)
    isolated = uv.copy()
    isolated[:, shared] = np.nan
    weights = np.broadcast_to(flux[:, None, None], uv.shape[:-1])
    errors = {}
    for name, data, coupled, brightness in [
        ("independent", uv, False, None),
        ("discard", isolated, False, None),
        ("equal", uv, True, None),
        ("known", uv, True, weights),
    ]:
        fit = optimize(
            start, data, project, strength=2.0, coupled=coupled, brightness=brightness
        )
        errors[name] = float(
            1000 * np.sqrt(np.mean(np.sum((fit - truth) ** 2, axis=-1)))
        )
    return dict(seed=seed, flux_ratio=float(flux[1]), rmse_um=errors)


def study(project):
    trials = [trial(project, seed) for seed in range(32)]
    methods = {
        k: np.array([v["rmse_um"][k] for v in trials]) for k in trials[0]["rmse_um"]
    }
    return dict(
        scope="Idealized centroids with known identities and membership. No raw-image detection or track assignment.",
        calibration="openptv_test_STB",
        frames_per_pair=17,
        clean_views_per_tracer_per_frame=2,
        threshold_px=1.8,
        noise_sd_px_per_axis=0.06,
        start_sd_mm_per_axis=0.03,
        strength=2.0,
        metric="3D Euclidean position RMSE per pair, micrometres",
        median={k: float(np.median(v)) for k, v in methods.items()},
        known_beats={
            k: int((methods["known"] < v).sum())
            for k, v in methods.items()
            if k != "known"
        },
        trials=trials,
    )


if __name__ == "__main__":
    from .projection import fit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", type=Path, help="OpenPTV calibration folder for test_STB"
    )
    print(
        json.dumps(
            study(fit(parser.parse_args().case, None, None)), indent=2, allow_nan=False
        )
    )
