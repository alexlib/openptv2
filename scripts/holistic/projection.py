"""Fixed four-camera forward model using OpenPTV calibration and refraction."""

from pathlib import Path

import numpy as np
import yaml

from openptv2.calibration import Calibration
from openptv2.loco import project_pixels
from openptv2.pipeline.ptv import _populate_cpar


def fit(run_dir: Path, xyz, pixels):
    """Load the rig without estimating any parameters from observations.

    The xyz and pixels arguments are accepted for compatibility with fitted
    models. Neither is used, so held-out and development data cannot affect
    the projection. Input is (n, 3) in mm, output (n, 4, 2) in OpenPTV local
    pixel coordinates, with pixel centres at index + 0.5. No clipping.
    """
    run_dir = Path(run_dir)
    config = run_dir / "parameters_Run1.yaml"
    if not config.exists():
        config = run_dir / "parameters_Run2.yaml"
    ptv = yaml.safe_load(config.read_text())["ptv"]
    if len(ptv["img_cal"]) != 4:
        raise ValueError("Expected four calibration files")
    control = _populate_cpar(ptv, 4)
    cameras = []
    for name in ptv["img_cal"]:
        ori = run_dir / (name + ".ori")
        add = run_dir / (name + ".addpar")
        if not add.is_file():
            raise FileNotFoundError(add)
        cameras.append(Calibration.from_file(str(ori), str(add)))

    def project(points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected an (n, 3) array in mm")
        out = np.full((len(points), 4, 2), np.nan)
        finite = np.isfinite(points).all(axis=1)
        if finite.any():
            valid = points[finite]
            for cam, calibration in enumerate(cameras):
                out[finite, cam] = project_pixels(valid, calibration, control)
        return out

    return project
