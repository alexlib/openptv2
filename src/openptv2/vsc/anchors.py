"""The calibration target as an anchor of the correction, and as its independent check.

The tracers give consistency between the cameras, never the frame (``docs/vsc-disparity-and-3d.md``); the
calibration block does: its points have known positions. ``vsc.correct.correct_with_fixed_points`` fits them
together with the particles. Points left out of the fit are an independent test: their reprojection and,
for points seen by three cameras or more, their triangulated position against the known one.

    anchors = find_anchors(experiment_folder, cals, cpar)      # the block's dots found in the calibration images
    anchors.per_camera(mask)                                     # what ``correct_with_fixed_points(anchors=...)`` takes
    block_scores(anchors, held_out, cals, cpar, vpar)            # reprojection and 3D error of the left-out points
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.algorithms.constants import COORD_UNUSED
from openptv2.loco import pixels_to_flat, project_pixels


@dataclass
class Anchors:
    """Points of known position and where each camera saw them: ``xyz`` (M, 3) [mm], ``obs`` (M, C, 2) [px],
    NaN where a camera did not see a point."""

    xyz: np.ndarray
    obs: np.ndarray

    def __len__(self) -> int:
        return len(self.xyz)

    def per_camera(self, mask: np.ndarray | None = None) -> list:
        """``[(xyz_c, pixels_c), ...]`` of the points in ``mask`` (default all) that camera ``c`` saw."""
        keep = np.ones(len(self), bool) if mask is None else np.asarray(mask, bool)
        out = []
        for c in range(self.obs.shape[1]):
            seen = keep & np.isfinite(self.obs[:, c, 0])
            out.append((self.xyz[seen], self.obs[seen, c]))
        return out

    def depth_ratio(self) -> float:
        """The thinnest extent of the cloud of points over its widest (0: all in one plane)."""
        s = np.linalg.svd(self.xyz - self.xyz.mean(axis=0), compute_uv=False)
        return float(s[-1] / s[0]) if s[0] > 0 else 0.0

    def folds(self, n: int, seed: int = 0) -> np.ndarray:
        """A random fold number (0..n-1) for every point: whole points are left out, in every camera."""
        return np.random.default_rng(seed).permutation(len(self)) % n


#: below this the block is too flat to say where the volume is in depth: the joint fit stops helping or does harm
MIN_DEPTH_RATIO = 0.15
#: below this many points the block is a weak frame (warned, not refused: it still beats no block)
FEW_POINTS = 40


@dataclass
class BlockScore:
    residual_px: float  # median reprojection error of the points' observations
    error_um: float  # RMS 3D error of the points seen by three cameras or more, NaN if there are none
    n_points: int  # how many points the 3D error is from


def block_scores(anchors: Anchors, mask: np.ndarray, cals: list, cpar: Any, vpar: Any) -> BlockScore:
    """How well ``cals`` place the points of ``anchors`` in ``mask`` (points the fit did not use)."""
    from openptv2.orientation import point_positions

    idx = np.flatnonzero(mask)
    residual: list[float] = []
    errors: list[float] = []
    for i in idx:
        seen = np.isfinite(anchors.obs[i, :, 0])
        for c in np.flatnonzero(seen):
            proj = project_pixels(anchors.xyz[i][None], cals[c], cpar)[0]
            residual.append(float(np.linalg.norm(anchors.obs[i, c] - proj)))
        if seen.sum() >= 3:
            flat = np.full((1, len(cals), 2), COORD_UNUSED)
            for c in np.flatnonzero(seen):
                flat[0, c] = pixels_to_flat(anchors.obs[i, c][None], cals[c], cpar)[0]
            found = np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)[0]
            errors.append(1e3 * float(np.linalg.norm(found - anchors.xyz[i])))
    return BlockScore(float(np.median(residual)) if residual else float("nan"),
                      float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan"), len(errors))


def find_anchors(base: str | Path, cals: list, cpar: Any, *, eps: int = 15, max_px: float = 3.0) -> Anchors | None:
    """The calibration block's points, detected in the calibration images of the experiment folder ``base`` and
    paired with the known coordinates (``sortgrid``, the current cameras); None if the folder has none."""
    from openptv2.selfcal import known_body_from_calibration

    try:
        body = known_body_from_calibration(Path(base), cals, cpar, eps=eps, min_cams=2, max_px=max_px)
    except Exception:  # no calibration images or calblock: the correction then has no anchor
        return None
    if len(body.xyz) < 10:
        return None
    return Anchors(np.asarray(body.xyz, float), np.asarray(body.obs_px, float))
