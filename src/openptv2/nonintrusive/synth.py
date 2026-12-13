"""Realistic synthetic image generator and detector wrapper for non-intrusive calibration tests.

Uses :class:`openptv2.synthetic_rig.TruthRig` (exact 3-D Snell's law through
air + glass + fluid + lens distortion) to project 3-D particles/wands into
camera images, renders 8-bit grayscale frames with 2-D Gaussian PSFs matching
OpenPTV's ``+0.5`` centroid convention, and runs ``openptv2.segmentation.target_recognition``
so tests exercise the full image -> detection -> calibration loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2.algorithms.parameters import TargetPar
from openptv2.segmentation import target_recognition
from openptv2.synthetic_rig import TruthRig


@dataclass
class SyntheticSequence:
    """Rendered multi-camera synthetic sequence with ground truth."""

    images: np.ndarray  # (n_frames, n_cams, imy, imx) uint8
    truth_xyz: np.ndarray  # (n_frames, n_pts, 3) float
    truth_px: np.ndarray  # (n_frames, n_pts, n_cams, 2) float (NaN if out of view)
    rig: TruthRig


def render_gaussian_image(
    xy: np.ndarray,
    *,
    width: int,
    height: int,
    sigma: float | np.ndarray = 1.2,
    amplitude: float | np.ndarray = 220.0,
    background: float = 8.0,
    noise_std: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render an 8-bit grayscale image with 2-D Gaussian PSFs at ``xy`` (N, 2).

    Offsets centers by ``-0.5`` px in both axes so ``target_recognition``
    (which adds ``+0.5``) recovers the exact ``(x, y)`` coordinates.
    """
    img = np.full((height, width), background, dtype=np.float32)
    if noise_std > 0.0 and rng is not None:
        img += rng.normal(0.0, noise_std, size=(height, width)).astype(np.float32)

    xy_a = np.asarray(xy, float).reshape(-1, 2)
    sigmas = np.broadcast_to(np.asarray(sigma, float), (len(xy_a),))
    amps = np.broadcast_to(np.asarray(amplitude, float), (len(xy_a),))

    for (x, y), sig, amp in zip(xy_a, sigmas, amps):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        gx = x - 0.5
        gy = y - 0.5
        r = int(round(3.5 * sig)) + 1
        x0 = max(int(np.floor(gx - r)), 0)
        y0 = max(int(np.floor(gy - r)), 0)
        x1 = min(int(np.ceil(gx + r)), width - 1)
        y1 = min(int(np.ceil(gy + r)), height - 1)
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        d2 = (xx - gx) ** 2 + (yy - gy) ** 2
        vals = amp * np.exp(-d2 / (2.0 * sig * sig))
        patch = img[y0 : y1 + 1, x0 : x1 + 1]
        np.maximum(patch, vals + background, out=patch)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def generate_single_particle_sequence(
    rig: TruthRig,
    *,
    n_frames: int = 240,
    box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-35.0, 35.0),
        (-30.0, 30.0),
        (-25.0, 25.0),
    ),
    dropout_prob: float = 0.10,
    sigma: float = 1.3,
    amplitude: float = 220.0,
    noise_std: float = 2.0,
    seed: int = 42,
) -> SyntheticSequence:
    """Render a single bright particle sweeping a 3-D Lissajous + jitter path."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0 * np.pi, n_frames)
    cx = 0.5 * (box[0][0] + box[0][1])
    cy = 0.5 * (box[1][0] + box[1][1])
    cz = 0.5 * (box[2][0] + box[2][1])
    rx = 0.45 * (box[0][1] - box[0][0])
    ry = 0.45 * (box[1][1] - box[1][0])
    rz = 0.45 * (box[2][1] - box[2][0])

    xyz = np.column_stack(
        [
            cx + rx * np.sin(1.0 * t + 0.2) + rng.normal(0.0, 1.5, n_frames),
            cy + ry * np.sin(1.37 * t + 1.1) + rng.normal(0.0, 1.5, n_frames),
            cz + rz * np.cos(0.73 * t + 0.5) + rng.normal(0.0, 1.5, n_frames),
        ]
    )
    px = rig.project(xyz)  # (n_frames, n_cams, 2)
    n_cams = len(rig.cals)
    cpar = rig.model_cpar()
    imx, imy = int(cpar.imx), int(cpar.imy)
    images = np.zeros((n_frames, n_cams, imy, imx), dtype=np.uint8)

    for f in range(n_frames):
        for c in range(n_cams):
            if rng.random() < dropout_prob:
                pts_2d = np.empty((0, 2))
            else:
                pts_2d = px[f, c : c + 1]
            images[f, c] = render_gaussian_image(
                pts_2d,
                width=imx,
                height=imy,
                sigma=sigma,
                amplitude=amplitude,
                noise_std=noise_std,
                rng=rng,
            )

    return SyntheticSequence(
        images=images,
        truth_xyz=xyz[:, None, :],
        truth_px=px[:, None, :, :],
        rig=rig,
    )


def generate_sparse_particles_sequence(
    rig: TruthRig,
    *,
    n_particles: int = 10,
    n_frames: int = 80,
    n_dim_distractors: int = 12,
    box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-20.0, 20.0),
        (-18.0, 18.0),
        (-15.0, 15.0),
    ),
    sigma_bright: float = 1.6,
    amp_bright: float = 230.0,
    sigma_dim: float = 0.9,
    amp_dim: float = 55.0,
    noise_std: float = 2.0,
    seed: int = 123,
) -> SyntheticSequence:
    """Render ~10 larger/brighter sparse particles plus dim background tracer distractors."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 3.0 * np.pi, n_frames)
    cpar = rig.model_cpar()
    imx, imy = int(cpar.imx), int(cpar.imy)
    n_cams = len(rig.cals)

    # Smooth 3-D trajectories for the bright calibration particles
    xyz = np.zeros((n_frames, n_particles, 3), dtype=float)
    for p in range(n_particles):
        ph = rng.uniform(0.0, 2.0 * np.pi, 3)
        frq = rng.uniform(0.6, 1.4, 3)
        amp = np.array(
            [
                0.42 * (box[0][1] - box[0][0]),
                0.42 * (box[1][1] - box[1][0]),
                0.42 * (box[2][1] - box[2][0]),
            ]
        )
        ctr = np.array(
            [
                0.5 * (box[0][0] + box[0][1]),
                0.5 * (box[1][0] + box[1][1]),
                0.5 * (box[2][0] + box[2][1]),
            ]
        )
        xyz[:, p, 0] = ctr[0] + amp[0] * np.sin(frq[0] * t + ph[0])
        xyz[:, p, 1] = ctr[1] + amp[1] * np.sin(frq[1] * t + ph[1])
        xyz[:, p, 2] = ctr[2] + amp[2] * np.cos(frq[2] * t + ph[2])

    px_bright = rig.project(xyz.reshape(-1, 3)).reshape(n_frames, n_particles, n_cams, 2)

    # Dim regular tracer distractors
    xyz_dim = np.column_stack(
        [
            rng.uniform(box[0][0], box[0][1], n_frames * n_dim_distractors),
            rng.uniform(box[1][0], box[1][1], n_frames * n_dim_distractors),
            rng.uniform(box[2][0], box[2][1], n_frames * n_dim_distractors),
        ]
    )
    px_dim = rig.project(xyz_dim).reshape(n_frames, n_dim_distractors, n_cams, 2)

    images = np.zeros((n_frames, n_cams, imy, imx), dtype=np.uint8)
    for f in range(n_frames):
        for c in range(n_cams):
            pts = np.vstack([px_bright[f, :, c], px_dim[f, :, c]])
            sigs = np.concatenate(
                [np.full(n_particles, sigma_bright), np.full(n_dim_distractors, sigma_dim)]
            )
            amps = np.concatenate(
                [np.full(n_particles, amp_bright), np.full(n_dim_distractors, amp_dim)]
            )
            images[f, c] = render_gaussian_image(
                pts,
                width=imx,
                height=imy,
                sigma=sigs,
                amplitude=amps,
                noise_std=noise_std,
                rng=rng,
            )

    return SyntheticSequence(
        images=images,
        truth_xyz=xyz,
        truth_px=px_bright,
        rig=rig,
    )


def generate_short_wand_sequence(
    rig: TruthRig,
    *,
    length_mm: float = 12.0,
    n_frames: int = 180,
    box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-20.0, 20.0),
        (-18.0, 18.0),
        (-15.0, 15.0),
    ),
    dropout_prob: float = 0.05,
    sigma: float = 1.2,
    amplitude: float = 220.0,
    noise_std: float = 2.0,
    seed: int = 314,
) -> SyntheticSequence:
    """Render a short rigid wand (two bright tips ``length_mm`` apart) sweeping 3-D poses."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 5.0 * np.pi, n_frames)
    cpar = rig.model_cpar()
    imx, imy = int(cpar.imx), int(cpar.imy)
    n_cams = len(rig.cals)

    ctr = np.column_stack(
        [
            0.5 * (box[0][0] + box[0][1]) + 0.40 * (box[0][1] - box[0][0]) * np.sin(1.0 * t + 0.3),
            0.5 * (box[1][0] + box[1][1]) + 0.40 * (box[1][1] - box[1][0]) * np.sin(1.31 * t + 1.0),
            0.5 * (box[2][0] + box[2][1]) + 0.40 * (box[2][1] - box[2][0]) * np.cos(0.77 * t + 0.4),
        ]
    )
    # Diverse 3-D orientations spanning u_z^2 in [0, 1]
    u = rng.normal(size=(n_frames, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    half = 0.5 * length_mm
    xyz = np.stack([ctr - half * u, ctr + half * u], axis=1)  # (n_frames, 2, 3)
    px = rig.project(xyz.reshape(-1, 3)).reshape(n_frames, 2, n_cams, 2)

    images = np.zeros((n_frames, n_cams, imy, imx), dtype=np.uint8)
    for f in range(n_frames):
        for c in range(n_cams):
            if rng.random() < dropout_prob:
                pts_2d = np.empty((0, 2))
            else:
                pts_2d = px[f, :, c]
            images[f, c] = render_gaussian_image(
                pts_2d,
                width=imx,
                height=imy,
                sigma=sigma,
                amplitude=amplitude,
                noise_std=noise_std,
                rng=rng,
            )

    return SyntheticSequence(
        images=images,
        truth_xyz=xyz,
        truth_px=px,
        rig=rig,
    )


def default_target_par(
    *,
    gvthresh: int = 30,
    npmin: int = 4,
    npmax: int = 400,
    sumg_min: int = 100,
) -> TargetPar:
    """Create a :class:`TargetPar` suitable for bright synthetic calibration blobs."""
    return TargetPar(
        gvthresh=[gvthresh, gvthresh, gvthresh, gvthresh],
        discont=100,
        nnmin=2,
        nnmax=40,
        nxmin=2,
        nxmax=40,
        nymin=2,
        nymax=40,
        sumg_min=sumg_min,
        cr_sz=3,
    )


def detect_targets_in_sequence(
    images: np.ndarray,
    cpar: Any,
    tpar: TargetPar | None = None,
) -> list[list[list[tuple[float, float, int, int]]]]:
    """Run ``openptv2`` target recognition on ``images`` (F, C, H, W).

    Returns ``detections[frame][cam]`` as a list of ``(x, y, n_px, sumg)``.
    """
    if tpar is None:
        tpar = default_target_par()
    n_frames, n_cams = images.shape[:2]
    out: list[list[list[tuple[float, float, int, int]]]] = []
    for f in range(n_frames):
        row: list[list[tuple[float, float, int, int]]] = []
        for c in range(n_cams):
            targs = target_recognition(images[f, c], tpar, c, cpar)
            row.append([(float(t.x), float(t.y), int(t.n), int(t.sumg)) for t in targs])
        out.append(row)
    return out
