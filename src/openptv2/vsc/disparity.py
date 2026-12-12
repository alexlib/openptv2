"""Disparity maps from all candidate matches (Wieneke 2008): step 1 of the plan.

The matcher keeps one match per blob. Self-calibration with a poor calibration needs the opposite:
every combination of blobs, one per camera, whose rays meet within a wide band, because the true
match is among them even when the cameras are pixels off. Each candidate is triangulated and its
disparity in every camera, ``observed - projected``, recorded. True matches pile up at one disparity
per camera and region of the volume; ghosts spread out. The peak of that pile, found per camera and
sub-volume, is the calibration error there.

    found = candidates(pixels, cals, cpar, vpar, band_px=10)          # one frame
    maps = disparity_maps(found.pos, found.disparity, box, grid=(3, 3, 3))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from openptv2.loco import pixels_to_flat, project_pixels


@dataclass
class Candidates:
    """Candidate matches: target index per camera (M, C), 3D position (M, 3), disparity (M, C, 2) [px]."""

    targets: np.ndarray
    pos: np.ndarray
    disparity: np.ndarray

    @staticmethod
    def empty(n_cams: int) -> "Candidates":
        return Candidates(np.zeros((0, n_cams), int), np.zeros((0, 3)), np.zeros((0, n_cams, 2)))

    def __len__(self) -> int:
        return len(self.pos)

    @staticmethod
    def join(parts: list["Candidates"]) -> "Candidates":
        return Candidates(np.concatenate([p.targets for p in parts]), np.concatenate([p.pos for p in parts]),
                          np.concatenate([p.disparity for p in parts]))


def unambiguous(found: Candidates) -> np.ndarray:
    """Candidates whose every blob takes part in no other candidate, in every camera: the rays of a
    true particle that no other blob combination could explain. A ghost needs blobs that belong to
    other particles, so in a sparse enough image almost every unambiguous candidate is real."""
    keep = np.ones(len(found), bool)
    for c in range(found.targets.shape[1]):
        _, inverse, counts = np.unique(found.targets[:, c], return_inverse=True, return_counts=True)
        keep &= counts[inverse] == 1
    return keep


def persistent(found_per_frame: list, track_labels: list, min_frames: int) -> list:
    """Candidates that are the same particle frame after frame: their blobs belong to 2D tracks
    (``track_labels``: per camera, per frame, the track of every blob, from ``tracks2d``) and the same
    combination of tracks is a candidate in at least ``min_frames`` frames. A ghost is the meeting of
    rays of blobs from different particles; that the same tracks keep meeting frame after frame is
    unlikely unless they are one particle. Returns, per frame, the mask of persistent candidates."""
    keys_per_frame = []
    counts: dict = {}
    for f, found in enumerate(found_per_frame):
        tracks = np.stack([track_labels[c][f][found.targets[:, c]] for c in range(found.targets.shape[1])], axis=1)
        keys = [tuple(row) for row in tracks]
        keys_per_frame.append(keys)
        for key in set(keys):
            counts[key] = counts.get(key, 0) + 1
    return [np.array([counts[k] >= min_frames for k in keys], bool) for keys in keys_per_frame]


def _triangulate(flat: np.ndarray, cals: list, cpar: Any) -> np.ndarray:
    from openptv2.algorithms.orientation import point_position_batch

    return np.asarray(point_position_batch(flat, len(cals), cpar.mm, cals, method="lsq")[0], float)


def _segment_distance(px: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of points ``px`` (N, 2) from every segment ``a``-``b`` (M, 2): (M, N)."""
    ab = b - a
    t = np.einsum("mnk,mk->mn", px[None, :, :] - a[:, None, :], ab) / np.maximum(np.sum(ab**2, axis=1), 1e-30)[:, None]
    closest = a[:, None, :] + np.clip(t, 0.0, 1.0)[:, :, None] * ab[:, None, :]
    return np.asarray(np.linalg.norm(px[None, :, :] - closest, axis=2))


def candidates(pixels: list, cals: list, cpar: Any, vpar: Any, band_px: float, *, box: np.ndarray | None = None,
               chunk: int = 400) -> Candidates:
    """All combinations of one blob per camera whose rays meet within ``band_px`` (every camera must
    see it). ``pixels``: per camera, the blob centres (n_c, 2) [px]. Pairs of the first two cameras
    are found along the epipolar line, their 3D point is projected into the other cameras and every
    blob within the band there is taken. ``box`` (3, 2): keep points inside it (default: the volume
    of ``vpar``)."""
    from openptv2.algorithms.epi import epi_mm_batch

    n_cams = len(cals)
    flat = [pixels_to_flat(np.asarray(p, float).reshape(-1, 2), cals[c], cpar) for c, p in enumerate(pixels)]
    if any(len(f) == 0 for f in flat):
        return Candidates.empty(n_cams)
    band_mm = band_px * cpar.pix_x
    trees = [cKDTree(np.asarray(p, float).reshape(-1, 2)) for p in pixels]
    if box is None:
        box = np.array([[vpar.X_lay[0], vpar.X_lay[1]], [-np.inf, np.inf],
                        [min(vpar.Zmin_lay), max(vpar.Zmax_lay)]], float)
    parts = []
    for start in range(0, len(flat[0]), chunk):
        a_idx = np.arange(start, min(start + chunk, len(flat[0])))
        x0, y0, x1, y1 = epi_mm_batch(flat[0][a_idx, 0], flat[0][a_idx, 1], cals[0], cals[1], cpar.mm, vpar)
        dist = _segment_distance(flat[1], np.c_[x0, y0], np.c_[x1, y1])
        ai, bi = np.nonzero(dist <= band_mm)
        if not len(ai):
            continue
        pairs = np.c_[a_idx[ai], bi]
        pos2 = _triangulate(np.stack([flat[0][pairs[:, 0]], flat[1][pairs[:, 1]]], axis=1), cals[:2], cpar)
        combo = pairs
        for c in range(2, n_cams):
            near = trees[c].query_ball_point(project_pixels(pos2, cals[c], cpar), band_px)
            counts = np.array([len(n) for n in near], int)
            rows = np.repeat(np.arange(len(combo)), counts)
            extra = np.array([j for n in near for j in n], int)
            combo, pos2 = np.c_[combo[rows], extra], pos2[rows]
            if not len(combo):
                break
        if combo.shape[1] < n_cams or not len(combo):
            continue
        obs_flat = np.stack([flat[c][combo[:, c]] for c in range(n_cams)], axis=1)
        pos = _triangulate(obs_flat, cals, cpar)
        obs_px = np.stack([np.asarray(pixels[c], float)[combo[:, c]] for c in range(n_cams)], axis=1)
        disp = obs_px - np.stack([project_pixels(pos, cals[c], cpar) for c in range(n_cams)], axis=1)
        inside = (np.isfinite(pos).all(axis=1) & (pos >= box[:, 0]).all(axis=1) & (pos <= box[:, 1]).all(axis=1)
                  & (np.linalg.norm(disp, axis=2) <= band_px).all(axis=1))
        parts.append(Candidates(combo[inside], pos[inside], disp[inside]))
    return Candidates.join(parts) if parts else Candidates.empty(n_cams)


@dataclass
class Peak:
    """The disparity peak of one camera in one sub-volume."""

    camera: int
    cell: tuple
    centre: np.ndarray  # mean 3D position of the candidates in the peak
    disparity: np.ndarray  # (2,) px
    count: int  # candidates within the peak
    candidates: int  # candidates in the cell
    background: float  # expected count from the ghost background within the same window
    significant: bool = False


@dataclass
class DisparityMaps:
    box: np.ndarray
    grid: tuple
    peaks: list = field(default_factory=list)  # Peak, significant or not

    def field(self, camera: int) -> list:
        return [p for p in self.peaks if p.camera == camera and p.significant]


def find_peak(d: np.ndarray, max_px: float, sigma_px: float, iterations: int = 30) -> tuple[np.ndarray, int, float]:
    """The peak of a 2D disparity cloud (N, 2): a coarse maximum of the smoothed density, then mean
    shift with a Gaussian window of ``sigma_px`` (sub-pixel, and unbiased by a uniform ghost background,
    since the window stays centred on the peak). Returns (peak, members, expected background members)."""
    bin_px = max(sigma_px / 3.0, 0.02)
    edges = np.arange(-max_px, max_px + bin_px, bin_px)
    hist, _, _ = np.histogram2d(d[:, 0], d[:, 1], bins=(edges, edges))
    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(hist, sigma_px / bin_px, mode="constant")
    i, j = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    peak = np.array([edges[i] + bin_px / 2, edges[j] + bin_px / 2])
    for _ in range(iterations):
        w = np.exp(-0.5 * np.sum((d - peak) ** 2, axis=1) / sigma_px**2)
        new = (w[:, None] * d).sum(axis=0) / max(w.sum(), 1e-30)
        if np.linalg.norm(new - peak) < 1e-5:
            peak = new
            break
        peak = new
    radius = 2.0 * sigma_px
    members = int(np.sum(np.sum((d - peak) ** 2, axis=1) <= radius**2))
    area = (2 * max_px) ** 2
    background = len(d) * np.pi * radius**2 / area  # a uniform ghost cloud over the whole window
    return peak, members, float(background)


def disparity_maps(pos: np.ndarray, disparity: np.ndarray, box: np.ndarray, grid: tuple = (3, 3, 3), *,
                   max_px: float | None = None, sigma_px: float = 0.25, min_count: int = 30,
                   min_ratio: float = 5.0) -> DisparityMaps:
    """Per camera and sub-volume of a ``grid`` over ``box`` (3, 2), the peak of the candidates'
    disparities. A peak is significant when it holds ``min_count`` candidates and ``min_ratio``
    times what the ghost background would put there."""
    box = np.asarray(box, float)
    n_cams = disparity.shape[1]
    max_px = float(np.nanmax(np.abs(disparity))) if max_px is None else max_px
    cell = np.floor((pos - box[:, 0]) / (box[:, 1] - box[:, 0]) * np.asarray(grid)).astype(int)
    inside = ((cell >= 0) & (cell < np.asarray(grid))).all(axis=1)
    maps = DisparityMaps(box, tuple(grid))
    for index in np.ndindex(*grid):
        members = inside & (cell == index).all(axis=1)
        if members.sum() < min_count:
            continue
        for c in range(n_cams):
            d = disparity[members, c]
            peak, count, background = find_peak(d, max_px, sigma_px)
            near = np.sum((d - peak) ** 2, axis=1) <= (2 * sigma_px) ** 2
            centre = pos[members][near].mean(axis=0) if near.any() else pos[members].mean(axis=0)
            maps.peaks.append(Peak(c, index, centre, peak, count, int(members.sum()), background,
                                   count >= min_count and count >= min_ratio * max(background, 1e-9)))
    return maps
