"""Iterative particle reconstruction (IPR) of one frame (S2 of docs/plans/2026-12-10-shake-the-box.md).

Every loop works on the light the particles found so far leave unexplained:

1. blobs on that residual light, with openptv2's detector (``segmentation.target_recognition``);
2. candidates from them, with openptv2's matcher (``correspondences.match_frame_correspondences``: four-camera and
   three-camera matches along the epipolar band; so no separate passes with one camera left out are needed). The band
   widens by ``band_growth`` every loop: blobs cut out of partly subtracted light have less certain centres (on
   test_STB, 400 of the particles still missing after loop 1 had leftover blobs in three or four cameras that the
   clean-blob band of 0.41 px did not match);
3. the candidates shaken against the images, the particles already found held fixed (:mod:`openptv2.stb.shake`);
4. ghosts out: candidates far dimmer than a particle (:func:`openptv2.stb.shake.brightness_score`), or settling on a
   particle already found. (Tried and dropped: a limit on how badly one spot fits the light. On the cavity-rig bench it
   removed some ghosts at 0.0075 particles per pixel and none at 0.03; on test_STB, whose noise-free images make the
   typical misfit tiny, it removed 60 % of the real particles.)

After the last loop all particles are shaken together once more, and the ghost test is repeated.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openptv2.stb.image_model import ParticleImage, project, render
from openptv2.stb.shake import Shaken, brightness_score, pixel_size_mm, shake


@dataclass
class IPRResult:
    points: np.ndarray  # (N, 3)
    amp: np.ndarray     # (N, C)
    seen: np.ndarray    # (N, C)
    score: np.ndarray   # (N,) brightness relative to a typical particle
    loops: list = field(default_factory=list)  # per loop: candidates, kept
    source: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # (N,) index into ``known``, -1: new


def rendering(shape: tuple, points: np.ndarray, amp: np.ndarray, model: ParticleImage, cals: list, cpar: Any) -> list:
    px = project(points, cals, cpar)
    return [render(shape, px[:, c], amp[:, c], model.sigma[c], model.radius, model.compose) for c in range(len(cals))]


def detect(images: list, tpar: Any, cpar: Any, detector: str = "blobs", smooth: float = 0.0) -> list:
    """The particles of every camera as openptv2 targets: ``"blobs"``, openptv2's standard detector (pixel values
    clipped to 0-255), or ``"peaks"``, local brightness maxima (:mod:`openptv2.stb.peaks`), both with the grey
    threshold of ``tpar``."""
    from openptv2.segmentation import target_recognition
    from openptv2.stb.peaks import find_peaks

    out = []
    for c, img in enumerate(images):
        if detector == "peaks":
            out.append(find_peaks(img, float(tpar.get_grey_thresholds()[c]), smooth))
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            out.append(target_recognition(np.clip(img, 0, 255).astype(np.uint8), tpar, c, cpar))
    return out


def with_band(vpar: Any, factor: float) -> Any:
    """A copy of ``vpar`` with the epipolar band ``eps0`` times ``factor``."""
    import copy

    out = copy.deepcopy(vpar)
    out.eps0 = float(vpar.eps0) * factor
    return out


def candidates(blobs: list, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    """3D candidates (N, 3) from the blobs, by openptv2's matching."""
    from openptv2.correspondences import match_frame_correspondences

    if any(len(b) == 0 for b in blobs):
        return np.zeros((0, 3))
    with contextlib.redirect_stdout(io.StringIO()):
        pos, _ = match_frame_correspondences(blobs, cpar, cals, vpar)
    pos = np.asarray(pos, float).reshape(-1, 3)
    return pos[np.isfinite(pos).all(axis=1)]


def _keep(sh: Shaken, model: ParticleImage, ghost: float, min_cams: int, ratio: float | None = None) -> np.ndarray:
    score = brightness_score(sh, model)
    keep = (score >= ghost) & (sh.seen.sum(axis=1) >= min_cams)
    if ratio is not None:  # a real particle is about equally bright in every camera; a ghost borrows uneven light
        rel = np.where(sh.seen, sh.amp / model.peak[None, :], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            spread = np.nanmax(rel, axis=1) / np.nanmin(rel, axis=1)
        keep &= np.nan_to_num(spread, nan=np.inf) <= ratio
    return np.asarray(keep, bool)


def _unique(points: np.ndarray, score: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """Keep, of particles closer than ``tol`` (per particle, mm), the brighter one."""
    from scipy.spatial import cKDTree

    keep = np.ones(len(points), bool)
    if len(points) < 2:
        return keep
    for i, j in cKDTree(points).query_pairs(float(np.max(tol))):
        if np.linalg.norm(points[i] - points[j]) < min(tol[i], tol[j]) and keep[i] and keep[j]:
            keep[j if score[i] >= score[j] else i] = False
    return keep


def reconstruct(images: list, model: ParticleImage, cals: list, cpar: Any, vpar: Any, tpar: Any, *,
                loops: int = 4, shake_rounds: int = 4, step_px: float = 0.5, ghost: float = 0.3, band_growth: float = 1.5,
                min_cams: int = 2, same_px: float = 1.0, known: np.ndarray | None = None,
                known_amp: np.ndarray | None = None, detector: str = "blobs", smooth: float = 0.0,
                ratio: float | None = None) -> IPRResult:
    """IPR of one frame. ``ghost``: the least brightness score of a particle. ``same_px``: two particles closer than
    this (in pixels at the particle) are one. ``known`` (K, 3) with ``known_amp`` (K, C): particles found otherwise
    (Shake-The-Box's predictions), held as the starting set; ``source`` of the result says which known particle each
    point is (-1: new), and of a known and a new particle on one spot the known one is kept. ``detector``,
    ``smooth``: see :func:`detect`. ``ratio``: a new particle must be at most this many times brighter in its
    brightest camera than in its dimmest (default: no limit)."""
    images = [np.asarray(im, float) for im in images]
    shape = images[0].shape
    n_cam = len(cals)
    pts = np.zeros((0, 3)) if known is None else np.asarray(known, float).reshape(-1, 3)
    amp = np.zeros((0, n_cam)) if known is None else np.asarray(known_amp, float).reshape(-1, n_cam)
    source = np.arange(len(pts))
    log = []
    for loop in range(loops):
        fixed = rendering(shape, pts, amp, model, cals, cpar)
        resid = ([im - f for im, f in zip(images, fixed, strict=True)] if model.compose == "sum"
                 else [np.where(f > 0, np.clip(im - f, 0, None), im) for im, f in zip(images, fixed, strict=True)])
        new = candidates(detect(resid, tpar, cpar, detector, smooth), cals, cpar, with_band(vpar, band_growth**loop))
        if not len(new):
            log.append(dict(candidates=0, kept=0))
            break
        sh = shake(images, new, model, cals, cpar, step_px=step_px, rounds=shake_rounds, background=fixed)
        keep = _keep(sh, model, ghost, min_cams, ratio)
        if len(pts):  # not on a particle found already
            from scipy.spatial import cKDTree

            d, _ = cKDTree(pts).query(sh.points)
            keep &= d > same_px * pixel_size_mm(sh.points, cals, cpar)
        score = brightness_score(sh, model)
        idx = np.flatnonzero(keep)
        idx = idx[_unique(sh.points[idx], score[idx], same_px * pixel_size_mm(sh.points[idx], cals, cpar))]
        pts = np.vstack([pts, sh.points[idx]])
        amp = np.vstack([amp, sh.amp[idx]])
        source = np.concatenate([source, np.full(len(idx), -1)])
        log.append(dict(candidates=len(new), kept=len(idx)))
    if not len(pts):
        return IPRResult(pts, amp, np.zeros((0, n_cam), bool), np.zeros(0), log, source)
    sh = shake(images, pts, model, cals, cpar, amp=amp, step_px=step_px / 2, rounds=shake_rounds)
    score = brightness_score(sh, model)
    keep = _keep(sh, model, ghost, min_cams)
    priority = np.nan_to_num(score) + 10.0 * (source >= 0)  # a known particle wins over a new one on its spot
    keep[keep] &= _unique(sh.points[keep], priority[keep], same_px * pixel_size_mm(sh.points[keep], cals, cpar))
    return IPRResult(sh.points[keep], sh.amp[keep], sh.seen[keep], score[keep], log, source[keep])
