"""Shaking: move 3D particles until their rendered images fit the camera images (S2 of
docs/plans/2026-12-10-shake-the-box.md).

For every particle and camera, the pixels around its projection are compared with its own spot after all *other*
particles are taken away (the "augmented" image: image - rendering of all + its own spot). The particle is moved along
three directions in turn: the misfit is evaluated at -step, 0 and +step, a parabola through the three gives a fourth
trial, and the best of the four is kept. All particles move together against one rendering per round (Jacobi style);
the step halves every round.

The directions are each particle's own (:func:`search_directions`): the principal directions of how its images move
when it moves, each with the step that moves the images by ``step_px`` (root mean square over the cameras that see it).
With cameras far apart (test_STB: about 90 degrees) they are about x, y, z with equal steps; with cameras close
together the depth direction gets a step several times longer, as the images hardly move along it (on the cavity rig
0.1 mm moves them 0.2 px in depth and 1 px sideways). A fixed step in mm along x, y, z, as in pyOpenLPT, could not
move such a particle far enough in depth to fix it.

Unlike pyOpenLPT, the brightness of every particle is fitted in every camera at every trial (a closed-form least
squares: the misfit of a spot g against the augmented pixels a is sum(a^2) - (sum a g)^2 / sum g^2), and the rendering
adds the spots (``compose="sum"``) instead of taking a minimum; ``"max"`` is kept for images rendered that way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2.stb.image_model import ParticleImage, profile, project, render


@dataclass
class Shaken:
    points: np.ndarray  # (N, 3) moved positions [mm]
    amp: np.ndarray     # (N, C) brightness per camera (0 where the camera does not see the particle)
    seen: np.ndarray    # (N, C) the camera sees the particle (its spot lies in the image)
    misfit: np.ndarray  # (N,) remaining misfit per pixel, over the cameras that see it


def pixel_size_mm(points: np.ndarray, cals: list, cpar: Any) -> np.ndarray:
    """(N,) about how many mm one pixel spans at each point, averaged over the cameras (distance x pixel / focal)."""
    out = np.zeros(len(points))
    for cal in cals:
        dist = np.linalg.norm(np.asarray(points, float) - np.asarray(cal.get_pos(), float), axis=1)
        out += dist * float(cpar.pix_x) / float(cal.int_par.cc)
    return out / len(cals)


def _image_motion(points: np.ndarray, cals: list, cpar: Any, seen: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """(N, 3, 3) sum_c J_c^T J_c / n over the cameras that see each particle (J_c: 2 x 3, pixel motion per mm, by
    central differences of ``h`` mm): d^T M d is the mean square image motion for a move d."""
    jac = np.zeros((len(points), len(cals), 2, 3))
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        jac[..., k] = (project(points + d, cals, cpar) - project(points - d, cals, cpar)) / (2.0 * h)
    jac = np.where(seen[:, :, None, None] & np.isfinite(jac), jac, 0.0)
    return np.asarray(np.einsum("ncik,ncil->nkl", jac, jac) / np.maximum(seen.sum(axis=1), 1)[:, None, None])


MAX_STRETCH = 20.0  # the longest search step is at most this many times the shortest


def search_directions(points: np.ndarray, cals: list, cpar: Any, seen: np.ndarray) -> tuple:
    """(directions (N, 3, 3): rows are unit vectors, pixels per mm (N, 3)) for every particle: the eigenvectors of
    :func:`_image_motion` and the root mean square image motion along each. A particle seen by no camera gets x, y, z
    and the pixel size of :func:`pixel_size_mm`."""
    vals, vecs = np.linalg.eigh(_image_motion(points, cals, cpar, seen))
    rate = np.sqrt(np.clip(vals, 0.0, None))
    fallback = (seen.sum(axis=1) == 0) | (rate.min(axis=1) <= 0)
    if fallback.any():
        vecs[fallback] = np.eye(3)
        rate[fallback] = 1.0 / pixel_size_mm(points[fallback], cals, cpar)[:, None]
    return np.swapaxes(vecs, 1, 2), rate


def _rendering(images: list, points: np.ndarray, amp: np.ndarray, model: ParticleImage, px: np.ndarray) -> list:
    shape = images[0].shape
    return [render(shape, px[:, c], amp[:, c], model.sigma[c], model.radius, model.compose) for c in range(len(images))]


def _windows(images: list, rendering: list, px: np.ndarray, amp: np.ndarray, model: ParticleImage) -> list:
    """Per camera: (first row (N,), first column (N,), augmented pixels (N, w, w) (0 outside the image), rows inside
    (N, w), columns inside (N, w), sum of squared augmented pixels (N,)) of every particle's window around its
    projection, one pixel wider than its spot (room for moves)."""
    out = []
    r = model.radius + 1
    w = 2 * r + 1
    own_ring = (np.abs(np.arange(w) - r) <= model.radius).astype(float)  # the spot's own extent within the window
    for c, img in enumerate(images):
        p = np.where(np.isfinite(px[:, c]), px[:, c], -1e6)
        r0 = np.floor(p[:, 1]).astype(int) - r
        c0 = np.floor(p[:, 0]).astype(int) - r
        rows = r0[:, None] + np.arange(w)[None, :]
        cols = c0[:, None] + np.arange(w)[None, :]
        in_r = (rows >= 0) & (rows < img.shape[0])
        in_c = (cols >= 0) & (cols < img.shape[1])
        flat = (np.clip(rows, 0, img.shape[0] - 1)[:, :, None] * img.shape[1]
                + np.clip(cols, 0, img.shape[1] - 1)[:, None, :])
        own = (amp[:, c, None, None] * (profile(p[:, 1], r0, w, model.sigma[c]) * own_ring)[:, :, None]
               * (profile(p[:, 0], c0, w, model.sigma[c]) * own_ring)[:, None, :])
        if model.compose == "sum":
            aug = (img - rendering[c]).ravel().take(flat) + own
        else:  # where this spot is the brightest the pixel is its own, elsewhere another particle's
            total = rendering[c].ravel().take(flat)
            aug = img.ravel().take(flat) - np.where(own >= total - 1e-9, 0.0, total - own)
        aug = aug * (in_r[:, :, None] & in_c[:, None, :])
        out.append((r0, c0, aug, in_r, in_c, (aug * aug).sum(axis=(1, 2))))
    return out


def _cost(points: np.ndarray, wins: list, model: ParticleImage, cals: list, cpar: Any, seen: np.ndarray) -> tuple:
    """(misfit (N,), brightness (N, C)) of the particles at ``points`` against their fixed windows. With the spot
    g = gy gx^T (row and column profiles) and the augmented pixels a: sum(a g) = gy^T a gx, sum(g^2) = |gy|^2 |gx|^2,
    and the misfit after the best brightness b is sum(a^2) - 2 b sum(a g) + b^2 sum(g^2)."""
    px = project(points, cals, cpar)
    cost = np.zeros(len(points))
    amp = np.zeros((len(points), len(cals)))
    for c, (r0, c0, aug, in_r, in_c, aa) in enumerate(wins):
        p = np.where(np.isfinite(px[:, c]), px[:, c], -1e6)
        w = aug.shape[1]
        gy = profile(p[:, 1], r0, w, model.sigma[c]) * in_r
        gx = profile(p[:, 0], c0, w, model.sigma[c]) * in_c
        ag = (gy * np.matmul(aug, gx[:, :, None])[:, :, 0]).sum(axis=1)
        gg = (gy * gy).sum(axis=1) * (gx * gx).sum(axis=1)
        a = np.where(gg > 0, np.clip(ag / np.where(gg > 0, gg, 1.0), 0.0, None), 0.0)
        res = np.clip(aa - 2.0 * a * ag + a * a * gg, 0.0, None)
        cost += np.where(seen[:, c], res, 0.0)
        amp[:, c] = np.where(seen[:, c], a, 0.0)
    return cost, amp


def visible(px: np.ndarray, shape: tuple, margin: float) -> np.ndarray:
    """(N, C) the projection lies at least ``margin`` px inside the image."""
    return np.asarray(np.isfinite(px).all(axis=2) & (px[..., 0] > margin) & (px[..., 0] < shape[1] - margin)
                      & (px[..., 1] > margin) & (px[..., 1] < shape[0] - margin), bool)


def _search(images: list, rendering: list, points: np.ndarray, amp: np.ndarray, dirs: np.ndarray, steps: np.ndarray,
            model: ParticleImage, cals: list, cpar: Any) -> tuple:
    """One round of the search for ``points`` against a fixed ``rendering`` of all particles: (moved points,
    brightness)."""
    points = points.copy()
    n = len(points)
    px = project(points, cals, cpar)
    seen = visible(px, images[0].shape, model.radius + 1)
    wins = _windows(images, rendering, px, amp, model)
    best, _ = _cost(points, wins, model, cals, cpar, seen)
    for axis in range(3):
        unit, step = dirs[:, axis], steps[:, axis]
        c_minus = _cost(points - step[:, None] * unit, wins, model, cals, cpar, seen)[0]
        c_plus = _cost(points + step[:, None] * unit, wins, model, cals, cpar, seen)[0]
        curv = c_minus - 2.0 * best + c_plus
        vertex = np.where(curv > 0, 0.5 * (c_minus - c_plus) / np.where(curv > 0, curv, 1.0), 0.0)
        vertex = np.clip(vertex, -1.0, 1.0) * step
        c_vertex = _cost(points + vertex[:, None] * unit, wins, model, cals, cpar, seen)[0]
        options = np.stack([best, c_minus, c_plus, c_vertex])
        shift = np.stack([np.zeros(n), -step, step, vertex])
        k = np.argmin(options, axis=0)
        points += shift[k, np.arange(n)][:, None] * unit
        best = options[k, np.arange(n)]
    return points, _cost(points, wins, model, cals, cpar, seen)[1]


def shake(images: list, points: np.ndarray, model: ParticleImage, cals: list, cpar: Any, *,
          amp: np.ndarray | None = None, step_px: float = 0.5, rounds: int = 4, background: list | None = None) -> Shaken:
    """Shake ``points`` (N, 3) against ``images`` (one per camera). ``amp`` (N, C): starting brightness (default: the
    model's typical peak). ``step_px``: the first step, in pixels at the particle (converted to mm per particle).
    ``background``: per camera, an image of other particles held fixed (added to the rendering, never moved)."""
    images = [np.asarray(im, float) for im in images]
    points = np.array(points, float).reshape(-1, 3)
    n, n_cam = len(points), len(cals)
    bright = np.tile(model.peak, (n, 1)) if amp is None else np.array(amp, float)
    if n == 0:
        return Shaken(points, bright, np.zeros((0, n_cam), bool), np.zeros(0))
    dirs, rate = search_directions(points, cals, cpar, visible(project(points, cals, cpar), images[0].shape,
                                                               model.radius + 1))
    rate = np.maximum(rate, rate[:, 2:] / MAX_STRETCH)  # a direction no camera sees would get an endless step
    steps = step_px / rate  # (N, 3) mm along each direction
    seen0 = visible(project(points, cals, cpar), images[0].shape, model.radius + 1)
    steps[seen0.sum(axis=1) < 2] = 0.0  # one camera cannot place a particle in depth: leave it where it is

    def full_rendering(points: np.ndarray, amp: np.ndarray) -> list:
        rendering = _rendering(images, points, amp, model, project(points, cals, cpar))
        if background is None:
            return rendering
        return ([r + b for r, b in zip(rendering, background, strict=True)] if model.compose == "sum"
                else [np.maximum(r, b) for r, b in zip(rendering, background, strict=True)])

    for _ in range(rounds):
        points, bright = _search(images, full_rendering(points, bright), points, bright, dirs, steps, model, cals, cpar)
        steps = steps / 2.0
    px = project(points, cals, cpar)
    seen = visible(px, images[0].shape, model.radius + 1)
    wins = _windows(images, full_rendering(points, bright), px, bright, model)
    cost, amp = _cost(points, wins, model, cals, cpar, seen)
    n_pix = (2 * model.radius + 3) ** 2 * np.maximum(seen.sum(axis=1), 1)
    return Shaken(points, amp, seen, np.sqrt(cost / n_pix))


def brightness_score(shaken: Shaken, model: ParticleImage) -> np.ndarray:
    """(N,) each particle's brightness relative to the typical peak, over the cameras that see it, the brightest camera
    left out when three or more see it (a ghost borrows light from real particles, mostly in one camera)."""
    rel = np.where(shaken.seen, shaken.amp / model.peak[None, :], np.nan)
    n_seen = shaken.seen.sum(axis=1)
    top = np.nanargmax(np.where(np.isfinite(rel), rel, -np.inf), axis=1)
    drop = n_seen >= 3
    rel[np.arange(len(rel))[drop], top[drop]] = np.nan
    import warnings

    with warnings.catch_warnings():  # a particle no camera sees has no score (NaN)
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.asarray(np.nanmean(rel, axis=1), float)
