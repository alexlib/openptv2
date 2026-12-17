"""Shake-The-Box over time (S3 of docs/plans/2026-12-10-shake-the-box.md).

**First frames** (``init_frames``, 4): IPR on every frame; then the displacement between consecutive frames is
estimated per neighbourhood (:func:`displacement_field`: the most common displacement to the next frame's particles
around each node of a coarse grid) and the particles are linked to the nearest one at their position + that
displacement. Tracks through all first frames are *long*.

**Every later frame:**

1. every long track is predicted one frame ahead (the extrapolation of openptv2's corrective pass,
   ``track_assisted._predict_position``: quadratic fit of the last 4 points, exact quadratic with 3, linear with 2);
2. the predictions are shaken together against the frame's images; a track ends when its particle has faded (brightness
   score below ``ghost``), moved more than ``max_move_px`` from the prediction, left the volume or two cameras' view,
   or met another track's particle (the longer track keeps it);
3. IPR on the light the tracked particles leave, with them held as known particles (and shaken once more with the new
   ones);
4. *short* tracks (fewer than ``min_long`` points) are extended to the nearest new particle around their last point +
   the velocity of the long tracks nearby; a short track that is not extended is dropped; new particles left over
   start short tracks;
5. short tracks of ``min_long`` points become long.

Ghosts of IPR rarely continue for ``min_long`` frames, so they do not become tracks. Track joining across gaps is left
to postptv.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from openptv2.stb.image_model import ParticleImage, project
from openptv2.stb.ipr import IPRResult, _unique, reconstruct
from openptv2.stb.shake import brightness_score, pixel_size_mm, shake, visible


@dataclass
class Track:
    points: list = field(default_factory=list)  # (3,) positions
    frames: list = field(default_factory=list)
    amp: np.ndarray | None = None  # (C,) last brightness per camera

    def __len__(self) -> int:
        return len(self.points)


def predict(tracks: list) -> np.ndarray:
    """(N, 3) one frame ahead of every track: the extrapolation of ``track_assisted._predict_position`` (newest point
    first; quadratic least squares with 4 points, exact quadratic with 3, linear with 2, standing still with 1)."""
    out = np.zeros((len(tracks), 3))
    for k, t in enumerate(tracks):
        h = t.points[::-1][:4]
        if len(h) >= 4:
            out[k] = 0.25 * (9.0 * h[0] - 3.0 * h[1] - 5.0 * h[2] + 3.0 * h[3])
        elif len(h) == 3:
            out[k] = 3.0 * h[0] - 3.0 * h[1] + h[2]
        elif len(h) == 2:
            out[k] = 2.0 * h[0] - h[1]
        else:
            out[k] = h[0]
    return out


def _mode(vectors: np.ndarray, bandwidth: float, start: np.ndarray) -> np.ndarray:
    """The densest displacement among ``vectors`` (mean shift from ``start``)."""
    v = start
    for _ in range(10):
        near = np.linalg.norm(vectors - v, axis=1) < bandwidth
        if not near.any():
            break
        nv = vectors[near].mean(axis=0)
        if np.linalg.norm(nv - v) < 1e-3 * bandwidth:
            return np.asarray(nv, float)
        v = nv
    return np.asarray(v, float)


def displacement_field(p0: np.ndarray, p1: np.ndarray, max_disp: float, radius: float) -> np.ndarray:
    """(N0, 3) the local displacement from frame 0 to frame 1 at every particle ``p0``: at the nodes of a grid of
    spacing ``radius``, the most common of all displacements to ``p1`` shorter than ``max_disp`` from the particles
    within ``radius`` of the node (pyOpenLPT's predictive field, by mean shift instead of a histogram), then the
    nearest node's value."""
    if not len(p0) or not len(p1):
        return np.zeros((len(p0), 3))
    tree1 = cKDTree(p1)
    pairs = tree1.query_ball_point(p0, max_disp)
    src = np.repeat(np.arange(len(p0)), [len(p) for p in pairs])
    dst = np.concatenate([np.asarray(p, int) for p in pairs]) if len(src) else np.zeros(0, int)
    disp = p1[dst] - p0[src]
    lo, hi = p0.min(axis=0), p0.max(axis=0)
    axes = [np.arange(lo[i], hi[i] + radius, radius) for i in range(3)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    tree0 = cKDTree(p0)
    global_mode = _mode(disp, max_disp / 3.0, np.median(disp, axis=0)) if len(disp) else np.zeros(3)
    values = np.tile(global_mode, (len(nodes), 1))
    by_src = np.split(np.arange(len(src)), np.cumsum([len(p) for p in pairs])[:-1])
    for k, node in enumerate(nodes):
        near = tree0.query_ball_point(node, radius)
        rows = np.concatenate([by_src[i] for i in near]) if near else np.zeros(0, int)
        if len(rows) >= 5:
            values[k] = _mode(disp[rows], max_disp / 3.0, global_mode)
    _, idx = cKDTree(nodes).query(p0)
    return np.asarray(values[idx], float)


def link(starts: np.ndarray, targets: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """(N,) for every start the index of the target it links to (-1: none): pairs within ``radius`` (per start),
    nearest first, each target used once."""
    out = np.full(len(starts), -1)
    if not len(starts) or not len(targets):
        return out
    d, j = cKDTree(targets).query(starts, k=3, distance_upper_bound=float(np.max(radius)))
    cand = [(d[i, m], i, j[i, m]) for i in range(len(starts)) for m in range(3)
            if np.isfinite(d[i, m]) and d[i, m] <= radius[i]]
    used = set()
    for _, i, jj in sorted(cand):
        if out[i] < 0 and jj not in used:
            out[i] = jj
            used.add(jj)
    return out


class ShakeTheBox:
    """Frame-by-frame Shake-The-Box. Call :meth:`process` for each frame in order, then :meth:`tracks`."""

    def __init__(self, model: ParticleImage, cals: list, cpar: Any, vpar: Any, tpar: Any, *, max_disp: float,
                 init_frames: int = 4, min_long: int = 4, ipr_loops: int = 3, init_ipr_loops: int = 4,
                 detector: str = "peaks", ghost: float = 0.3, max_move_px: float = 1.5, link_px: float = 2.0,
                 shake_rounds: int = 4, field_radius: float | None = None, neighbour_radius: float | None = None,
                 ratio: float | None = None, move_in_image: bool = False):
        self.model, self.cals, self.cpar, self.vpar, self.tpar = model, cals, cpar, vpar, tpar
        self.max_disp, self.init_frames, self.min_long = max_disp, init_frames, min_long
        self.ipr_loops, self.init_ipr_loops, self.detector = ipr_loops, init_ipr_loops, detector
        self.ghost, self.max_move_px, self.link_px, self.shake_rounds = ghost, max_move_px, link_px, shake_rounds
        self.field_radius, self.neighbour_radius = field_radius, neighbour_radius
        self.ratio = ratio
        self.move_in_image = move_in_image
        self.long: list = []
        self.short: list = []
        self.done: list = []
        self.first: list = []  # (frame, IPRResult) of the first frames
        self.log: list = []

    # -- helpers -------------------------------------------------------------------------------------------------
    def _ipr(self, images: list, loops: int, known: np.ndarray | None = None,
             known_amp: np.ndarray | None = None) -> IPRResult:
        return reconstruct(images, self.model, self.cals, self.cpar, self.vpar, self.tpar, loops=loops,
                           shake_rounds=self.shake_rounds, ghost=self.ghost, detector=self.detector, known=known,
                           known_amp=known_amp, ratio=self.ratio)

    def _spacing(self, points: np.ndarray) -> float:
        if len(points) < 2:
            return self.max_disp
        d, _ = cKDTree(points).query(points, k=2)
        return float(np.median(d[:, 1]))

    def _velocity_near(self, at: np.ndarray, radius: float) -> np.ndarray:
        """(N, 3) the median last displacement of the long tracks within ``radius`` of each point (0: none)."""
        out = np.zeros((len(at), 3))
        heads = [t for t in self.long if len(t) >= 2]
        if not heads or not len(at):
            return out
        pos = np.array([t.points[-1] for t in heads])
        vel = np.array([t.points[-1] - t.points[-2] for t in heads])
        for k, near in enumerate(cKDTree(pos).query_ball_point(at, radius)):
            if near:
                out[k] = np.median(vel[near], axis=0)
        return out

    # -- the two phases ------------------------------------------------------------------------------------------
    def _start(self) -> None:
        """Link the first frames through the displacement field; tracks through all of them are long."""
        frames = [f for f, _ in self.first]
        res = [r for _, r in self.first]
        tracks = [Track([p], [frames[0]], a) for p, a in zip(res[0].points, res[0].amp, strict=True)]
        for k in range(1, len(res)):
            heads = [t for t in tracks if t.frames[-1] == frames[k - 1]]
            p0 = np.array([t.points[-1] for t in heads]).reshape(-1, 3)
            p1 = res[k].points
            radius = self.field_radius or 4.0 * self._spacing(p1)
            disp = displacement_field(p0, p1, self.max_disp, radius)
            tol = self.link_px * pixel_size_mm(p0 + disp, self.cals, self.cpar) if len(p0) else np.zeros(0)
            to = link(p0 + disp, p1, tol)
            for t, j in zip(heads, to, strict=True):
                if j >= 0:
                    t.points.append(p1[j])
                    t.frames.append(frames[k])
                    t.amp = res[k].amp[j]
            taken = set(to[to >= 0].tolist())
            tracks += [Track([p1[j]], [frames[k]], res[k].amp[j]) for j in range(len(p1)) if j not in taken]
        last = frames[-1]
        alive = [t for t in tracks if t.frames[-1] == last]
        self.long = [t for t in alive if len(t) >= self.min_long]
        self.short = [t for t in alive if len(t) < self.min_long]
        self.first = []

    def _converge(self, frame: int, images: list) -> None:
        shape = images[0].shape
        stats = dict(frame=frame, long_in=len(self.long))
        # 1-2: predict and shake the long tracks
        pred = predict(self.long)
        amp0 = np.array([t.amp for t in self.long]).reshape(-1, len(self.cals))
        seen = visible(project(pred, self.cals, self.cpar), shape, self.model.radius + 1).sum(axis=1) >= 2
        lo_x, hi_x = self.vpar.X_lay[0], self.vpar.X_lay[1]
        inside = (pred[:, 0] >= lo_x) & (pred[:, 0] <= hi_x) & (pred[:, 2] >= self.vpar.Zmin_lay[0]) & (
            pred[:, 2] <= self.vpar.Zmax_lay[0])
        go = np.flatnonzero(seen & inside)
        exit_ = [self.long[i] for i in np.flatnonzero(~(seen & inside))]
        sh = shake(images, pred[go], self.model, self.cals, self.cpar, amp=amp0[go], step_px=0.5,
                   rounds=self.shake_rounds)
        if self.move_in_image:  # how far the images moved (root mean square over the cameras that see it)
            step = np.linalg.norm(project(sh.points, self.cals, self.cpar) - project(pred[go], self.cals, self.cpar),
                                  axis=2)
            moved = np.sqrt(np.nanmean(np.where(sh.seen, step, np.nan) ** 2, axis=1))
        else:
            moved = np.linalg.norm(sh.points - pred[go], axis=1) / pixel_size_mm(pred[go], self.cals, self.cpar)
        score = brightness_score(sh, self.model)
        ok = (score >= self.ghost) & (moved <= self.max_move_px)
        length = np.array([len(self.long[i]) for i in go], float)
        idx = np.flatnonzero(ok)
        idx = idx[_unique(sh.points[idx], length[idx], pixel_size_mm(sh.points[idx], self.cals, self.cpar))]
        kept = [self.long[go[i]] for i in idx]
        lost = [self.long[go[i]] for i in np.setdiff1d(np.arange(len(go)), idx)]
        # 3: IPR on what the tracked particles leave
        res = self._ipr(images, self.ipr_loops, known=sh.points[idx], known_amp=sh.amp[idx])
        extended = np.zeros(len(kept), bool)
        for p, a, s in zip(res.points, res.amp, res.source, strict=True):
            if s >= 0:
                t = kept[s]
                t.points.append(p)
                t.frames.append(frame)
                t.amp = a
                extended[s] = True
        stats.update(faded=int((score < self.ghost).sum()), moved=int(((score >= self.ghost)
                     & (moved > self.max_move_px)).sum()), merged=int(ok.sum() - len(idx)),
                     not_kept=int((~extended).sum()))
        lost += [t for t, e in zip(kept, extended, strict=True) if not e]
        self.long = [t for t, e in zip(kept, extended, strict=True) if e]
        # 4: short tracks to the new particles
        new = np.flatnonzero(res.source < 0)
        p_new = res.points[new]
        last = np.array([t.points[-1] for t in self.short]).reshape(-1, 3)
        radius = self.neighbour_radius or 3.0 * self._spacing(res.points)
        guess = last + self._velocity_near(last, radius)
        own = np.array([len(t) >= 2 for t in self.short], bool)
        if own.any():  # no long track nearby: the short track's own velocity
            no_near = np.all(guess == last, axis=1) & own
            guess[no_near] = predict([self.short[i] for i in np.flatnonzero(no_near)]) if no_near.any() else guess[
                no_near]
        tol = self.link_px * pixel_size_mm(guess, self.cals, self.cpar) if len(guess) else np.zeros(0)
        to = link(guess, p_new, tol)
        short = []
        for t, j in zip(self.short, to, strict=True):
            if j >= 0:
                t.points.append(p_new[j])
                t.frames.append(frame)
                t.amp = res.amp[new[j]]
                short.append(t)
        taken = set(to[to >= 0].tolist())
        short += [Track([p_new[j]], [frame], res.amp[new[j]]) for j in range(len(p_new)) if j not in taken]
        # 5: promote
        self.long += [t for t in short if len(t) >= self.min_long]
        self.short = [t for t in short if len(t) < self.min_long]
        self.done += [t for t in exit_ + lost if len(t) >= self.min_long]
        stats.update(exit=len(exit_), lost=len(lost), ipr_points=len(res.points), new=len(new), long_out=len(self.long),
                     short_out=len(self.short))
        self.log.append(stats)

    # -- public --------------------------------------------------------------------------------------------------
    def process(self, frame: int, images: list) -> None:
        images = [np.asarray(im, float) for im in images]
        if self.first is not None and (len(self.first) < self.init_frames and not self.long):
            self.first.append((frame, self._ipr(images, self.init_ipr_loops)))
            if len(self.first) == self.init_frames:
                self._start()
            return
        self._converge(frame, images)

    def tracks(self) -> list:
        """Every track of ``min_long`` points or more: (positions (n, 3), frames (n,))."""
        return [(np.array(t.points), np.array(t.frames)) for t in self.done + self.long if len(t) >= self.min_long]
