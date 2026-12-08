"""Twist 1: match 2D tracks, not single-frame blobs (docs/plans/2026-12-08-calibration-twists.md).

Each frame is matched on its own today, so a ghost (blobs of different particles whose rays happen to meet) has to
pass the epipolar test once. A particle's blobs form a 2D track in each camera, made without any calibration. If a
four-camera candidate is accepted only when the *same combination of 2D tracks* is a candidate in at least ``K``
frames, a ghost has to keep meeting K times: blobs of neighbouring particles drift apart in a flow with a velocity
gradient, so that is unlikely. A 2D track then belongs to at most one accepted combination (the best supported), which
also removes the ghosts that borrow one blob of a real particle.

Scored on the truth benchmark with moving particles: per frame, the share of the particles seen by all cameras whose
four blobs are accepted together (recall) and the share of accepted candidates that are wrong (ghost share), for the
per-frame test (every candidate within the band, or the matcher of openptv2) against the track test, at several
bands and ``K``.

    uv run python -m openptv2.vsc.trackmatch --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from openptv2.storage import RunStore
from openptv2.vsc import benchmark as bench
from openptv2.vsc.disparity import Candidates, candidates


def gap_tracks(frames: list, radius_px: float, max_gap: int = 2) -> list:
    """2D tracks of one camera that survive up to ``max_gap`` missed detections. ``frames``: per frame, the blob
    centres (n_f, 2) [px]. A track is continued by the blob nearest to its predicted position (last position plus
    velocity times the frames since), when the two are mutual nearest neighbours within ``radius_px``; tracks seen in
    the previous frame are served first, older ones get the blobs that are left. Returns, per frame, the track number
    of every blob."""
    pos = np.zeros((0, 2))
    vel = np.zeros((0, 2))
    last = np.zeros(0, int)
    labels = []
    for f, xy in enumerate(frames):
        xy = np.asarray(xy, float).reshape(-1, 2)
        lab = np.full(len(xy), -1, int)
        for age in range(1, max_gap + 2):
            live = np.flatnonzero(last == f - age)
            free = np.flatnonzero(lab < 0)
            if not len(live) or not len(free):
                continue
            predicted = pos[live] + vel[live] * age
            d_fw, fw = cKDTree(xy[free]).query(predicted, distance_upper_bound=radius_px)
            d_bw, bw = cKDTree(predicted).query(xy[free], distance_upper_bound=radius_px)
            ok = np.flatnonzero(np.isfinite(d_fw))
            mutual = ok[bw[fw[ok]] == ok]
            tracks, blobs = live[mutual], free[fw[mutual]]
            lab[blobs] = tracks
            vel[tracks] = np.where((vel[tracks] == 0).all(axis=1, keepdims=True), (xy[blobs] - pos[tracks]) / age,
                                   0.5 * vel[tracks] + 0.5 * (xy[blobs] - pos[tracks]) / age)
            pos[tracks] = xy[blobs]
            last[tracks] = f
        new = np.flatnonzero(lab < 0)
        lab[new] = np.arange(len(pos), len(pos) + len(new))
        pos = np.vstack([pos, xy[new]])
        vel = np.vstack([vel, np.zeros((len(new), 2))])
        last = np.concatenate([last, np.full(len(new), f)])
        labels.append(lab)
    return labels


@dataclass
class FrameData:
    pixels: list  # per camera, (n, 2) blob centres
    pnr: list  # per camera, (n,) particle of each blob (negative: spurious)
    possible: int  # particles seen by every camera


def read_frames(store: Any, frames: list, n_cams: int) -> list:
    out = []
    for f in frames:
        tg = [np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(n_cams)]
        ids = [t[:, 0].astype(int) for t in tg]
        common = set(ids[0][ids[0] >= 0].tolist())
        for i in ids[1:]:
            common &= set(i[i >= 0].tolist())
        out.append(FrameData([t[:, 1:3].copy() for t in tg], ids, len(common)))
    return out


def is_right(found: Candidates, data: FrameData) -> np.ndarray:
    p = np.stack([data.pnr[c][found.targets[:, c]] for c in range(found.targets.shape[1])], axis=1)
    return np.asarray((p >= 0).all(axis=1) & (p == p[:, :1]).all(axis=1))


def unique_greedy(found: Candidates, score: np.ndarray) -> np.ndarray:
    """Keep candidates best ``score`` first (smaller is better) while none of their blobs is taken."""
    taken: list = [set() for _ in range(found.targets.shape[1])]
    keep = np.zeros(len(found), bool)
    for i in np.argsort(score, kind="stable"):
        row = found.targets[i]
        if any(int(row[c]) in taken[c] for c in range(len(row))):
            continue
        keep[i] = True
        for c in range(len(row)):
            taken[c].add(int(row[c]))
    return keep


@dataclass
class Row:
    case: str
    band_px: float
    method: str
    right: int
    ghosts: int
    possible: int
    phantoms: int = -1  # ghosts with at most 2 blobs of one particle

    @property
    def recall(self) -> float:
        return self.right / max(self.possible, 1)

    @property
    def ghost_share(self) -> float:
        return self.ghosts / max(self.right + self.ghosts, 1)


def track_scores(found: list, labels: list) -> tuple:
    """Per frame, for every candidate: the support of its combination of 2D tracks (``labels``: per camera, per frame)
    — the number of frames in which the same combination is a candidate — and the drift of its disparity: the RMS, over
    those frames, of the change of the disparity from its mean (px). A real particle's disparity is the calibration
    error there plus noise, nearly the same from frame to frame; a ghost's changes as its particles move apart."""
    n_cams = len(labels)
    keys: list = []
    per_key: dict = {}
    for f, cand in enumerate(found):
        k = (np.stack([labels[c][f][cand.targets[:, c]] for c in range(n_cams)], axis=1) if len(cand)
             else np.zeros((0, n_cams), int))
        rows = [tuple(r) for r in k.tolist()]
        keys.append(rows)
        for i, r in enumerate(rows):
            per_key.setdefault(r, []).append(cand.disparity[i].ravel())
    stats: dict = {}
    for r, d in per_key.items():
        d_a = np.asarray(d)
        drift = float(np.sqrt(np.mean(np.sum((d_a - d_a.mean(axis=0)) ** 2, axis=1)) * len(d_a) / max(len(d_a) - 1, 1)))
        stats[r] = (len(d_a), drift if len(d_a) > 1 else float("inf"))
    support = [np.array([stats[r][0] for r in rows], int) for rows in keys]
    spread = [np.array([stats[r][1] for r in rows], float) for rows in keys]
    return support, spread


def track_test(found: list, labels: list, min_support: int, max_drift_px: float = np.inf) -> list:
    """Per frame, the mask of accepted candidates: support of at least ``min_support`` frames and a disparity drift of
    at most ``max_drift_px``; then every blob goes to at most one candidate per frame, the best supported first (ties:
    the smaller disparity)."""
    support, drift = track_scores(found, labels)
    out = []
    for cand, s, d in zip(found, support, drift, strict=True):
        rms = np.sqrt(np.mean(np.sum(cand.disparity**2, axis=2), axis=1)) if len(cand) else np.zeros(0)
        ok = (s >= min_support) & (d <= max_drift_px)
        score = np.where(ok, -s + rms / 100.0, np.inf)
        keep = unique_greedy(cand, score) & ok
        out.append(keep)
    return out


def partial_support(found: list, labels: list) -> list:
    """Per frame, for every candidate: the number of *other* frames with a candidate that shares at least all but one
    of its 2D tracks (one broken or swapped 2D track does not lose the support)."""
    n_cams = len(labels)
    keys: list = []
    seen: dict = {}
    for f, cand in enumerate(found):
        k = (np.stack([labels[c][f][cand.targets[:, c]] for c in range(n_cams)], axis=1) if len(cand)
             else np.zeros((0, n_cams), int))
        rows = []
        for r in k.tolist():
            subsets = [(drop, *r[:drop], *r[drop + 1:]) for drop in range(n_cams)]
            rows.append(subsets)
            for sub in subsets:
                seen.setdefault(sub, set()).add(f)
        keys.append(rows)
    return [np.array([len(set().union(*(seen[sub] for sub in subsets)) - {f}) for subsets in rows], int)
            for f, rows in enumerate(keys)]


def ranked(found: list, support: list, weight_px: float, cap: int = 5) -> list:
    """The per-frame best-first assignment, with the temporal support added to the rank: the score is the RMS disparity
    minus ``weight_px`` for every supporting frame (up to ``cap``). Nothing is rejected for lack of support; a supported
    candidate takes its blobs before an unsupported one."""
    out = []
    for cand, s in zip(found, support, strict=True):
        rms = np.sqrt(np.mean(np.sum(cand.disparity**2, axis=2), axis=1)) if len(cand) else np.zeros(0)
        out.append(unique_greedy(cand, rms - weight_px * np.minimum(s, cap)))
    return out


def ghost_kind(found: Candidates, data: FrameData) -> np.ndarray:
    """For every candidate the most blobs that belong to one particle (4 of 4: right; 3 of 4: a real particle with
    one wrong blob, near its true position; 2 or fewer: a phantom where there is no particle)."""
    p = np.stack([data.pnr[c][found.targets[:, c]] for c in range(found.targets.shape[1])], axis=1)
    out = np.zeros(len(p), int)
    for i, row in enumerate(p):
        real = row[row >= 0]
        out[i] = int(np.bincount(real - real.min()).max()) if len(real) else 0
    return out


def study(setup: bench.Setup, cases: dict, bands_px: tuple, supports: tuple, drifts: tuple = (), max_gap: int = 2,
          radius_px: float = 6.0, with_openptv: bool = True, weights: tuple = (0.1, 0.3)) -> list:
    pitch = float(setup.rig.cpar.pix_x)
    original = float(setup.vpar.eps0)
    rows: list[Row] = []
    n_cams = len(setup.rig.cals)
    try:
        with tempfile.TemporaryDirectory() as folder:
            for kind, sizes in cases.items():
                for size in sizes:
                    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                        warnings.simplefilter("ignore")
                        case = (bench.Case("none", 0.0, setup.rig, list(setup.rig.cals)) if kind == "none"
                                else bench.make_case(setup, kind, size))
                        path = Path(folder) / f"{kind}_{size:g}.zarr"
                        positions = bench.record(setup, case.truth, path)
                    frames = list(positions)
                    data = read_frames(RunStore(str(path), mode="r"), frames, n_cams)
                    possible = sum(d.possible for d in data)
                    labels = [gap_tracks([d.pixels[c] for d in data], radius_px, max_gap) for c in range(n_cams)]
                    name = f"{kind} {size:g} px"
                    for band in bands_px:
                        found = [candidates(d.pixels, case.model, setup.rig.cpar, setup.vpar, band, box=setup.box) for d in data]
                        right = [is_right(c, d) for c, d in zip(found, data, strict=True)]
                        rms = [np.sqrt(np.mean(np.sum(c.disparity**2, axis=2), axis=1)) for c in found]
                        greedy = [unique_greedy(c, r) for c, r in zip(found, rms, strict=True)]
                        kinds = [ghost_kind(c, d) for c, d in zip(found, data, strict=True)]

                        def add(method: str, masks: list, right: list = right, band: float = band, name: str = name,
                                kinds: list = kinds) -> None:
                            ok = sum(int((m & r).sum()) for m, r in zip(masks, right, strict=True))
                            bad = sum(int((m & ~r).sum()) for m, r in zip(masks, right, strict=True))
                            ph = sum(int((m & (k <= 2)).sum()) for m, k in zip(masks, kinds, strict=True))
                            rows.append(Row(name, band, method, ok, bad, possible, ph))

                        add("every candidate", [np.ones(len(c), bool) for c in found])
                        add("per frame, best first", greedy)
                        part = partial_support(found, labels)
                        for weight in weights:
                            masks = ranked(found, part, weight)
                            add(f"ranked by support, {weight:g} px/frame", masks)
                            add(f"ranked {weight:g}, then support>=2", [m & (v >= 2) for m, v in zip(masks, part, strict=True)])
                        for k in supports:
                            add(f"tracks, K>={k}", track_test(found, labels, k))
                            for drift in drifts:
                                add(f"tracks, K>={k}, drift<={drift:g} px", track_test(found, labels, k, drift))
                        if with_openptv:
                            setup.vpar.eps0 = band * pitch
                            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                                warnings.simplefilter("ignore")
                                m = bench.match(setup, case.model, path, positions)
                            rows.append(Row(name, band, "openptv2 matcher", m["right"], m["ghosts"], m["possible"]))
    finally:
        setup.vpar.eps0 = original
    return rows


def table(rows: list) -> str:
    out = ["| calibration error | band px | method | right | ghosts | of them phantoms | recall | ghost share | phantom share |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ph = f"{r.phantoms}" if r.phantoms >= 0 else "-"
        phs = f"{100 * r.phantoms / max(r.right + r.ghosts, 1):.2f} %" if r.phantoms >= 0 else "-"
        out.append(f"| {r.case} | {r.band_px:g} | {r.method} | {r.right} | {r.ghosts} | {ph} | {100 * r.recall:.1f} % | "
                   f"{100 * r.ghost_share:.2f} % | {phs} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--particles", type=int, default=1500)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--step", type=float, default=0.3, help="RMS step per frame [mm]")
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--bands", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--supports", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--drifts", type=float, nargs="*", default=[0.3, 0.6], help="largest disparity drift [px]")
    parser.add_argument("--radius", type=float, default=6.0, help="2D tracking search radius [px]")
    parser.add_argument("--cases", nargs="+", default=["none:0", "drift:0.5", "drift:1.0"], help="kind:size_px")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    cases: dict = {}
    for item in args.cases:
        kind, size = item.split(":")
        cases.setdefault(kind, []).append(float(size))
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), particles=args.particles, frames=args.frames,
                                       noise_px=args.noise, step_mm=args.step)
    text = table(study(setup, cases, tuple(args.bands), tuple(args.supports), tuple(args.drifts), radius_px=args.radius))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
