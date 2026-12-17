"""Draw tracks of a recording with both fits of ``vsc.trajfit``: to the triangulated points, and to the blobs.

Reads the stored correspondences and linkage (read only), fits a cubic in time to ``--length`` frames of every track,
says how far apart the two fits are over all of them, and draws two: a typical one and one where they differ much.

    uv run python -m openptv2.vsc.trajshow <parameters.yaml> --out <folder> [--length 9]
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.vsc.dumbbell import triangulate
from openptv2.vsc.frame import _project
from openptv2.vsc.trajfit import _basis, fit_images, fit_points

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def stored_tracks(store: Any, frames: list, length: int, n_cams: int) -> tuple:
    """Blob centres (n, length, C, 2) of the linked tracks that start in ``frames[0::length]``, and their first frames."""
    tracks, starts = [], []
    for first in frames[0::length]:
        span = range(first, first + length)
        if span[-1] > frames[-1]:
            break
        data = []
        for f in span:
            _, ids = store.read_correspondences(f)
            targets = [np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(n_cams)]
            data.append((np.asarray(ids)[:, :n_cams], targets, np.asarray(store.read_linkage(f)[1])))
        for i in range(len(data[0][0])):
            chain = [i]
            for k in range(length - 1):
                links = data[k][2]
                j = int(links[chain[-1]]) if chain[-1] < len(links) else -1
                if j < 0 or j >= len(data[k + 1][0]):
                    break
                chain.append(j)
            if len(chain) < length:
                continue
            obs = np.full((length, n_cams, 2), np.nan)
            for k, j in enumerate(chain):
                ids, targets, _ = data[k]
                for c in range(n_cams):
                    if ids[j, c] >= 0:
                        obs[k, c] = targets[c][ids[j, c], 1:3]
            tracks.append(obs)
            starts.append(first)
    return np.stack(tracks), np.array(starts)


def draw(path: Path, title: str, obs: np.ndarray, points: np.ndarray, coef3d: np.ndarray, coefim: np.ndarray, cals: list,
         cpar: Any) -> None:
    """One track: its path in every camera image, the distance of each blob from each curve, and x, y, z in time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    length, n_cams = obs.shape[:2]
    order = coefim.shape[0] - 1
    t = np.arange(length) - length // 2
    fine = np.linspace(t[0], t[-1], 200)
    curve = {name: np.stack([fine**k for k in range(order + 1)], axis=1) @ c for name, c in (("3d", coef3d), ("im", coefim))}
    at = {name: _basis(length, order) @ c for name, c in (("3d", coef3d), ("im", coefim))}
    fig, axes = plt.subplots(3, n_cams, figsize=(3.4 * n_cams, 10), constrained_layout=True)
    for a in axes.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(GRID)
        a.tick_params(colors=MUTED, labelsize=8)
    styles = {"3d": (ORANGE, "--", "fit to 3D points (usual)"), "im": (BLUE, "-", "fit to blob centres (twist 3)")}
    for c in range(n_cams):
        a = axes[0, c]
        pixel_curves = {n: _project(curve[n], cals, cpar)[:, c] for n in curve}
        origin = np.nanmean(obs[:, c], axis=0)
        on_curve = _project(at["im"], cals, cpar)[:, c] - origin
        for n, xy in pixel_curves.items():
            colour, dash, label = styles[n]
            a.plot(*(xy - origin).T, color=colour, ls=dash, lw=2, label=label)
        blobs = obs[:, c] - origin
        seen = np.isfinite(blobs[:, 0])
        for k in np.flatnonzero(seen):
            a.plot([blobs[k, 0], on_curve[k, 0]], [blobs[k, 1], on_curve[k, 1]], color=MUTED, lw=1)
        a.plot(*blobs[seen].T, "o", color=INK, ms=5, label="blob centre found")
        if (~seen).any():
            a.plot(*on_curve[~seen].T, "o", mfc="none", mec=INK, ms=9, label="no blob in this frame")
        for end in (0, length - 1):
            a.annotate(f"frame {end + 1}", on_curve[end], fontsize=7, color=MUTED, xytext=(4, 4), textcoords="offset points")
        a.set_aspect("equal", adjustable="datalim")
        a.invert_yaxis()
        a.set_title(f"camera {c + 1}: image [px]", fontsize=9, color=INK)
        b = axes[1, c]
        for n in ("3d", "im"):
            colour, dash, _ = styles[n]
            d = np.linalg.norm(obs[:, c] - _project(at[n], cals, cpar)[:, c], axis=1)
            b.plot(t + length // 2 + 1, d, color=colour, ls=dash, lw=2, marker="o", ms=4)
        b.set_ylim(bottom=0)
        b.grid(axis="y", color=GRID)
        b.set_title(f"camera {c + 1}: blob to curve [px]", fontsize=9, color=INK)
        b.set_xlabel("frame", fontsize=8, color=MUTED)
    axes[1, 0].set_ylim(0, max(a.get_ylim()[1] for a in axes[1]))
    for a in axes[1, 1:]:
        a.set_ylim(axes[1, 0].get_ylim())
    for i, name in enumerate("xyz"):
        a = axes[2, i]
        mean = np.nanmean(points[:, i])
        a.plot(t + length // 2 + 1, 1e3 * (points[:, i] - mean), "o", color=INK, ms=4, label="triangulated point")
        for n in ("3d", "im"):
            colour, dash, _ = styles[n]
            a.plot(fine + length // 2 + 1, 1e3 * (curve[n][:, i] - mean), color=colour, ls=dash, lw=2)
        a.grid(axis="y", color=GRID)
        a.set_title(f"{name}{' (depth)' if name == 'z' else ''} in time [um from mean]", fontsize=9, color=INK)
        a.set_xlabel("frame", fontsize=8, color=MUTED)
    a = axes[2, n_cams - 1] if n_cams > 3 else None
    if a is not None:
        gap = 1e3 * np.linalg.norm(at["3d"] - at["im"], axis=1)
        a.plot(t + length // 2 + 1, gap, color=INK, lw=2, marker="o", ms=4)
        a.set_ylim(bottom=0)
        a.grid(axis="y", color=GRID)
        a.set_title("distance between the two fits [um]", fontsize=9, color=INK)
        a.set_xlabel("frame", fontsize=8, color=MUTED)
    for a in axes[1]:
        a.set_xlim(0.5, length + 0.5)
    handles = {}
    for a in axes[0]:
        handles.update({label: h for h, label in zip(*a.get_legend_handles_labels(), strict=True)})
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    from openptv2.vsc.heldout import load

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--length", type=int, default=9)
    parser.add_argument("--spans", type=int, default=12, help="pieces of the recording to take tracks from")
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        s = load(args.yaml_file)
    n_cams = len(s.cals)
    all_frames = sorted(int(k.split("_")[1]) for k in s.store.root["targets/cam_0"].keys())
    frames = all_frames[: args.spans * args.length]
    obs, starts = stored_tracks(s.store, frames, args.length, n_cams)
    count = np.isfinite(obs[..., 0]).sum(axis=2)
    with contextlib.redirect_stdout(io.StringIO()):
        points = triangulate(obs.reshape(-1, n_cams, 2), s.cals, s.cpar, s.vpar).reshape(len(obs), args.length, 3)
    plain = fit_points(points, (count >= 2) & np.isfinite(points).all(axis=2), 3)
    image = fit_images(obs, plain, s.cals, s.cpar, 0.2, huber=2.0, iterations=4)
    phi = _basis(args.length, 3)
    gap = 1e3 * np.linalg.norm(np.einsum("tk,nki->nti", phi, plain - image), axis=2)
    size = np.sqrt(np.mean(gap**2, axis=1))
    print(f"{len(obs)} tracks of {args.length} frames; {100 * np.mean(count < n_cams):.0f} % of the points miss a camera.")
    print(f"Distance between the two fits (rms over a track): median {np.median(size):.0f} um, 90 % below "
          f"{np.percentile(size, 90):.0f} um, 99 % below {np.percentile(size, 99):.0f} um.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # draw particles that move enough for their path to show above the noise: the faster quarter
    moved = np.linalg.norm(obs - obs[:, :1], axis=3)  # (n, L, C): px from the first frame; NaN where unseen
    travel = np.where(np.isfinite(moved), moved, 0.0).max(axis=1)  # (n, C)
    travel = np.median(travel, axis=1)
    fast = travel >= np.percentile(travel, 75)
    print(f"Drawn from the faster quarter of the tracks (more than {np.percentile(travel, 75):.1f} px in {args.length} frames).")
    mixed = np.flatnonzero((count < n_cams).any(axis=1) & np.isfinite(size) & fast)
    for name, quantile in (("typical", 0.5), ("large_difference", 0.95)):
        i = int(mixed[np.argmin(np.abs(size[mixed] - np.quantile(size[mixed], quantile)))])
        file = out / f"track_{name}.png"
        draw(file, f"A track from frame {starts[i]}: the two fits differ by {size[i]:.0f} um rms "
                   f"({'the median' if quantile == 0.5 else 'more than in 95 % of the tracks'})",
             obs[i], points[i], plain[i], image[i], s.cals, s.cpar)
        print(file)


if __name__ == "__main__":
    main()
