"""Sparse bright-particle track-based calibration (Idea 2).

Combines ``StereoCalibrationFromPTVData``'s track-matching concept (temporal
tracks matched without tight epipolar geometry) with ``openptv2``'s subpixel
detection and refractive ``joint_self_calibrate``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from openptv2.algorithms.calibration import Calibration
from openptv2.algorithms.constants import COORD_UNUSED
from openptv2.loco import pixels_to_flat
from openptv2.nonintrusive.svoboda import _reject_pairwise_outliers, svoboda_calibrate
from openptv2.orientation import point_positions
from openptv2.selfcal import SelfCalResult, joint_self_calibrate


@dataclass
class Track2D:
    """A single-camera 2-D particle trajectory."""

    cam: int
    frames: np.ndarray  # (L,) int
    xy: np.ndarray  # (L, 2) float


def filter_bright_blobs(
    detections: list[list[list[tuple[float, float, int, int]]]],
    *,
    min_sumg: int = 200,
    min_n_px: int = 6,
) -> list[list[list[tuple[float, float]]]]:
    """Keep only large/bright calibration particles, dropping dim regular tracers."""
    out: list[list[list[tuple[float, float]]]] = []
    for frame_dets in detections:
        row: list[list[tuple[float, float]]] = []
        for cam_dets in frame_dets:
            row.append([(d[0], d[1]) for d in cam_dets if d[3] >= min_sumg and d[2] >= min_n_px])
        out.append(row)
    return out


def track_2d_per_camera(
    bright_dets: list[list[list[tuple[float, float]]]],
    *,
    max_step_px: float = 25.0,
    min_len: int = 8,
) -> list[list[Track2D]]:
    """Link sparse 2-D detections into trajectories per camera."""
    n_frames = len(bright_dets)
    n_cams = len(bright_dets[0]) if n_frames else 0
    tracks_by_cam: list[list[Track2D]] = []

    for c in range(n_cams):
        active: list[tuple[list[int], list[tuple[float, float]]]] = []
        finished: list[tuple[list[int], list[tuple[float, float]]]] = []

        for f in range(n_frames):
            pts = np.asarray(bright_dets[f][c], float).reshape(-1, 2)
            if not active:
                for p in pts:
                    active.append(([f], [(float(p[0]), float(p[1]))]))
                continue
            if len(pts) == 0:
                finished.extend(active)
                active = []
                continue

            # Predict next position with linear velocity when len >= 2
            preds = np.zeros((len(active), 2), dtype=float)
            for idx, (frs, xys) in enumerate(active):
                if len(xys) >= 2 and frs[-1] == f - 1:
                    preds[idx] = np.array(xys[-1]) + (np.array(xys[-1]) - np.array(xys[-2]))
                else:
                    preds[idx] = np.array(xys[-1])

            cost = np.linalg.norm(preds[:, None, :] - pts[None, :, :], axis=2)
            row_ind, col_ind = linear_sum_assignment(cost)
            used_cols = set()
            next_active: list[tuple[list[int], list[tuple[float, float]]]] = []
            matched_rows = set()
            for r, col in zip(row_ind, col_ind):
                if cost[r, col] <= max_step_px and active[r][0][-1] >= f - 2:
                    frs, xys = active[r]
                    frs.append(f)
                    xys.append((float(pts[col, 0]), float(pts[col, 1])))
                    next_active.append((frs, xys))
                    matched_rows.add(r)
                    used_cols.add(col)

            for r, tr in enumerate(active):
                if r not in matched_rows:
                    if f - tr[0][-1] <= 1:
                        next_active.append(tr)
                    else:
                        finished.append(tr)

            for col, p in enumerate(pts):
                if col not in used_cols:
                    next_active.append(([f], [(float(p[0]), float(p[1]))]))
            active = next_active

        finished.extend(active)
        cam_tracks = [
            Track2D(cam=c, frames=np.asarray(frs, dtype=int), xy=np.asarray(xys, dtype=float))
            for frs, xys in finished
            if len(frs) >= min_len
        ]
        tracks_by_cam.append(cam_tracks)

    return tracks_by_cam


def _two_cam_epipolar_cost(
    xy_i: np.ndarray,
    xy_j: np.ndarray,
    cal_i: Calibration,
    cal_j: Calibration,
    cpar: Any,
) -> float:
    """Median 2-camera ray-miss / reprojection residual (px) using OpenPTV2 ray tracing."""
    from openptv2.loco import project_pixels

    flat = np.full((len(xy_i), 2, 2), COORD_UNUSED, dtype=float)
    flat[:, 0] = pixels_to_flat(xy_i, cal_i, cpar)
    flat[:, 1] = pixels_to_flat(xy_j, cal_j, cpar)
    xyz, _ = point_positions(flat, cpar, [cal_i, cal_j], None, method="lsq")
    xyz_a = np.asarray(xyz, float)

    errs = []
    for cal, xy_obs in ((cal_i, xy_i), (cal_j, xy_j)):
        px_proj = project_pixels(xyz_a, cal, cpar)
        errs.append(np.linalg.norm(px_proj - xy_obs, axis=1))
    return float(np.median(np.concatenate(errs)))


def _track_descriptor(tr: Track2D) -> np.ndarray:
    """5-D track descriptor à la ``SuperTrackList``: [cx, cy, major, minor, angle]."""
    pts = tr.xy
    ctr = pts.mean(axis=0)
    cov = np.cov((pts - ctr).T) if len(pts) >= 3 else np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    major = float(np.sqrt(max(vals[1], 1e-6)))
    minor = float(np.sqrt(max(vals[0], 1e-6)))
    angle = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
    return np.array([ctr[0], ctr[1], major, minor, angle], dtype=float)


def match_tracks_across_cameras(
    tracks_by_cam: list[list[Track2D]],
    *,
    init_cals: list[Calibration] | None = None,
    cpar: Any | None = None,
    max_epi_px: float = 40.0,
    min_overlap_frames: int = 8,
) -> np.ndarray:
    """Match 2-D tracks across cameras and return ``obs_px (N_pts, C, 2)``."""
    n_cams = len(tracks_by_cam)
    ref = int(np.argmax([len(t) for t in tracks_by_cam]))
    ref_tracks = tracks_by_cam[ref]
    if not ref_tracks:
        raise ValueError("No 2-D tracks found in reference camera")

    # Map (ref_idx, cam) -> matched_idx
    matches: dict[int, dict[int, int]] = {i: {ref: i} for i in range(len(ref_tracks))}

    if init_cals is not None and cpar is not None:
        # Match ref to each other camera via 2-view epipolar cost, then enforce
        # triangle closure (partner <-> c) so false 2-cam coincidences are dropped.
        for c in range(n_cams):
            if c == ref or not tracks_by_cam[c]:
                continue
            other = tracks_by_cam[c]
            cost = np.full((len(ref_tracks), len(other)), 1e6, dtype=float)
            for i, tr_r in enumerate(ref_tracks):
                map_r = {int(f): k for k, f in enumerate(tr_r.frames)}
                for j, tr_c in enumerate(other):
                    common = [f for f in tr_c.frames if int(f) in map_r]
                    if len(common) < min_overlap_frames:
                        continue
                    idx_r = [map_r[int(f)] for f in common]
                    map_c = {int(f): k for k, f in enumerate(tr_c.frames)}
                    idx_c = [map_c[int(f)] for f in common]
                    cost[i, j] = _two_cam_epipolar_cost(
                        tr_r.xy[idx_r], tr_c.xy[idx_c], init_cals[ref], init_cals[c], cpar
                    )
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, col in zip(row_ind, col_ind):
                if cost[r, col] <= max_epi_px:
                    matches[r][c] = col

        # Triangle-closure check across non-ref matched cameras
        for i, cam_map in list(matches.items()):
            other_cams = [c for c in cam_map if c != ref]
            if len(other_cams) < 2:
                continue
            keep_cams = {ref}
            for idx_a, ca in enumerate(other_cams):
                tr_a = tracks_by_cam[ca][cam_map[ca]]
                map_a = {int(f): k for k, f in enumerate(tr_a.frames)}
                consistent = 0
                for idx_b, cb in enumerate(other_cams):
                    if idx_a == idx_b:
                        continue
                    tr_b = tracks_by_cam[cb][cam_map[cb]]
                    map_b = {int(f): k for k, f in enumerate(tr_b.frames)}
                    common = [f for f in tr_a.frames if int(f) in map_b]
                    if len(common) < min_overlap_frames:
                        continue
                    err = _two_cam_epipolar_cost(
                        tr_a.xy[[map_a[int(f)] for f in common]],
                        tr_b.xy[[map_b[int(f)] for f in common]],
                        init_cals[ca],
                        init_cals[cb],
                        cpar,
                    )
                    if err <= 1.5 * max_epi_px:
                        consistent += 1
                if consistent >= 1:
                    keep_cams.add(ca)
            matches[i] = {c: cam_map[c] for c in keep_cams}
    else:
        for c in range(n_cams):
            if c == ref or not tracks_by_cam[c]:
                continue
            other = tracks_by_cam[c]
            img_scale = float(max(cpar.imx, cpar.imy)) if cpar is not None else 1000.0
            norm_w = np.array([3.0 / img_scale, 3.0 / img_scale, 1.0 / img_scale, 1.0 / img_scale, 1.0 / 90.0])
            desc_r = np.array([_track_descriptor(t) * norm_w for t in ref_tracks])
            desc_c = np.array([_track_descriptor(t) * norm_w for t in other])
            dmat = np.linalg.norm(desc_r[:, None, :] - desc_c[None, :, :], axis=2)
            fwd = np.argmin(dmat, axis=1)
            bwd = np.argmin(dmat, axis=0)
            for i, j in enumerate(fwd):
                if bwd[j] == i:
                    matches[i][c] = int(j)

    # Emit per-frame (N, C, 2) observations for matched track groups
    min_cams = 3 if n_cams >= 3 else 2
    obs_rows: list[np.ndarray] = []
    for r_idx, cam_map in matches.items():
        if len(cam_map) < min_cams:
            continue
        all_frames = sorted({int(f) for c, t_idx in cam_map.items() for f in tracks_by_cam[c][t_idx].frames})
        frame_maps = {
            c: {int(f): xy for f, xy in zip(tracks_by_cam[c][t_idx].frames, tracks_by_cam[c][t_idx].xy)}
            for c, t_idx in cam_map.items()
        }
        for f in all_frames:
            row = np.full((n_cams, 2), np.nan, dtype=float)
            for c, fmap in frame_maps.items():
                if f in fmap:
                    row[c] = fmap[f]
            if np.isfinite(row[:, 0]).sum() >= min_cams:
                obs_rows.append(row)

    if not obs_rows:
        raise ValueError("No cross-camera track matches found")
    return np.asarray(obs_rows, dtype=float)


def calibrate_sparse_particles(
    detections: list[list[list[tuple[float, float, int, int]]]],
    cpar: Any,
    *,
    init_cals: list[Calibration] | None = None,
    min_sumg: int = 200,
    min_n_px: int = 6,
    max_step_px: float = 25.0,
    max_epi_px: float = 40.0,
    max_nfev: int = 150,
    edge_px: float = 1.0,
) -> tuple[np.ndarray, SelfCalResult]:
    """Full Idea 2 pipeline: filter bright blobs -> 2-D track -> match -> refractive BA."""
    bright = filter_bright_blobs(detections, min_sumg=min_sumg, min_n_px=min_n_px)
    tracks = track_2d_per_camera(bright, max_step_px=max_step_px)
    obs_px = match_tracks_across_cameras(
        tracks, init_cals=init_cals, cpar=cpar, max_epi_px=max_epi_px
    )

    if init_cals is None:
        svo = svoboda_calibrate(
            obs_px,
            imx=int(cpar.imx),
            imy=int(cpar.imy),
            pix_x=float(cpar.pix_x),
            pix_y=float(cpar.pix_y),
            mmp_n1=float(cpar.mm.n1),
            mmp_n2=float(cpar.mm.n2[0]),
            mmp_n3=float(cpar.mm.n3),
            d=float(cpar.mm.d[0]),
        )
        valid = np.flatnonzero(np.isfinite(svo.xyz[:, 0]))
        obs_fit = np.where(svo.inlier_mask[..., None], obs_px, np.nan)[valid]
        x0 = svo.xyz[valid]
        cals_start = svo.cals
    else:
        from openptv2.loco import project_pixels

        obs_px, _ = _reject_pairwise_outliers(obs_px, thresh_px=5.0)
        flat = np.full(obs_px.shape, COORD_UNUSED, dtype=float)
        for c in range(len(init_cals)):
            ok = np.isfinite(obs_px[:, c, 0])
            if ok.any():
                flat[ok, c] = pixels_to_flat(obs_px[ok, c], init_cals[c], cpar)
        x0 = np.asarray(point_positions(flat, cpar, init_cals, None, method="lsq")[0], float)
        obs_fit = obs_px.copy()
        for c in range(len(init_cals)):
            ok = np.isfinite(obs_fit[:, c, 0]) & np.isfinite(x0[:, 0])
            if not ok.any():
                continue
            proj = project_pixels(x0[ok], init_cals[c], cpar)
            err = np.linalg.norm(proj - obs_fit[ok, c], axis=1)
            obs_fit[np.flatnonzero(ok)[err > 1.5 * max_epi_px], c] = np.nan
        keep_pts = np.isfinite(obs_fit[..., 0]).sum(axis=1) >= (3 if len(init_cals) >= 3 else 2)
        obs_fit = obs_fit[keep_pts]
        x0 = x0[keep_pts]
        cals_start = init_cals

    sc_res = joint_self_calibrate(
        obs_fit,
        x0,
        cals_start,
        cpar,
        free_pp=True,
        free_radial=("k1", "k2"),
        free_decentering=False,
        edge_px=edge_px,
        ext_sigma_scale=50.0,
        anneal=(15.0, 4.0, 1.0),
        max_nfev=max_nfev,
    )

    # Polish pass: drop any remaining track-jump observations (> 2.5 px) and re-fit
    from openptv2.loco import project_pixels

    flat2 = np.full(obs_fit.shape, COORD_UNUSED, dtype=float)
    for c in range(len(sc_res.cals)):
        ok = np.isfinite(obs_fit[:, c, 0])
        if ok.any():
            flat2[ok, c] = pixels_to_flat(obs_fit[ok, c], sc_res.cals[c], cpar)
    x2 = np.asarray(point_positions(flat2, cpar, sc_res.cals, None, method="lsq")[0], float)
    obs_pol = obs_fit.copy()
    for c in range(len(sc_res.cals)):
        ok = np.isfinite(obs_pol[:, c, 0]) & np.isfinite(x2[:, 0])
        if not ok.any():
            continue
        proj = project_pixels(x2[ok], sc_res.cals[c], cpar)
        err = np.linalg.norm(proj - obs_pol[ok, c], axis=1)
        obs_pol[np.flatnonzero(ok)[err > 2.5], c] = np.nan
    keep2 = np.isfinite(obs_pol[..., 0]).sum(axis=1) >= (3 if len(sc_res.cals) >= 3 else 2)
    if keep2.sum() >= 20:
        sc_res = joint_self_calibrate(
            obs_pol[keep2],
            x2[keep2],
            sc_res.cals,
            cpar,
            free_pp=True,
            free_radial=("k1", "k2"),
            free_decentering=False,
            edge_px=edge_px,
            ext_sigma_scale=50.0,
            max_nfev=max_nfev,
        )
        obs_fit = obs_pol[keep2]
    return obs_fit, sc_res
