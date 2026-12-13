"""Cold-start calibration from a short rigid wand / mini-dumbbell (Idea 3).

Solves the two limitations of ``openptv2.vsc.dumbbell``:
1. Works from an **unknown initial guess** by bootstrapping camera poses from
   the wand's 2-D midpoints via Stage 1 (:func:`svoboda_calibrate`).
2. Locks **absolute metric scale** deterministically from ``length_mm`` before
   handing off to ``openptv2.selfcal.joint_self_calibrate(..., dumbbell=...)``
   with ``MmLut`` multimedia refraction enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from openptv2.algorithms.calibration import Calibration
from openptv2.calibration_import import calibration_from_opencv
from openptv2.nonintrusive.svoboda import (
    SvobodaResult,
    _triangulate_dlt_pair,
    svoboda_calibrate,
)
from openptv2.selfcal import Dumbbell, SelfCalResult, joint_self_calibrate


@dataclass
class WandResult:
    """Output of cold-start short-wand calibration."""

    stage1: SvobodaResult
    scale_factor: float
    length_unscaled: float
    stage2: SelfCalResult
    obs_wand_px: np.ndarray  # (K, 2, C, 2)


def _extract_wand_frames(
    detections: list[list[list[tuple[float, float, int, int]]]],
    *,
    min_sumg: int = 80,
) -> tuple[np.ndarray, list[list[np.ndarray | None]]]:
    """Extract frames with 2 bright blobs per camera and their 2-D midpoints."""
    n_frames = len(detections)
    n_cams = len(detections[0]) if n_frames else 0
    midpoints = np.full((n_frames, n_cams, 2), np.nan, dtype=float)
    tips_by_fc: list[list[np.ndarray | None]] = []

    for f in range(n_frames):
        row: list[np.ndarray | None] = []
        for c in range(n_cams):
            bright = [(d[0], d[1]) for d in detections[f][c] if d[3] >= min_sumg]
            if len(bright) == 2:
                arr = np.asarray(bright, dtype=float)
                row.append(arr)
                midpoints[f, c] = 0.5 * (arr[0] + arr[1])
            else:
                row.append(None)
        tips_by_fc.append(row)
    return midpoints, tips_by_fc


def _disambiguate_and_scale(
    svo: SvobodaResult,
    tips_by_fc: list[list[np.ndarray | None]],
    length_mm: float,
    cpar: Any,
) -> tuple[np.ndarray, np.ndarray, list[Calibration], float, float]:
    """Resolve 2-tip correspondence per frame and lock metric scale from ``length_mm``."""
    n_frames = len(tips_by_fc)
    n_cams = len(svo.K_px)
    P_mats = [svo.K_px[c] @ np.hstack([svo.R[c], svo.t[c][:, None]]) for c in range(n_cams)]

    obs_list: list[np.ndarray] = []
    xa_list: list[np.ndarray] = []
    xb_list: list[np.ndarray] = []
    lengths_raw: list[float] = []

    for f in range(n_frames):
        cams_f = [c for c in range(n_cams) if tips_by_fc[f][c] is not None]
        if len(cams_f) < (3 if n_cams >= 3 else 2):
            continue
        ref = cams_f[0]
        p_ref = tips_by_fc[f][ref]
        assert p_ref is not None

        # Pick partner with best separation/baseline
        partner = cams_f[1]
        p_par = tips_by_fc[f][partner]
        assert p_par is not None

        # Test both tip pairings (0->0, 1->1) vs (0->1, 1->0) between ref and partner
        best_err = np.inf
        best_pair = (0, 1)
        best_X = (np.zeros(3), np.zeros(3))
        for perm in ((0, 1), (1, 0)):
            Xa = _triangulate_dlt_pair(P_mats[ref], p_ref[0:1], P_mats[partner], p_par[perm[0] : perm[0] + 1])[0]
            Xb = _triangulate_dlt_pair(P_mats[ref], p_ref[1:2], P_mats[partner], p_par[perm[1] : perm[1] + 1])[0]
            err = 0.0
            for c_idx, pts_2d in ((ref, p_ref), (partner, p_par[list(perm)])):
                for k_tip, Xk in enumerate((Xa, Xb)):
                    proj_h = P_mats[c_idx] @ np.append(Xk, 1.0)
                    proj = proj_h[:2] / (proj_h[2] if abs(proj_h[2]) > 1e-9 else 1e-9)
                    err += float(np.linalg.norm(proj - pts_2d[k_tip]))
            if err < best_err:
                best_err = err
                best_pair = perm
                best_X = (Xa, Xb)

        if best_err > 16.0:
            continue

        Xa, Xb = best_X
        wand_row = np.full((2, n_cams, 2), np.nan, dtype=float)
        wand_row[0, ref] = p_ref[0]
        wand_row[1, ref] = p_ref[1]
        wand_row[0, partner] = p_par[best_pair[0]]
        wand_row[1, partner] = p_par[best_pair[1]]

        # Project Xa, Xb into remaining cameras to assign their 2 tips
        for c in cams_f[2:]:
            pc = tips_by_fc[f][c]
            assert pc is not None
            pa_h = P_mats[c] @ np.append(Xa, 1.0)
            pb_h = P_mats[c] @ np.append(Xb, 1.0)
            pa_proj = pa_h[:2] / (pa_h[2] if abs(pa_h[2]) > 1e-9 else 1e-9)
            pb_proj = pb_h[:2] / (pb_h[2] if abs(pb_h[2]) > 1e-9 else 1e-9)
            d_01 = float(np.linalg.norm(pa_proj - pc[0]) + np.linalg.norm(pb_proj - pc[1]))
            d_10 = float(np.linalg.norm(pa_proj - pc[1]) + np.linalg.norm(pb_proj - pc[0]))
            if min(d_01, d_10) > 20.0:
                continue
            if d_01 <= d_10:
                wand_row[0, c], wand_row[1, c] = pc[0], pc[1]
            else:
                wand_row[0, c], wand_row[1, c] = pc[1], pc[0]

        if (np.isfinite(wand_row[:, :, 0]).sum(axis=1) >= (3 if n_cams >= 3 else 2)).all():
            obs_list.append(wand_row)
            xa_list.append(Xa)
            xb_list.append(Xb)
            lengths_raw.append(float(np.linalg.norm(Xb - Xa)))

    if len(obs_list) < 12:
        raise ValueError(f"Too few valid wand frames ({len(obs_list)}) after disambiguation")

    obs_wand = np.asarray(obs_list, dtype=float)  # (K, 2, C, 2)
    xa_arr = np.asarray(xa_list, dtype=float)
    xb_arr = np.asarray(xb_list, dtype=float)
    l_unscaled = float(np.median(lengths_raw))
    scale = float(length_mm / max(l_unscaled, 1e-12))

    # Rescale 3-D points & camera translations, centering point cloud at origin
    all_pts = np.vstack([xa_arr, xb_arr]) * scale
    centroid = all_pts.mean(axis=0)
    xa_scaled = xa_arr * scale - centroid
    xb_scaled = xb_arr * scale - centroid
    xyz_scaled = np.stack([xa_scaled, xb_scaled], axis=1).reshape(-1, 3)

    mm = cpar.mm
    scaled_cals: list[Calibration] = []
    for c in range(n_cams):
        Rc = svo.R[c]
        Cc = (-Rc.T @ svo.t[c]) * scale - centroid
        tc = -Rc @ Cc
        rvec = Rotation.from_matrix(Rc).as_rotvec()
        cal, _ = calibration_from_opencv(
            svo.K_px[c],
            np.zeros(5),
            rvec,
            tc,
            imx=int(cpar.imx),
            imy=int(cpar.imy),
            pix_x=float(cpar.pix_x),
            pix_y=float(cpar.pix_y),
            n1=float(mm.n1),
            n2=float(mm.n2[0]),
            n3=float(mm.n3),
            d=float(mm.d[0]),
        )
        scaled_cals.append(cal)

    return obs_wand, xyz_scaled, scaled_cals, scale, l_unscaled


def calibrate_short_wand(
    detections: list[list[list[tuple[float, float, int, int]]]],
    length_mm: float,
    cpar: Any,
    *,
    vpar: Any = None,
    min_sumg: int = 80,
    max_nfev_stage1: int = 120,
    max_nfev_stage2: int = 180,
    edge_px: float = 1.0,
) -> WandResult:
    """Cold-start calibration from a short rigid wand of known ``length_mm``."""
    midpoints, tips_by_fc = _extract_wand_frames(detections, min_sumg=min_sumg)
    mm = cpar.mm
    svo = svoboda_calibrate(
        midpoints,
        imx=int(cpar.imx),
        imy=int(cpar.imy),
        pix_x=float(cpar.pix_x),
        pix_y=float(cpar.pix_y),
        mmp_n1=float(mm.n1),
        mmp_n2=float(mm.n2[0]),
        mmp_n3=float(mm.n3),
        d=float(mm.d[0]),
        max_nfev=max_nfev_stage1,
    )

    obs_wand, xyz_scaled, scaled_cals, scale, l_unscaled = _disambiguate_and_scale(
        svo, tips_by_fc, length_mm, cpar
    )

    dumbbell = Dumbbell(obs_px=obs_wand, length_mm=length_mm, xyz0=xyz_scaled)
    n_cams = obs_wand.shape[2]

    sc_res = joint_self_calibrate(
        np.empty((0, n_cams, 2), dtype=float),
        np.empty((0, 3), dtype=float),
        scaled_cals,
        cpar,
        dumbbell=dumbbell,
        vpar=vpar,
        free_pp=True,
        free_cc=True,
        cc_sigma_mm=20.0,
        free_radial=("k1", "k2"),
        free_decentering=False,
        edge_px=edge_px,
        ext_sigma_scale=200.0,
        anneal=(5.0, 2.0, 1.0),
        max_nfev=max_nfev_stage2,
    )

    return WandResult(
        stage1=svo,
        scale_factor=scale,
        length_unscaled=l_unscaled,
        stage2=sc_res,
        obs_wand_px=obs_wand,
    )
