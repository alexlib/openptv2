"""Pure-Python Multi-Camera Self-Calibration (Svoboda, Martinec, Pajdla) + Stage 2 handoff.

Implements Idea 1: cold-start calibration from a single moving bright particle
seen by >= 3 cameras with no initial ``.ori`` guess, followed by OpenPTV2
refractive joint bundle adjustment (``selfcal.joint_self_calibrate``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import rq
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from openptv2.algorithms.calibration import Calibration
from openptv2.calibration_import import calibration_from_opencv
from openptv2.selfcal import SelfCalResult, joint_self_calibrate


@dataclass
class SvobodaResult:
    """Output of Stage 1 Svoboda pinhole calibration."""

    cals: list[Calibration]
    K_px: list[np.ndarray]
    R: list[np.ndarray]
    t: list[np.ndarray]
    xyz: np.ndarray
    reproj_rms_px: float
    inlier_mask: np.ndarray


def _normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization for (N, 2) points."""
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    rms = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    scale = np.sqrt(2.0) / max(rms, 1e-9)
    T = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    hom = np.column_stack([pts, np.ones(len(pts))])
    norm = (T @ hom.T).T[:, :2]
    return norm, T


def _eight_point_F(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Normalized 8-point fundamental matrix ``x2^T F x1 = 0``."""
    n1, T1 = _normalize_points_2d(p1)
    n2, T2 = _normalize_points_2d(p2)
    A = np.column_stack(
        [
            n2[:, 0] * n1[:, 0],
            n2[:, 0] * n1[:, 1],
            n2[:, 0],
            n2[:, 1] * n1[:, 0],
            n2[:, 1] * n1[:, 1],
            n2[:, 1],
            n1[:, 0],
            n1[:, 1],
            np.ones(len(n1)),
        ]
    )
    _, _, vt = np.linalg.svd(A)
    F_norm = vt[-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F_norm)
    S[-1] = 0.0
    F_norm = U @ np.diag(S) @ Vt
    F = T2.T @ F_norm @ T1
    nrm = np.linalg.norm(F)
    return np.asarray(F / nrm if nrm > 0 else F, dtype=float)


def _sampson_distance(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """First-order geometric (Sampson) error in pixels."""
    h1 = np.column_stack([p1, np.ones(len(p1))])
    h2 = np.column_stack([p2, np.ones(len(p2))])
    Fx1 = (F @ h1.T).T
    Ftx2 = (F.T @ h2.T).T
    num = np.sum(h2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-12
    return np.asarray(np.sqrt(num / den), dtype=float)


def ransac_fundamental(
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    thresh_px: float = 5.0,
    n_iters: int = 600,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC fundamental matrix ``x2^T F x1 = 0`` returning ``(F, inlier_mask)``."""
    n = len(p1)
    if n < 8:
        raise ValueError(f"Need at least 8 points for F, got {n}")
    rng = np.random.default_rng(seed)
    best_F = _eight_point_F(p1, p2)
    best_inliers = _sampson_distance(best_F, p1, p2) < thresh_px
    best_count = int(best_inliers.sum())

    for _ in range(n_iters):
        idx = rng.choice(n, size=8, replace=False)
        F_cand = _eight_point_F(p1[idx], p2[idx])
        inl = _sampson_distance(F_cand, p1, p2) < thresh_px
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl
            best_F = F_cand

    if best_count >= 8:
        best_F = _eight_point_F(p1[best_inliers], p2[best_inliers])
        best_inliers = _sampson_distance(best_F, p1, p2) < thresh_px
    return best_F, best_inliers


def _reject_pairwise_outliers(
    obs_px: np.ndarray,
    *,
    thresh_px: float = 5.0,
    seed: int = 0,
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Filter per-camera outlier observations via pairwise RANSAC fundamental matrices."""
    n_pts, n_cams, _ = obs_px.shape
    cleaned = obs_px.copy()
    valid = np.isfinite(cleaned[..., 0]) & np.isfinite(cleaned[..., 1])
    votes = np.zeros((n_pts, n_cams), dtype=int)
    pair_count = np.zeros((n_pts, n_cams), dtype=int)
    F_map: dict[tuple[int, int], np.ndarray] = {}

    for i in range(n_cams):
        for j in range(i + 1, n_cams):
            both = np.flatnonzero(valid[:, i] & valid[:, j])
            if len(both) < 12:
                continue
            F_ij, inl = ransac_fundamental(
                cleaned[both, i], cleaned[both, j], thresh_px=thresh_px, seed=seed + i * 31 + j
            )
            F_map[(i, j)] = F_ij
            F_map[(j, i)] = F_ij.T
            pair_count[both, i] += 1
            pair_count[both, j] += 1
            votes[both[inl], i] += 1
            votes[both[inl], j] += 1

    # Drop observations that fail consensus on any pair (for >=3 cams) or all pairs (2 cams)
    if n_cams >= 3:
        bad = (pair_count > 0) & (votes < pair_count)
    else:
        bad = (pair_count > 0) & (votes == 0)
    cleaned[bad] = np.nan
    return cleaned, F_map


def _left_epipole(F_ij: np.ndarray) -> np.ndarray:
    """Epipole ``e_j`` in image ``j`` where ``F_ij^T e_j = 0``."""
    _, _, vt = np.linalg.svd(F_ij.T)
    e = vt[-1]
    return np.asarray(e / (np.linalg.norm(e) + 1e-12), dtype=float)


def _estimate_projective_depths_and_fill(
    obs_px: np.ndarray,
    F_map: dict[tuple[int, int], np.ndarray],
    imx: int,
    imy: int,
    *,
    n_fill_iters: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sturm-Triggs projective depth estimation + rank-4 missing-data completion.

    Works in centered-normalized image coordinates so SVD is well-conditioned.
    Returns ``(P_proj (3C, 4), X_proj (4, N), T_norm (3, 3))``.
    """
    n_pts, n_cams, _ = obs_px.shape
    cx, cy = 0.5 * imx, 0.5 * imy
    sc = 0.5 * max(imx, imy)
    T_norm = np.array([[1.0 / sc, 0.0, -cx / sc], [0.0, 1.0 / sc, -cy / sc], [0.0, 0.0, 1.0]])
    T_inv = np.linalg.inv(T_norm)

    valid = np.flatnonzero((np.isfinite(obs_px[..., 0]).sum(axis=1)) >= 2)
    pts = obs_px[valid]
    n_v = len(pts)
    mask = np.isfinite(pts[..., 0]) & np.isfinite(pts[..., 1])

    # Normalized homogeneous coordinates (C, N, 3)
    x_norm = np.zeros((n_cams, n_v, 3), dtype=float)
    for c in range(n_cams):
        ok = mask[:, c]
        hom = np.column_stack([pts[ok, c], np.ones(ok.sum())])
        x_norm[c, ok] = (T_norm @ hom.T).T

    # Reference camera = highest observation count
    ref = int(np.argmax(mask.sum(axis=0)))
    lam = np.ones((n_cams, n_v), dtype=float)

    # Propagate depths from reference camera via F_ref_c
    for c in range(n_cams):
        if c == ref:
            continue
        if (ref, c) not in F_map:
            continue
        # Convert F to normalized coords: x_c^T F_norm x_ref = 0
        F_nc = T_inv.T @ F_map[(ref, c)] @ T_inv
        e_c = _left_epipole(F_nc)
        both = mask[:, ref] & mask[:, c]
        for k in np.flatnonzero(both):
            exx = np.cross(e_c, x_norm[c, k])
            denom = float(np.dot(exx, exx))
            if denom > 1e-12:
                num = float(np.dot(exx, F_nc @ x_norm[ref, k]))
                lam[c, k] = num / denom

    # Normalize signs & magnitudes per point
    for pt_k in range(n_v):
        if lam[ref, pt_k] < 0:
            lam[:, pt_k] *= -1.0

    # Build measurement matrix W (3C, N) and fill missing entries via iterative rank-4 SVD
    W = np.zeros((3 * n_cams, n_v), dtype=float)
    W_mask = np.zeros((3 * n_cams, n_v), dtype=bool)
    for c in range(n_cams):
        ok = mask[:, c]
        W[3 * c : 3 * c + 3, ok] = (lam[c, ok, None] * x_norm[c, ok]).T
        W_mask[3 * c : 3 * c + 3, ok] = True

    # Initialize missing entries with row medians
    row_med = np.where(W_mask, W, 0.0).mean(axis=1, keepdims=True)
    W_cur = np.where(W_mask, W, row_med)

    for _ in range(n_fill_iters):
        # Balance camera rows
        U, S, Vt = np.linalg.svd(W_cur, full_matrices=False)
        W_rank4 = (U[:, :4] * S[:4]) @ Vt[:4, :]
        if np.all(W_mask):
            W_cur = W_rank4
            break
        W_cur = np.where(W_mask, W, W_rank4)

    U, S, Vt = np.linalg.svd(W_cur, full_matrices=False)
    sq = np.sqrt(np.maximum(S[:4], 1e-12))
    P_proj = U[:, :4] * sq[None, :]
    X_proj = sq[:, None] * Vt[:4, :]
    return P_proj, X_proj, T_norm


def _rq_decomposition(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose 3x3 ``M = K @ R`` with upper-triangular ``K`` (positive diag) and ``det(R) = +1``."""
    K, R = rq(M)
    signs = np.sign(np.diag(K))
    signs[signs == 0] = 1.0
    D = np.diag(signs)
    K = K @ D
    R = D @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    K /= K[2, 2]
    return K, R


def _euclidean_stratify(
    P_proj: np.ndarray,
    X_proj: np.ndarray,
    T_norm: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Upgrade projective ``(P_proj, X_proj)`` to Euclidean ``(K_px, R, t, X_3d)`` via DAQ."""
    n_cams = P_proj.shape[0] // 3

    # Symmetric 4x4 Omega* parameterized by 10 entries:
    # (0,0),(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]

    def _basis(idx: int) -> np.ndarray:
        E = np.zeros((4, 4), dtype=float)
        i, j = pairs[idx]
        E[i, j] = 1.0
        E[j, i] = 1.0
        return E

    rows = []
    for c in range(n_cams):
        Pc = P_proj[3 * c : 3 * c + 3]
        # Each basis matrix gives a 3x3 M_k = Pc @ E_k @ Pc.T
        Ms = [Pc @ _basis(k) @ Pc.T for k in range(10)]
        # 1. zero skew: M[0, 1] = 0
        rows.append([M[0, 1] for M in Ms])
        # 2. principal point near (0, 0) in normalized coords: M[0, 2] = 0, M[1, 2] = 0
        rows.append([M[0, 2] for M in Ms])
        rows.append([M[1, 2] for M in Ms])
        # 3. square pixels: M[0, 0] - M[1, 1] = 0
        rows.append([M[0, 0] - M[1, 1] for M in Ms])

    A = np.asarray(rows, dtype=float)
    _, _, vt = np.linalg.svd(A)
    q = vt[-1]

    Omega = np.zeros((4, 4), dtype=float)
    for k, (i, j) in enumerate(pairs):
        Omega[i, j] = q[k]
        Omega[j, i] = q[k]

    # Enforce PSD rank-3: Omega = H diag(1,1,1,0) H^T
    eigvals, eigvecs = np.linalg.eigh(Omega)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    if eigvals[0] + eigvals[1] + eigvals[2] < 0:
        eigvals = -eigvals
        eigvals = eigvals[::-1]
        eigvecs = eigvecs[:, ::-1]

    pos_eigs = np.maximum(eigvals[:3], 1e-9)
    H = np.column_stack([eigvecs[:, :3] * np.sqrt(pos_eigs), eigvecs[:, 3]])
    H_inv = np.linalg.inv(H)

    P_eucl = P_proj @ H
    X_hom = H_inv @ X_proj
    X_3d = X_hom[:3] / np.where(np.abs(X_hom[3:4]) > 1e-12, X_hom[3:4], 1e-12)

    T_inv = np.linalg.inv(T_norm)
    K_list, R_list, t_list = [], [], []
    # Check global cheirality across cameras
    z_votes = 0
    for c in range(n_cams):
        Pc = P_eucl[3 * c : 3 * c + 3]
        K_n, R_c = _rq_decomposition(Pc[:, :3])
        # Ensure det(Pc[:, :3]) sign consistency
        if np.linalg.det(Pc[:, :3]) < 0:
            Pc = -Pc
            K_n, R_c = _rq_decomposition(Pc[:, :3])
        t_c = np.linalg.solve(K_n, Pc[:, 3])
        z_cam = (R_c @ X_3d + t_c[:, None])[2]
        z_votes += int(np.sum(z_cam > 0)) - int(np.sum(z_cam < 0))
        K_px = T_inv @ K_n
        K_px /= K_px[2, 2]
        K_list.append(K_px)
        R_list.append(R_c)
        t_list.append(t_c)

    if z_votes < 0:
        X_3d = -X_3d
        t_list = [-t_c for t_c in t_list]

    return K_list, R_list, t_list, X_3d.T


def _refine_pinhole_bundle(
    obs_px: np.ndarray,
    K_list: list[np.ndarray],
    R_list: list[np.ndarray],
    t_list: list[np.ndarray],
    X_init: np.ndarray,
    *,
    max_nfev: int = 120,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray, float]:
    """Fast pinhole bundle adjustment (shared or per-cam f, cx, cy, R, t, X)."""
    n_pts, n_cams, _ = obs_px.shape
    mask = np.isfinite(obs_px[..., 0]) & np.isfinite(obs_px[..., 1])
    pt_idx, cam_idx = np.nonzero(mask)
    obs_flat = obs_px[pt_idx, cam_idx]

    # Put world frame in camera 0, scale ||t_1|| = 1
    R0 = R_list[0]
    t0 = t_list[0]
    X_c0 = (R0 @ X_init.T + t0[:, None]).T
    R_rel = [Rc @ R0.T for Rc in R_list]
    t_rel = [tc - Rc @ R0.T @ t0 for Rc, tc in zip(R_list, t_list)]
    scale = float(np.linalg.norm(t_rel[1])) if n_cams > 1 and np.linalg.norm(t_rel[1]) > 1e-9 else 1.0
    t_rel = [tc / scale for tc in t_rel]
    X_c0 = X_c0 / scale

    # Parameters per camera: [f, cx, cy, rvec(3), tvec(3)] (cam 0 has fixed R=I, t=0)
    cam_params = np.zeros((n_cams, 9), dtype=float)
    for c in range(n_cams):
        cam_params[c, 0] = 0.5 * (K_list[c][0, 0] + K_list[c][1, 1])
        cam_params[c, 1] = K_list[c][0, 2]
        cam_params[c, 2] = K_list[c][1, 2]
        cam_params[c, 3:6] = Rotation.from_matrix(R_rel[c]).as_rotvec()
        cam_params[c, 6:9] = t_rel[c]

    # Pack: cam0 intrinsics (3), free cams 1..C-1 (9*(C-1)), 3D points (3*N)
    x0 = np.concatenate([cam_params[0, :3], cam_params[1:].ravel(), X_c0.ravel()])

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cp = np.zeros((n_cams, 9), dtype=float)
        cp[0, :3] = x[:3]
        cp[1:] = x[3 : 3 + 9 * (n_cams - 1)].reshape(n_cams - 1, 9)
        pts = x[3 + 9 * (n_cams - 1) :].reshape(n_pts, 3)
        return cp, pts

    def _resid(x: np.ndarray) -> np.ndarray:
        cp, pts = _unpack(x)
        rvecs = cp[:, 3:6]
        Rmats = Rotation.from_rotvec(rvecs).as_matrix()  # (C, 3, 3)
        Xc = np.einsum("nij,nj->ni", Rmats[cam_idx], pts[pt_idx]) + cp[cam_idx, 6:9]
        z = np.where(np.abs(Xc[:, 2]) > 1e-6, Xc[:, 2], 1e-6)
        u = cp[cam_idx, 0] * (Xc[:, 0] / z) + cp[cam_idx, 1]
        v = cp[cam_idx, 0] * (Xc[:, 1] / z) + cp[cam_idx, 2]
        return np.asarray(np.column_stack([u, v]).ravel() - obs_flat.ravel(), dtype=float)

    n_cam_vars = 3 + 9 * (n_cams - 1)
    sparsity = lil_matrix((2 * len(pt_idx), len(x0)), dtype=int)
    for k, (p_i, c_i) in enumerate(zip(pt_idx, cam_idx)):
        r0, r1 = 2 * k, 2 * k + 1
        if c_i == 0:
            sparsity[r0 : r1 + 1, 0:3] = 1
        else:
            c_off = 3 + 9 * (c_i - 1)
            sparsity[r0 : r1 + 1, c_off : c_off + 9] = 1
        p_off = n_cam_vars + 3 * p_i
        sparsity[r0 : r1 + 1, p_off : p_off + 3] = 1

    res = least_squares(
        _resid,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        jac_sparsity=sparsity,
        max_nfev=max_nfev,
    )
    cp_opt, pts_opt = _unpack(res.x)
    rms = float(np.sqrt(np.mean(res.fun**2)))

    K_out, R_out, t_out = [], [], []
    for c in range(n_cams):
        f, cx, cy = cp_opt[c, :3]
        K_out.append(np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]))
        R_out.append(Rotation.from_rotvec(cp_opt[c, 3:6]).as_matrix())
        t_out.append(cp_opt[c, 6:9])
    return K_out, R_out, t_out, pts_opt, rms


def _umeyama_align(
    src_centers: np.ndarray,
    dst_centers: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity transform ``dst ≈ s * R @ src + t`` for (M, 3) point sets."""
    mu_s = src_centers.mean(axis=0)
    mu_d = dst_centers.mean(axis=0)
    cs = src_centers - mu_s
    cd = dst_centers - mu_d
    cov = (cd.T @ cs) / len(src_centers)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(cs**2, axis=1)))
    s = float(np.trace(np.diag(D) @ S)) / max(var_s, 1e-12)
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _triangulate_dlt_pair(
    P1: np.ndarray, p1: np.ndarray, P2: np.ndarray, p2: np.ndarray
) -> np.ndarray:
    """Linear DLT triangulation for (N, 2) pairs -> (N, 3)."""
    n = len(p1)
    X = np.zeros((n, 3), dtype=float)
    for k in range(n):
        A = np.vstack(
            [
                p1[k, 0] * P1[2] - P1[0],
                p1[k, 1] * P1[2] - P1[1],
                p2[k, 0] * P2[2] - P2[0],
                p2[k, 1] * P2[2] - P2[1],
            ]
        )
        _, _, vt = np.linalg.svd(A)
        Xh = vt[-1]
        X[k] = Xh[:3] / (Xh[3] if abs(Xh[3]) > 1e-12 else 1e-12)
    return X


def _decompose_essential_cheirality(
    F_0c: np.ndarray, K0: np.ndarray, Kc: np.ndarray, p0: np.ndarray, pc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose ``E = Kc^T F_0c K0`` into ``(R_c, t_c, X_3d)`` with positive depth."""
    E = Kc.T @ F_0c @ K0
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t1 = U[:, 2]
    t2 = -t1
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])

    best_score = -1
    best = (R1, t1, np.zeros((len(p0), 3)))
    for R_cand in (R1, R2):
        for t_cand in (t1, t2):
            Pc = Kc @ np.hstack([R_cand, t_cand[:, None]])
            X = _triangulate_dlt_pair(P0, p0, Pc, pc)
            z0 = X[:, 2]
            zc = (R_cand @ X.T + t_cand[:, None])[2]
            score = int(np.sum((z0 > 0) & (zc > 0)))
            if score > best_score:
                best_score = score
                best = (R_cand, t_cand, X)
    return best


def _multiview_essential_init(
    obs_px: np.ndarray,
    F_map: dict[tuple[int, int], np.ndarray],
    imx: int,
    imy: int,
    nominal_f_px: float | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Multi-view Essential-matrix initialization over a focal-length sweep."""
    n_pts, n_cams, _ = obs_px.shape
    mask = np.isfinite(obs_px[..., 0]) & np.isfinite(obs_px[..., 1])
    ref = int(np.argmax(mask.sum(axis=0)))
    cx, cy = 0.5 * imx, 0.5 * imy
    dim = float(max(imx, imy))
    f_candidates = (
        [nominal_f_px]
        if nominal_f_px is not None
        else [1.0 * dim, 2.0 * dim, 4.0 * dim, 7.0 * dim, 10.0 * dim]
    )

    best_rms = np.inf
    best_out: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray] | None = None

    # Choose partner camera with most shared points with ref
    other_cams = [c for c in range(n_cams) if c != ref and (ref, c) in F_map]
    if not other_cams:
        raise ValueError("Reference camera has no valid fundamental-matrix pairs")
    partner = max(other_cams, key=lambda c: int((mask[:, ref] & mask[:, c]).sum()))

    for f_est in f_candidates:
        K0 = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]])
        R_list = [np.eye(3) for _ in range(n_cams)]
        t_list = [np.zeros(3) for _ in range(n_cams)]
        K_list = [K0.copy() for _ in range(n_cams)]

        both_rp = mask[:, ref] & mask[:, partner]
        R_p, t_p, X_rp = _decompose_essential_cheirality(
            F_map[(ref, partner)], K0, K0, obs_px[both_rp, ref], obs_px[both_rp, partner]
        )
        R_list[partner] = R_p
        t_list[partner] = t_p

        # Build X_ref for all points seen by >= 2 cams (first from ref+partner, then others)
        X_ref = np.full((n_pts, 3), np.nan, dtype=float)
        X_ref[both_rp] = X_rp

        # Solve relative scale for remaining cameras via DLT/linear t given R_c and X_ref
        for c in other_cams:
            if c == partner:
                continue
            both_rc = mask[:, ref] & mask[:, c]
            R_c, t_c_unit, _ = _decompose_essential_cheirality(
                F_map[(ref, c)], K0, K0, obs_px[both_rc, ref], obs_px[both_rc, c]
            )
            R_list[c] = R_c
            shared = np.flatnonzero(np.isfinite(X_ref[:, 0]) & mask[:, c])
            if len(shared) >= 4:
                # Solve for t_c directly from normalized rays: [x_c]_x (R_c X + t_c) = 0
                RX = (R_c @ X_ref[shared].T).T
                xn = (obs_px[shared, c, 0] - cx) / f_est
                yn = (obs_px[shared, c, 1] - cy) / f_est
                A_t = np.zeros((2 * len(shared), 3), dtype=float)
                b_t = np.zeros(2 * len(shared), dtype=float)
                A_t[0::2, 0] = 1.0
                A_t[0::2, 2] = -xn
                b_t[0::2] = xn * RX[:, 2] - RX[:, 0]
                A_t[1::2, 1] = 1.0
                A_t[1::2, 2] = -yn
                b_t[1::2] = yn * RX[:, 2] - RX[:, 1]
                t_c, *_ = np.linalg.lstsq(A_t, b_t, rcond=None)
                t_list[c] = t_c
            else:
                t_list[c] = t_c_unit

        # Triangulate any remaining points seen by >= 2 cams
        P_mats = [K0 @ np.hstack([R_list[c], t_list[c][:, None]]) for c in range(n_cams)]
        for k in range(n_pts):
            if np.isfinite(X_ref[k, 0]):
                continue
            cams_k = np.flatnonzero(mask[k])
            if len(cams_k) >= 2:
                A_k = []
                for c_idx in cams_k:
                    u, v = obs_px[k, int(c_idx)]
                    Pc = P_mats[int(c_idx)]
                    A_k.append(u * Pc[2] - Pc[0])
                    A_k.append(v * Pc[2] - Pc[1])
                _, _, vt = np.linalg.svd(np.asarray(A_k))
                Xh = vt[-1]
                X_ref[k] = Xh[:3] / (Xh[3] if abs(Xh[3]) > 1e-12 else 1e-12)

        # Quick reprojection RMS
        errs = []
        for c in range(n_cams):
            ok = mask[:, c] & np.isfinite(X_ref[:, 0])
            if not ok.any():
                continue
            Xc = (R_list[c] @ X_ref[ok].T + t_list[c][:, None]).T
            z = np.where(np.abs(Xc[:, 2]) > 1e-6, Xc[:, 2], 1e-6)
            proj = np.column_stack([f_est * (Xc[:, 0] / z) + cx, f_est * (Xc[:, 1] / z) + cy])
            errs.append(np.sum((proj - obs_px[ok, c]) ** 2, axis=1))
        if errs:
            rms = float(np.sqrt(np.mean(np.concatenate(errs))))
            if rms < best_rms:
                best_rms = rms
                best_out = (K_list, R_list, t_list, X_ref)

    assert best_out is not None
    return best_out


def _is_sane_intrinsics(K_list: list[np.ndarray], imx: int, imy: int) -> bool:
    dim = float(max(imx, imy))
    for K in K_list:
        f = 0.5 * (K[0, 0] + K[1, 1])
        cx, cy = K[0, 2], K[1, 2]
        if not (0.3 * dim <= f <= 25.0 * dim):
            return False
        if not (0.05 * imx <= cx <= 0.95 * imx and 0.05 * imy <= cy <= 0.95 * imy):
            return False
    return True


def svoboda_calibrate(
    obs_px: np.ndarray,
    *,
    imx: int,
    imy: int,
    pix_x: float,
    pix_y: float | None = None,
    mmp_n1: float = 1.0,
    mmp_n2: float = 1.0,
    mmp_n3: float = 1.0,
    d: float = 1.0,
    ransac_thresh_px: float = 5.0,
    align_centers: np.ndarray | None = None,
    nominal_f_px: float | None = None,
    max_nfev: int = 120,
) -> SvobodaResult:
    """Cold-start multi-camera calibration from ``obs_px`` (N, C, 2) with NaNs for missing views."""
    obs = np.asarray(obs_px, float)
    n_pts, n_cams, _ = obs.shape
    if n_cams < 2:
        raise ValueError(f"Calibration requires >= 2 cameras, got {n_cams}")

    cleaned, F_map = _reject_pairwise_outliers(obs, thresh_px=ransac_thresh_px)
    valid_rows = np.flatnonzero(np.isfinite(cleaned[..., 0]).sum(axis=1) >= 2)
    if len(valid_rows) < 12:
        raise ValueError(f"Too few valid multi-camera points ({len(valid_rows)}) after RANSAC")

    use_daq = n_cams >= 3 and nominal_f_px is None
    if use_daq:
        P_proj, X_proj, T_norm = _estimate_projective_depths_and_fill(cleaned, F_map, imx, imy)
        K_list, R_list, t_list, X_3d = _euclidean_stratify(P_proj, X_proj, T_norm)
        if not _is_sane_intrinsics(K_list, imx, imy):
            K_list, R_list, t_list, X_3d = _multiview_essential_init(
                cleaned[valid_rows], F_map, imx, imy, nominal_f_px=nominal_f_px
            )
    else:
        K_list, R_list, t_list, X_3d = _multiview_essential_init(
            cleaned[valid_rows], F_map, imx, imy, nominal_f_px=nominal_f_px
        )

    # Map X_3d back to valid_rows
    K_opt, R_opt, t_opt, X_opt, rms = _refine_pinhole_bundle(
        cleaned[valid_rows], K_list, R_list, t_list, X_3d, max_nfev=max_nfev
    )

    if align_centers is not None:
        cam_centers = np.array([-Rc.T @ tc for Rc, tc in zip(R_opt, t_opt)])
        s, R_al, t_al = _umeyama_align(cam_centers, np.asarray(align_centers, float))
        X_opt = (s * (R_al @ X_opt.T) + t_al[:, None]).T
        R_new, t_new = [], []
        for Rc, tc in zip(R_opt, t_opt):
            C_new = s * (R_al @ (-Rc.T @ tc)) + t_al
            R_c_new = Rc @ R_al.T
            R_new.append(R_c_new)
            t_new.append(-R_c_new @ C_new)
        R_opt, t_opt = R_new, t_new

    cals: list[Calibration] = []
    for c in range(n_cams):
        rvec = Rotation.from_matrix(R_opt[c]).as_rotvec()
        cal, _ = calibration_from_opencv(
            K_opt[c],
            np.zeros(5),
            rvec,
            t_opt[c],
            imx=imx,
            imy=imy,
            pix_x=pix_x,
            pix_y=pix_y,
            n1=mmp_n1,
            n2=mmp_n2,
            n3=mmp_n3,
            d=d,
        )
        cals.append(cal)

    xyz_full = np.full((n_pts, 3), np.nan, dtype=float)
    xyz_full[valid_rows] = X_opt
    return SvobodaResult(
        cals=cals,
        K_px=K_opt,
        R=R_opt,
        t=t_opt,
        xyz=xyz_full,
        reproj_rms_px=rms,
        inlier_mask=np.isfinite(cleaned[..., 0]),
    )


def extract_single_particle_obs(
    detections: list[list[list[tuple[float, float, int, int]]]],
    *,
    min_sumg: int = 80,
) -> np.ndarray:
    """Build ``obs_px (N, C, 2)`` from per-frame detections, keeping frames with exactly 1 bright blob."""
    n_frames = len(detections)
    n_cams = len(detections[0]) if n_frames else 0
    obs = np.full((n_frames, n_cams, 2), np.nan, dtype=float)
    for f in range(n_frames):
        for c in range(n_cams):
            bright = [d for d in detections[f][c] if d[3] >= min_sumg]
            if len(bright) == 1:
                obs[f, c, 0] = bright[0][0]
                obs[f, c, 1] = bright[0][1]
    return obs


def calibrate_single_particle(
    obs_px: np.ndarray,
    cpar: Any,
    *,
    align_centers: np.ndarray | None = None,
    stage2: bool = True,
    max_nfev_stage1: int = 120,
    max_nfev_stage2: int = 150,
    edge_px: float = 1.0,
) -> tuple[SvobodaResult, SelfCalResult | None]:
    """Full 2-stage Idea 1 pipeline: cold-start Svoboda -> refractive ``joint_self_calibrate``."""
    mm = cpar.mm
    svo = svoboda_calibrate(
        obs_px,
        imx=int(cpar.imx),
        imy=int(cpar.imy),
        pix_x=float(cpar.pix_x),
        pix_y=float(cpar.pix_y),
        mmp_n1=float(mm.n1),
        mmp_n2=float(mm.n2[0]),
        mmp_n3=float(mm.n3),
        d=float(mm.d[0]),
        align_centers=align_centers,
        max_nfev=max_nfev_stage1,
    )
    if not stage2:
        return svo, None

    valid = np.flatnonzero(np.isfinite(svo.xyz[:, 0]))
    obs_clean = np.where(svo.inlier_mask[..., None], obs_px, np.nan)
    sc_res = joint_self_calibrate(
        obs_clean[valid],
        svo.xyz[valid],
        svo.cals,
        cpar,
        free_pp=True,
        free_radial=("k1", "k2"),
        free_decentering=False,
        edge_px=edge_px,
        ext_sigma_scale=50.0,
        max_nfev=max_nfev_stage2,
    )
    return svo, sc_res
