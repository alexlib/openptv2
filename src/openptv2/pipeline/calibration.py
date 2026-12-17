"""
Calibration functions for PyPTV.

Contains all camera calibration routines including:
- Scipy-based full calibration (interior + exterior parameters)
- Dumbbell target calibration with bundle adjustment
- Particle-based calibration

Extracted from ptv.py to reduce god-module coupling.
"""

import os
from typing import List

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from openptv2.bundle import observation_sparsity, run_bundle
from openptv2.calibration import Calibration
from openptv2.config.parameter_models import default
from openptv2.parameters import ControlParams
from openptv2.tracking_framebuf import TargetArray
from openptv2.transforms import convert_arr_pixel_to_metric

# Calibration parameter names
NAMES = ["cc", "xh", "yh", "k1", "k2", "k3", "p1", "p2", "scale", "shear", "interf"]


def _resolve_ci(path: "os.PathLike | str") -> str | None:
    """The real path of `path` on disk, tolerating a case mismatch.

    Parameter YAMLs are routinely authored on Windows, where the filesystem
    is case-insensitive, so `cam_1.TIF` and `cam_1.tif` are the same file
    there. On Linux (every cloud container) they are not, and a YAML mixing
    `cal/cam_1.TIF` in one section with `cal/cam_1.tif` in another -- legal
    on Windows, since both resolve to the one file on disk -- silently breaks
    only in the cloud. Exact match first; only scan the directory if that
    misses. None if neither the exact name nor a case-insensitive match
    exists.
    """
    from pathlib import Path

    p = Path(path)
    if p.is_file():
        return str(p)
    parent = p.parent
    if not parent.is_dir():
        return None
    target = p.name.lower()
    for candidate in parent.iterdir():
        if candidate.is_file() and candidate.name.lower() == target:
            return str(candidate)
    return None


def _addpar_for(ori: str) -> str:
    """The .addpar file that goes with an .ori file: the same name with the last ".ori" replaced."""
    return ori[: -len(".ori")] + ".addpar" if ori.endswith(".ori") else ori + ".addpar"


def calibration_files(params: dict, num_cams: int) -> list[tuple[str, str]]:
    """Each camera's calibration files (.ori, .addpar), as the parameters name them.

    One rule for every reader and writer: ``cal_ori.img_ori`` when it names a file (the calibration GUI writes
    there), otherwise ``ptv.img_cal`` + ".ori" (the old OpenPTV convention, for parameter sets without
    ``cal_ori``). ``("", "")`` for a camera neither names. Paths are returned as written (relative to the
    experiment folder), with Windows separators turned into "/"."""
    img_ori = list((params.get("cal_ori") or {}).get("img_ori") or [])
    img_cal = list((params.get("ptv") or {}).get("img_cal") or [])
    out = []
    for cam in range(num_cams):
        named = img_ori[cam] if cam < len(img_ori) else None
        if named:
            ori = str(named).replace("\\", "/")
        elif cam < len(img_cal) and img_cal[cam]:
            base = str(img_cal[cam]).replace("\\", "/")
            ori = base if base.endswith(".ori") else base + ".ori"
        else:
            out.append(("", ""))
            continue
        out.append((ori, _addpar_for(ori)))
    return out


def ignored_calibration_files(params: dict, num_cams: int) -> list[str]:
    """One line per camera whose ``ptv.img_cal`` + ".ori" names another file than the one read
    (``cal_ori.img_ori``): that file is ignored, which used to be the other way round."""
    img_cal = list((params.get("ptv") or {}).get("img_cal") or [])
    lines = []
    for cam, (ori, _addpar) in enumerate(calibration_files(params, num_cams)):
        if not ori or cam >= len(img_cal) or not img_cal[cam]:
            continue
        base = str(img_cal[cam]).replace("\\", "/")
        other = base if base.endswith(".ori") else base + ".ori"
        if os.path.normpath(other) != os.path.normpath(ori):
            lines.append(
                f"Camera {cam + 1}: calibration read from {ori} (cal_ori.img_ori); "
                f"ptv.img_cal names {other}, which is ignored"
            )
    return lines


def _read_calibrations(
    cpar: ControlParams,
    num_cams: int,
    base_dir: os.PathLike | str | None = None,
    files: list[tuple[str, str]] | None = None,
) -> List[Calibration]:
    """Read calibration files for all cameras.

    ``files`` (from ``calibration_files``) names each camera's .ori; without it the old rule applies
    (``cpar``'s calibration image name + ".ori"). Returns empty/default calibrations if files don't exist,
    which is normal for the calibration GUI before calibrations have been created.
    """
    from pathlib import Path

    cals = []
    for i_cam in range(num_cams):
        cal = Calibration()
        base_name = files[i_cam][0] if files is not None else cpar.get_cal_img_base_name(i_cam)

        if not base_name:
            print(
                f"Calibration base name missing for camera {i_cam + 1} - using defaults"
            )
            cals.append(cal)
            continue

        # Windows-authored YAMLs routinely use '\' as a separator; '/' works
        # on both platforms, '\' only on Windows.
        base_name = base_name.replace("\\", "/")

        candidates = []
        if base_dir is not None and not Path(base_name).is_absolute():
            candidates.append(Path(base_dir) / base_name)
        candidates.append(Path(base_name))

        found_ori = None
        found_addpar = None
        for cand in candidates:
            cand_str = str(cand)
            if cand_str.endswith(".ori"):
                ori_file = cand_str
                addpar_file = cand_str[:-4] + ".addpar"
            else:
                ori_file = cand_str + ".ori"
                addpar_file = cand_str + ".addpar"

            resolved_ori = _resolve_ci(ori_file)
            resolved_addpar = _resolve_ci(addpar_file)

            if resolved_ori and resolved_addpar:
                found_ori = resolved_ori
                found_addpar = resolved_addpar
                if resolved_ori != ori_file:
                    print(
                        f"  (case-insensitive match: {ori_file} -> {resolved_ori})"
                    )
                break

        if found_ori and found_addpar:
            cal.from_file(found_ori, found_addpar)
            print(f"Loaded calibration for camera {i_cam + 1} from {found_ori}")
        else:
            primary_cand = str(candidates[0])
            ori_file = (
                primary_cand
                if primary_cand.endswith(".ori")
                else (primary_cand + ".ori")
            )
            addpar_file = (
                (primary_cand[:-4] + ".addpar")
                if primary_cand.endswith(".ori")
                else (primary_cand + ".addpar")
            )
            ori_exists = _resolve_ci(ori_file) is not None
            addpar_exists = _resolve_ci(addpar_file) is not None
            missing_str = f"Missing: {ori_file if not ori_exists else ''} {addpar_file if not addpar_exists else ''}"
            if os.environ.get("OPENPTV_STORAGE") == "zarr_only":
                raise RuntimeError(
                    f"Calibration files missing for camera {i_cam + 1}: {missing_str}"
                )
            print(
                f"Calibration files not found for camera {i_cam + 1} - using defaults"
            )
            print(f"  {missing_str}")

        cals.append(cal)

    return cals


def full_scipy_calibration(
    cal: Calibration, XYZ: np.ndarray, targs: TargetArray, cpar: ControlParams, flags=[]
):
    """Full calibration using scipy.optimize"""
    from openptv2.imgcoord import image_coordinates
    from openptv2.transforms import convert_arr_metric_to_pixel

    def _residuals_k(x, cal, XYZ, xy, cpar):
        cal.set_radial_distortion(x)
        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return np.sum(residuals**2)

    def _residuals_p(x, cal, XYZ, xy, cpar):
        cal.set_decentering(x)
        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return np.sum(residuals**2)

    def _residuals_s(x, cal, XYZ, xy, cpar):
        cal.set_affine_trans(x)
        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return np.sum(residuals**2)

    def _residuals_combined(x, cal, XYZ, xy, cpar):
        cal.set_radial_distortion(x[:3])
        cal.set_decentering(x[3:5])
        cal.set_affine_trans(x[5:])

        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return residuals

    if any(flag in flags for flag in ["k1", "k2", "k3"]):
        sol = minimize(
            _residuals_k,
            cal.get_radial_distortion(),
            args=(cal, XYZ, targs, cpar),
            method="Nelder-Mead",
            tol=1e-11,
            options={"disp": True},
        )
        radial = sol.x
        cal.set_radial_distortion(radial)
    else:
        radial = cal.get_radial_distortion()

    if any(flag in flags for flag in ["p1", "p2"]):
        sol = minimize(
            _residuals_p,
            cal.get_decentering(),
            args=(cal, XYZ, targs, cpar),
            method="Nelder-Mead",
            tol=1e-11,
            options={"disp": True},
        )
        decentering = sol.x
        cal.set_decentering(decentering)
    else:
        decentering = cal.get_decentering()

    if any(flag in flags for flag in ["scale", "shear"]):
        sol = minimize(
            _residuals_s,
            cal.get_affine(),
            args=(cal, XYZ, targs, cpar),
            method="Nelder-Mead",
            tol=1e-11,
            options={"disp": True},
        )
        affine = sol.x
        cal.set_affine_trans(affine)

    else:
        affine = cal.get_affine()

    residuals = _residuals_combined(
        np.r_[radial, decentering, affine], cal, XYZ, targs, cpar
    )

    residuals /= 100

    return residuals


def dumbbell_target_func(targets, cpar, calibs, db_length, db_weight):
    """
    Calculate the ray convergence error for a set of targets and calibrations.

    Arguments:
    targets : np.ndarray
        Array of shape (num_cams, num_targets, 2), where num_cams is the number of cameras,
        num_targets is the total number of dumbbell endpoints (should be even, typically 2 per frame),
        and 2 corresponds to the (x, y) metric coordinates for each target in each camera.
    cpar : ControlParams
        A ControlParams object describing the overall setting.
    calibs : list of Calibration
        An array of per-camera Calibration objects.
    db_length : float
        Expected distance between two dumbbell points.
    db_weight : float
        Weight of the distance error in the target function.

    Returns:
    float
        The weighted ray convergence + length error measure.
    """
    from openptv2.orientation import multi_cam_point_positions

    num_cams = cpar.get_num_cams()
    num_targs = targets.shape[1]
    cpar.get_multimedia_params()

    # Prepare the result arrays
    [np.zeros((num_cams, 3)) for _ in range(2)]
    dtot = 0.0
    len_err_tot = 0.0
    dist = 0.0

    # Iterate over pairs of targets
    if num_targs % 2 != 0:
        raise ValueError("Number of targets must be even for dumbbell calibration")

    # Process each target pair
    for pt in range(0, num_targs, 2):
        # For each pair of targets (dumbbell ends)
        # Get their 2D positions in all cameras for this pair
        pair_targets = targets[:, pt : pt + 2, :]  # shape: (num_cams, 2, pos)
        # Compute their 3D positions using all cameras
        # Each column: [cam1_t1, cam2_t1, ..., camN_t1], [cam1_t2, ..., camN_t2]
        # So we need to transpose to (2, num_cams, pos)
        pair_targets = pair_targets.transpose(1, 0, 2)  # shape: (2, num_cams, pos)
        # Get 3D positions for each end
        xyz1, err1 = multi_cam_point_positions(
            pair_targets[0, np.newaxis], cpar, calibs
        )
        xyz2, err2 = multi_cam_point_positions(
            pair_targets[1, np.newaxis], cpar, calibs
        )
        # xyz1, xyz2 are (1, 3) arrays (single point)
        # Compute the distance between the two ends
        dist = np.linalg.norm(xyz1[0] - xyz2[0])
        # Accumulate squared length error for smooth objective
        len_err_tot += (dist - db_length) ** 2
        # Accumulate the ray convergence error (sum of distances from rays to intersection)
        # Use the error returned by point_positions
        dtot += err1 + err2

    # Calculate the total error
    len_err_tot /= 2.0  # since we counted pairs, divide by 2

    # Calculate the total error as a weighted sum of ray convergence and length error
    dtot /= num_targs / 2.0  # average over pairs
    if db_length <= 0:
        raise ValueError("Dumbbell length must be positive")

    if db_weight < 0:
        raise ValueError("Dumbbell weight must be non-negative")

    # Return the total error
    return dtot + db_weight * len_err_tot / (num_targs / 2.0)


def dumbbell_target_residuals(targets, cpar, calibs, db_length, db_weight):
    """Return residuals per target pair for least-squares optimization."""
    from openptv2.orientation import multi_cam_point_positions

    num_targs = targets.shape[1]
    if num_targs % 2 != 0:
        raise ValueError("Number of targets must be even for dumbbell calibration")
    if db_length <= 0:
        raise ValueError("Dumbbell length must be positive")
    if db_weight < 0:
        raise ValueError("Dumbbell weight must be non-negative")

    residuals = []
    for pt in range(0, num_targs, 2):
        pair_targets = targets[:, pt : pt + 2, :].transpose(1, 0, 2)
        xyz1, err1 = multi_cam_point_positions(
            pair_targets[0, np.newaxis], cpar, calibs
        )
        xyz2, err2 = multi_cam_point_positions(
            pair_targets[1, np.newaxis], cpar, calibs
        )
        dist = np.linalg.norm(xyz1[0] - xyz2[0])
        residuals.append(float(err1))
        residuals.append(float(err2))
        if db_weight > 0:
            residuals.append(np.sqrt(db_weight) * (dist - db_length))

    residuals = np.asarray(residuals, dtype=float)
    return np.nan_to_num(residuals, nan=1e6, posinf=1e6, neginf=-1e6)


def dumbbell_ba_residuals(
    calib_vec,
    targets,
    cpar,
    calibs,
    active_cams,
    db_length,
    db_weight,
    pos_scale=1.0,
):
    """Bundle adjustment residuals for dumbbell calibration.

    calib_vec packs active camera extrinsics and per-frame 3D endpoints.
    targets is shaped (num_cams, num_frames, 2, 2) in metric coordinates.
    """
    from openptv2.imgcoord import image_coordinates

    if db_length <= 0:
        raise ValueError("Dumbbell length must be positive")
    if db_weight < 0:
        raise ValueError("Dumbbell weight must be non-negative")

    num_cams, num_frames, num_pts, _ = targets.shape
    if num_pts != 2:
        raise ValueError("Targets must contain exactly 2 points per frame")

    active_cams = np.asarray(active_cams, dtype=bool)
    num_active = int(np.sum(active_cams))
    cam_params_len = num_active * 6
    if calib_vec.shape[0] < cam_params_len:
        raise ValueError("calib_vec too short for active camera parameters")

    calib_pars = calib_vec[:cam_params_len].reshape(-1, 2, 3)

    ptr = 0
    for cam, cal in enumerate(calibs):
        if not active_cams[cam]:
            continue
        pars = calib_pars[ptr]
        cal.set_pos(pars[0] * pos_scale)
        cal.set_angles(pars[1])
        ptr += 1

    points = calib_vec[cam_params_len:]
    expected_len = num_frames * 2 * 3
    if points.shape[0] != expected_len:
        raise ValueError(
            f"Expected {expected_len} point parameters, got {points.shape[0]}"
        )
    points = points.reshape(num_frames, 2, 3)

    mm_params = cpar.get_multimedia_params()
    residuals = []

    for frame_idx in range(num_frames):
        xyz = points[frame_idx]
        for cam in range(num_cams):
            proj = image_coordinates(xyz, calibs[cam], mm_params)
            diff = targets[cam, frame_idx] - proj
            residuals.extend(diff.ravel())

        if db_weight > 0:
            length_err = np.linalg.norm(xyz[0] - xyz[1]) - db_length
            residuals.append(np.sqrt(db_weight) * length_err)

    residuals = np.asarray(residuals, dtype=float)
    return np.nan_to_num(residuals, nan=1e6, posinf=1e6, neginf=-1e6)


def dumbbell_ba_jac_sparsity(
    targets: np.ndarray,
    active_cams: np.ndarray,
    db_weight: float,
) -> sparse.csr_matrix:
    """Return Jacobian sparsity pattern for dumbbell bundle adjustment."""
    num_cams, num_frames, num_pts, _ = targets.shape
    if num_pts != 2:
        raise ValueError("Targets must contain exactly 2 points per frame")

    active_cams = np.asarray(active_cams, dtype=bool)
    num_active = int(np.sum(active_cams))
    cam_params_len = num_active * 6

    active_index = {int(c): i for i, c in enumerate(np.flatnonzero(active_cams))}
    cam_cols: list[list[int]] = [
        list(range(active_index[cam] * 6, active_index[cam] * 6 + 6))
        if cam in active_index
        else []
        for cam in range(num_cams)
    ]
    # Residual order in dumbbell_ba_residuals: per frame, per camera, both
    # endpoints (4 rows), then the length row. Length rows are the helper's
    # interleaved extras, inserted before the next frame's first observation.
    obs_cam: list[int] = []
    obs_pt: list[int] = []
    extra_rows: list = []
    for frame_idx in range(num_frames):
        for cam_idx in range(num_cams):
            for pt in range(2):
                obs_cam.append(cam_idx)
                obs_pt.append(2 * frame_idx + pt)
        if db_weight > 0:
            before = len(obs_cam)  # first observation index of the next frame
            base = cam_params_len + 6 * frame_idx
            extra_rows.append((before, list(range(base, base + 6))))
    return observation_sparsity(
        obs_cam,
        obs_pt,
        cam_cols,
        pt_offset=cam_params_len,
        pt_width=3,
        extra_rows=extra_rows,
        n_params=cam_params_len + num_frames * 6,
    )


def calib_convergence(
    calib_vec, targets, calibs, active_cams, cpar, db_length, db_weight, pos_scale=1.0
):
    """
    Mediated the ray_convergence function and the parameter format used by
    SciPy optimization routines, by taking a vector of variable calibration
    parameters and pouring it into the Calibration objects understood by
    OpenPTV.

    Arguments:
    calib_vec - 1D array. 3 elements: camera 1 position, 3 element: camera 1
        angles, next 6 for camera 2 etc.
    targets - a (c,t,2) array, for t target metric positions in each of c
        cameras.
    calibs - an array of per-camera Calibration objects. The permanent fields
        are retained, the variable fields get overwritten.
    active_cams - a sequence of True/False values stating whether the
        corresponding camera is free to move or just a parameter.
    cpar - a ControlParams object describing the overall setting.
    db_length - expected distance between two dumbbell points.
    db_weight - weight of the distance error in the target function.

    Returns:
    The weighted ray convergence + length error measure.
    """
    calib_pars = calib_vec.reshape(-1, 2, 3)

    for cam, cal in enumerate(calibs):
        if not active_cams[cam]:
            continue

        # Pop a parameters line:
        pars = calib_pars[0]
        calib_pars = calib_pars[1:]

        cal.set_pos(pars[0] * pos_scale)
        cal.set_angles(pars[1])

    return dumbbell_target_func(targets, cpar, calibs, db_length, db_weight)


def calib_convergence_residuals(
    calib_vec, targets, calibs, active_cams, cpar, db_length, db_weight, pos_scale=1.0
):
    """Return residual vector for least-squares optimization."""
    calib_pars = calib_vec.reshape(-1, 2, 3)

    for cam, cal in enumerate(calibs):
        if not active_cams[cam]:
            continue

        pars = calib_pars[0]
        calib_pars = calib_pars[1:]

        cal.set_pos(pars[0] * pos_scale)
        cal.set_angles(pars[1])

    return dumbbell_target_residuals(targets, cpar, calibs, db_length, db_weight)


def calib_dumbbell(cal_gui) -> None:
    """Calibration with dumbbell targets.

    Args:
        cal_gui: Calibration GUI object with experiment.pm attribute
    """
    # Import here to avoid circular dependency
    from .ptv import py_start_proc_c, read_targets

    pm = cal_gui.experiment.pm
    cpar, spar, vpar, track_par, tpar, cals, epar = py_start_proc_c(pm)
    num_cams = cpar.get_num_cams()
    target_filenames = pm.get_target_filenames()

    # Get dumbbell length from parameters (or set default)
    dumbbell_params = pm.get_parameter("dumbbell") or {}
    db_length = dumbbell_params.get("dumbbell_scale")
    db_weight = dumbbell_params.get("dumbbell_penalty_weight")
    db_eps = dumbbell_params.get("dumbbell_eps")  # 0 in the YAML: keep all frames
    db_eps = float(default("dumbbell", "dumbbell_eps") if db_eps is None else db_eps)
    fixed_cam_param = int(dumbbell_params.get("dumbbell_fixed_camera") or 0)
    if db_length is None or float(db_length) <= 0:
        raise ValueError("dumbbell.dumbbell_scale must be > 0")
    if db_weight is None or float(db_weight) < 0:
        raise ValueError("dumbbell.dumbbell_penalty_weight must be >= 0")

    # Get frame range
    first_frame = spar.get_first()
    last_frame = spar.get_last()

    num_frames = last_frame - first_frame + 1
    all_targs = []
    coverage = np.zeros(num_cams, dtype=int)
    for frame in range(num_frames):
        frame_targets = []
        valid = True
        for cam in range(num_cams):
            targs = read_targets(target_filenames[cam], first_frame + frame)
            if len(targs) == 2:
                coverage[cam] += 1
            else:
                valid = False
            if len(targs) != 2:
                valid = False
                break
            frame_targets.append([targ.pos() for targ in targs])
        if valid:
            all_targs.append(frame_targets)

    if len(all_targs) == 0:
        raise ValueError(
            "No frames with two targets per camera found for dumbbell calibration"
        )

    all_targs = np.array(all_targs)
    assert all_targs.shape[1] == num_cams and all_targs.shape[2] == 2
    num_frames, n_cams, num_targs, num_pos = all_targs.shape

    metric_by_cam = []
    for cam in range(num_cams):
        cam_pixels = all_targs[:, cam, :, :].reshape(num_frames * num_targs, num_pos)
        cam_metric = convert_arr_pixel_to_metric(cam_pixels, cpar)
        metric_by_cam.append(cam_metric.reshape(num_frames, num_targs, num_pos))
    metric_by_cam = np.array(metric_by_cam)

    if db_eps > 0:
        from openptv2.orientation import multi_cam_point_positions

        keep_mask = np.ones(num_frames, dtype=bool)
        removed = 0
        for frame_idx in range(num_frames):
            frame_targets = metric_by_cam[:, frame_idx, :, :]
            xyz1, _err1 = multi_cam_point_positions(
                frame_targets[:, 0, :][np.newaxis], cpar, cals
            )
            xyz2, _err2 = multi_cam_point_positions(
                frame_targets[:, 1, :][np.newaxis], cpar, cals
            )
            dist = np.linalg.norm(xyz1[0] - xyz2[0])
            if abs(dist - db_length) > db_eps:
                keep_mask[frame_idx] = False
                removed += 1
        if removed > 0:
            print(f"Filtered {removed} frame(s) by dumbbell length eps {db_eps}")
        metric_by_cam = metric_by_cam[:, keep_mask, :, :]
        num_frames = metric_by_cam.shape[1]
        if num_frames == 0:
            raise ValueError("All frames filtered by dumbbell length eps")

    def _print_camera_residuals(label: str, metric_targets: np.ndarray) -> None:
        from openptv2.imgcoord import image_coordinates
        from openptv2.orientation import multi_cam_point_positions

        num_cams_local, num_frames_local, num_targs_local, _ = metric_targets.shape
        sums = np.zeros(num_cams_local, dtype=float)
        counts = np.zeros(num_cams_local, dtype=int)
        mm_params = cpar.get_multimedia_params()

        for frame_idx in range(num_frames_local):
            frame_targets = metric_targets[:, frame_idx, :, :]
            xyz1, _err1 = multi_cam_point_positions(
                frame_targets[:, 0, :][np.newaxis], cpar, cals
            )
            xyz2, _err2 = multi_cam_point_positions(
                frame_targets[:, 1, :][np.newaxis], cpar, cals
            )
            xyz = np.vstack([xyz1, xyz2])

            for cam in range(num_cams_local):
                proj = image_coordinates(xyz, cals[cam], mm_params)
                diff = frame_targets[cam] - proj
                mask = np.isfinite(diff).all(axis=1)
                if np.any(mask):
                    sums[cam] += float(np.sum(diff[mask] ** 2))
                    counts[cam] += int(np.sum(mask))

        rms = np.sqrt(sums / np.maximum(counts, 1))
        print(f"{label} per-camera RMS (metric): {rms.tolist()}")

    print(f"Using {num_frames} frame(s) for dumbbell calibration")
    per_frame_metric = metric_by_cam

    # Generate initial guess vector and bounds for optimization:
    if 1 <= fixed_cam_param <= num_cams:
        fixed_cam = fixed_cam_param - 1
        print(
            f"Fixing camera {fixed_cam + 1} from parameter dumbbell_fixed_camera; "
            f"coverage counts: {coverage.tolist()}"
        )
    else:
        fixed_cam = int(np.argmax(coverage)) if num_cams > 0 else 0
        print(
            f"Fixing camera {fixed_cam + 1} based on coverage counts: {coverage.tolist()}"
        )

    active = np.ones(num_cams)
    active[fixed_cam] = 0
    num_active = int(np.sum(active))
    if num_active == 0:
        raise ValueError("All cameras fixed; need at least one active camera")

    pos_scale = 1.0
    print(f"Position scale set to {pos_scale} (optimize in millimeters)")
    calib_vec = np.empty((num_active, 2, 3))
    active_ptr = 0
    for cam in range(num_cams):
        if active[cam]:
            calib_vec[active_ptr, 0] = cals[cam].get_pos() / pos_scale
            calib_vec[active_ptr, 1] = cals[cam].get_angles()
            active_ptr += 1

    calib_vec = calib_vec.flatten()

    def _init_dumbbell_points(metric_targets: np.ndarray) -> np.ndarray:
        from openptv2.orientation import multi_cam_point_positions

        num_cams_local, num_frames_local, _, _ = metric_targets.shape
        points = np.zeros((num_frames_local, 2, 3), dtype=float)

        for frame_idx in range(num_frames_local):
            frame_targets = metric_targets[:, frame_idx, :, :]
            xyz1, _err1 = multi_cam_point_positions(
                frame_targets[:, 0, :][np.newaxis], cpar, cals
            )
            xyz2, _err2 = multi_cam_point_positions(
                frame_targets[:, 1, :][np.newaxis], cpar, cals
            )
            points[frame_idx, 0] = xyz1[0]
            points[frame_idx, 1] = xyz2[0]

        return points

    points_init = _init_dumbbell_points(per_frame_metric)
    x0 = np.concatenate([calib_vec, points_init.reshape(-1)])

    # Test optimizer-ready target function:
    print("Initial values (1 row per active camera, scaled pos, then angle):")
    print(calib_vec.reshape(num_active, -1))
    print("Current target function (sum of squared residuals):", end=" ")
    init_residuals = dumbbell_ba_residuals(
        x0, per_frame_metric, cpar, cals, active, db_length, db_weight, pos_scale
    )
    print(np.sum(init_residuals**2))
    _print_camera_residuals("Initial", per_frame_metric)

    # Optimization:
    method = "trf"
    loss = "soft_l1"
    print(f"Using least_squares method={method} loss={loss}")
    tol_steps = [
        (1e-6, 1e-6, 1e-5),
        (1e-5, 1e-5, 1e-4),
        (1e-4, 1e-4, 1e-3),
    ]
    max_rounds = 3
    nfev_per_round = 200
    min_improvement = 1e-3

    best_x = x0
    best_fun = float(np.sum(init_residuals**2))
    res = None

    jac_sparsity = dumbbell_ba_jac_sparsity(per_frame_metric, active, db_weight)

    for idx in range(max_rounds):
        xtol, ftol, gtol = tol_steps[min(idx, len(tol_steps) - 1)]
        res = run_bundle(
            dumbbell_ba_residuals,
            best_x,
            jac_sparsity,
            args=(
                per_frame_metric,
                cpar,
                cals,
                active,
                db_length,
                db_weight,
                pos_scale,
            ),
            xtol=xtol,
            ftol=ftol,
            gtol=gtol,
            x_scale="jac",
            max_nfev=nfev_per_round,
            loss=loss,
            f_scale=1.0,
            verbose=2,
            method=method,
        )
        new_fun = float(np.sum(res.fun**2))
        improvement = (best_fun - new_fun) / max(best_fun, 1e-12)
        print(
            f"Adaptive round {idx + 1}: fun={new_fun:.6g} improvement={improvement:.3g} "
            f"xtol={xtol} ftol={ftol} gtol={gtol}"
        )
        best_x = res.x
        best_fun = new_fun
        if improvement < min_improvement:
            break

    if res is None:
        raise RuntimeError("Adaptive least_squares did not run")

    print("Result of dumbbell calibration")
    cam_params_len = num_active * 6
    print(best_x[:cam_params_len].reshape(num_active, -1))
    print("Success:", res.success, res.message)
    print("Final target function (sum of squared residuals):", end=" ")
    final_residuals = dumbbell_ba_residuals(
        best_x, per_frame_metric, cpar, cals, active, db_length, db_weight, pos_scale
    )
    print(np.sum(final_residuals**2))

    # convert calib_vec back to Calibration objects:
    cam_params_len = num_active * 6
    calib_pars = best_x[:cam_params_len].reshape(-1, 2, 3)

    for cam, cal in enumerate(cals):
        if not active[cam]:
            continue

        # Pop a parameters line:
        pars = calib_pars[0]
        calib_pars = calib_pars[1:]

        cal.set_pos(pars[0] * pos_scale)
        cal.set_angles(pars[1])

        _print_camera_residuals("Final", per_frame_metric)

        # Write the calibration results to files:
        ori_filename, addpar_filename = calibration_files(pm.parameters, num_cams)[cam]
        cal.write(ori_filename.encode("utf-8"), addpar_filename.encode("utf-8"))


def calib_particles(exp):
    """Calibration with particles."""
    from openptv2.tracking_framebuf import Frame

    # Handle both Experiment objects and MainGUI objects
    if hasattr(exp, "pm"):
        # Traditional experiment object
        pm = exp.pm
        num_cams = pm.num_cams
        cpar = exp.cpar
        spar = exp.spar
    elif hasattr(exp, "exp1") and hasattr(exp.exp1, "pm"):
        # MainGUI object - ensure parameter objects are initialized
        pm = exp.exp1.pm
        num_cams = exp.num_cams
        cpar = exp.cpar
        spar = exp.spar
    elif hasattr(exp, "experiment") and hasattr(exp.experiment, "pm"):
        # CalibrationGUI object - parameters live under .experiment.pm, and
        # (unlike the two branches above) cpar/spar are not kept as
        # attributes, so derive them the same way calib_dumbbell does for
        # this same object shape.
        from .ptv import py_start_proc_c

        pm = exp.experiment.pm
        cpar, spar, _vpar, _track_par, _tpar, _cals, _epar = py_start_proc_c(pm)
    else:
        raise ValueError("Object must have a pm, exp1.pm, or experiment.pm attribute")

    num_cams = cpar.get_num_cams()
    calibs = _read_calibrations(cpar, num_cams, files=calibration_files(pm.parameters, num_cams))

    targ_files = [
        spar.get_img_base_name(c).split("%d")[0].encode("utf-8")
        for c in range(num_cams)
    ]

    orient_params = pm.get_parameter("orient")
    shaking_params = pm.get_parameter("shaking")

    flags = [name for name in NAMES if orient_params.get(name) == 1]
    all_known = []
    all_detected = [[] for c in range(num_cams)]

    for frm_num in range(
        shaking_params["shaking_first_frame"], shaking_params["shaking_last_frame"] + 1
    ):
        frame = Frame(
            cpar.get_num_cams(),
            corres_file_base=("res/rt_is").encode("utf-8"),
            linkage_file_base=("res/ptv_is").encode("utf-8"),
            target_file_base=targ_files,
            frame_num=frm_num,
        )

        all_known.append(frame.positions())
        for cam in range(num_cams):
            all_detected[cam].append(frame.target_positions_for_camera(cam))

    all_known = np.vstack(all_known)

    targ_ix_all = []
    residuals_all = []
    targs_all = []
    for cam in range(num_cams):
        detects = np.vstack(all_detected[cam])
        assert detects.shape[0] == all_known.shape[0]

        have_targets = ~np.isnan(detects[:, 0])
        used_detects = detects[have_targets, :]
        used_known = all_known[have_targets, :]

        targs = TargetArray(len(used_detects))

        for tix, detect in enumerate(used_detects):
            targ = targs[tix]
            targ.set_pnr(tix)
            targ.set_pos(detect)

        residuals = full_scipy_calibration(
            calibs[cam], used_known, targs, exp.cpar, flags=flags
        )
        print(f"After scipy full calibration, {np.sum(residuals**2)}")

        print(f"Camera {cam + 1}")
        print((calibs[cam].get_pos()))
        print((calibs[cam].get_angles()))

        ori_filename, addpar_filename = calibration_files(pm.parameters, num_cams)[cam]
        calibs[cam].write(ori_filename.encode("utf-8"), addpar_filename.encode("utf-8"))

        targ_ix = [t.pnr() for t in targs if t.pnr() != -999]

        targs_all.append(targs)
        targ_ix_all.append(targ_ix)
        residuals_all.append(residuals)

    print("End calibration with particles")
    return targs_all, targ_ix_all, residuals_all


def clone_calibration(calibration_obj):
    """Return a copy of a Calibration object using all get/set methods."""
    new_cal = Calibration()
    new_cal.set_pos(np.array(calibration_obj.get_pos()))
    new_cal.set_angles(np.array(calibration_obj.get_angles()))
    new_cal.set_primary_point(np.array(calibration_obj.get_primary_point()))
    new_cal.set_radial_distortion(np.array(calibration_obj.get_radial_distortion()))
    new_cal.set_decentering(np.array(calibration_obj.get_decentering()))
    new_cal.set_affine_trans(np.array(calibration_obj.get_affine()))
    new_cal.set_glass_vec(np.array(calibration_obj.get_glass_vec()))
    return new_cal
