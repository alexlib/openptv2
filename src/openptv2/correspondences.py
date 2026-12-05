"""Streamlined correspondences matching API."""

import os
from typing import Any, cast

import numpy as np

from openptv2.trajectory_roi import trajectory_roi_mask


class MatchedCoords:
    """
    Wrapper for metric-corrected target coordinates.

    Applies pixel → metric → distortion correction to targets.
    """

    def __init__(self, targets, cpar, cal, tol=0.00001, reset_numbers=True):
        self._targets = targets._targets if hasattr(targets, "_targets") else targets
        self._cpar = cpar
        self._cal = cal
        self._tol = tol
        self._corrected = []

        if reset_numbers:
            for i in range(len(self._targets)):
                t = self._targets[i]
                if hasattr(t, "set_pnr") and callable(t.set_pnr):
                    t.set_pnr(i)
                else:
                    try:
                        t.pnr = i
                    except AttributeError:
                        pass

        # Apply corrections to each target
        self._apply_corrections()

    def _apply_corrections(self):
        from openptv2.algorithms.epi import Coord2d
        from openptv2.transforms import convert_arr_pixel_to_metric, distorted_to_flat

        num_targets = len(self._targets)
        if num_targets == 0:
            return

        targets_list = self._targets
        if hasattr(self._targets, "_targets"):
            targets_list = self._targets._targets

        positions = []
        pnrs = []
        for i in range(num_targets):
            t = targets_list[i]
            if hasattr(t, "pos") and callable(t.pos):
                pos_val = t.pos()
                x_val, y_val = pos_val[0], pos_val[1]
            else:
                x_val, y_val = t.x, t.y

            if hasattr(t, "pnr"):
                if callable(t.pnr):
                    pnr_val = t.pnr()
                else:
                    pnr_val = t.pnr
            else:
                pnr_val = 0

            positions.append([x_val, y_val])
            pnrs.append(pnr_val)

        positions_arr = np.array(positions)

        # Pixel → metric
        metric = convert_arr_pixel_to_metric(positions_arr, self._cpar)

        # Metric → flat (distortion correction)
        flat = distorted_to_flat(metric, self._cal, tol=self._tol)

        # Store as Coord2d objects and sort by x coordinate (matching C's quicksort_coord2d_x)
        self._corrected = [
            cast(Any, Coord2d)(x=flat[i, 0], y=flat[i, 1], pnr=pnrs[i])
            for i in range(num_targets)
        ]
        self._corrected.sort(key=lambda c: c.x)

    def __len__(self):
        return len(self._corrected)

    def __getitem__(self, index):
        return self._corrected[index]

    def as_arrays(self):
        if len(self._corrected) == 0:
            return np.empty((0, 2)), np.empty(0, dtype=np.int32)

        pos = np.array([[c.x, c.y] for c in self._corrected])
        pnr = np.array([c.pnr for c in self._corrected], dtype=np.int32)
        return pos, pnr

    def get_by_pnrs(self, pnrs):
        # COORD_UNUSED sentinel expected by point_position triangulation
        # (must match orientation.COORD_UNUSED, not PT_UNUSED=-999).
        from openptv2.algorithms.constants import COORD_UNUSED

        pos = np.full((len(pnrs), 2), COORD_UNUSED, dtype=np.float64)

        # Build mapping from pnr to coordinate
        pnr_to_coord = {c.pnr: (c.x, c.y) for c in self._corrected}

        for i, p in enumerate(pnrs):
            if p in pnr_to_coord:
                pos[i, 0] = pnr_to_coord[p][0]
                pos[i, 1] = pnr_to_coord[p][1]

        return pos


def correspondences(img_pts, flat_coords, cals, vparam, cparam):
    """
    Find correspondences between cameras.

    Args:
        img_pts: List of TargetArray (one per camera) - image targets
        flat_coords: List of MatchedCoords (one per camera) - corrected coords
        cals: List of Calibration instances
        vparam: VolumePar instance
        cparam: ControlPar instance

    Returns:
        tuple: (sorted_pos, sorted_corresp, num_targs)
    """
    from openptv2.algorithms.correspondences import correspondences as _correspondences
    from openptv2.algorithms.tracking_frame_buf import Frame as AlgoFrame
    from openptv2.algorithms.tracking_frame_buf import Target as AlgoTarget

    raw_cparam = cparam
    raw_vparam = vparam
    raw_cals = cals

    num_cams = (
        raw_cparam.get_num_cams()
        if hasattr(raw_cparam, "get_num_cams")
        else raw_cparam.num_cams
    )

    # Size the frame from the actual data: the Frame's per-camera SoA
    # buffers are indexed with boundscheck disabled in compiled kernels, so a
    # camera with more targets than max_targets would silently overrun them.
    max_targets = max(
        (
            len(
                img_pts[cam]._targets
                if hasattr(img_pts[cam], "_targets")
                else img_pts[cam]
            )
            for cam in range(num_cams)
        ),
        default=1000,
    )

    # Build Frame object from img_pts
    # Frame declares targets/num_targets as object (Cython buffer); treat as Any here.
    frame: Any = AlgoFrame(num_cams=num_cams, max_targets=max(max_targets, 1))

    # Copy targets to frame
    for cam in range(num_cams):
        if hasattr(img_pts[cam], "_targets"):
            targets = img_pts[cam]._targets
        else:
            targets = img_pts[cam]

        converted_targets = []
        for t in targets:
            if not hasattr(t, "n"):
                # Optv/Cython target
                nx, ny = t.count_pixels()[1], t.count_pixels()[2]
                converted_targets.append(
                    AlgoTarget(
                        pnr=t.pnr(),
                        x=t.pos()[0],
                        y=t.pos()[1],
                        n=t.count_pixels()[0],
                        nx=nx,
                        ny=ny,
                        sumg=t.sum_grey_value(),
                        tnr=t.tnr(),
                    )
                )
            else:
                converted_targets.append(t)

        frame.targets[cam] = converted_targets
        frame.num_targets[cam] = len(targets)

    # Extract corrected coordinates
    corrected = [
        mc._corrected if hasattr(mc, "_corrected") else mc for mc in flat_coords
    ]

    # Call algorithms correspondences
    ntupels, match_counts = _correspondences(
        frame, corrected, raw_vparam, raw_cparam, raw_cals
    )

    # Convert NTupel list to optv format
    sorted_pos: list[Any] = [None] * (num_cams - 1)
    sorted_corresp: list[Any] = [None] * (num_cams - 1)
    last_count = 0

    # Build pnr-to-target mapping for each camera to avoid wrong direct indexing on sorted lists
    pnr_to_targ_maps = []
    for cam in range(num_cams):
        if hasattr(img_pts[cam], "_targets"):
            targets = img_pts[cam]._targets
        else:
            targets = img_pts[cam]
        mapping = {}
        for t in targets:
            if hasattr(t, "pnr"):
                p_val = t.pnr() if callable(t.pnr) else t.pnr
            else:
                p_val = 0
            mapping[p_val] = t
        pnr_to_targ_maps.append(mapping)

    for clique_type in range(num_cams - 1):
        num_points = match_counts[4 - num_cams + clique_type]
        clique_targs = np.full(
            (num_cams, num_points, 2), -999.0, dtype=np.float64
        )  # PT_UNUSED = -999
        clique_ids = np.full(
            (num_cams, num_points), -1, dtype=np.intp
        )  # CORRES_NONE = -1

        for cam in range(num_cams):
            for pt in range(num_points):
                geo_id = ntupels[pt + last_count].p[cam]
                if geo_id < 0:
                    continue

                p1 = corrected[cam][geo_id].pnr
                clique_ids[cam, pt] = p1

                if p1 > -1:
                    targ = pnr_to_targ_maps[cam].get(p1)
                    if targ is not None:
                        if hasattr(targ, "pos") and callable(targ.pos):
                            pos_val = targ.pos()
                            x_val, y_val = pos_val[0], pos_val[1]
                        else:
                            x_val, y_val = targ.x, targ.y
                        clique_targs[cam, pt, 0] = x_val
                        clique_targs[cam, pt, 1] = y_val

        last_count += num_points
        sorted_pos[clique_type] = clique_targs
        sorted_corresp[clique_type] = clique_ids

    # Return target counts per camera
    num_targs = [frame.num_targets[cam] for cam in range(num_cams)]

    return sorted_pos, sorted_corresp, num_targs


def single_cam_correspondence(img_pts, flat_coords, cals):
    if hasattr(img_pts[0], "_targets"):
        targets = img_pts[0]._targets
    else:
        targets = img_pts[0]

    num_targets = len(targets)
    sorted_pos = np.arange(num_targets, dtype=np.int32).reshape(-1, 1)
    sorted_corresp = np.ones((num_targets, 1), dtype=np.float64)
    num_targs = [num_targets]

    return sorted_pos, sorted_corresp, num_targs


def match_frame_correspondences(
    detections: Any, cpar: Any, cals: Any, vpar: Any, method: str="lsq", return_rcm: bool = False, shared_pass: float | None = None
) -> Any:
    """Compute multi-camera stereo correspondences and triangulated 3D positions
    for a single frame.

    Args:
        detections: List of TargetArray / list of Target per camera.
        cpar: ControlParams / ControlPar instance.
        cals: List of Calibration instances.
        vpar: VolumeParams / VolumePar instance.
        method: triangulation method, "lsq" (default), "pairs" or "weighted"
            (see openptv2.algorithms.orientation.point_position_batch).
        shared_pass: ratio for the shared-blob second pass (see :func:`shared_blob_pass`), or None for
            the standard matching only.

    Returns:
        tuple: (pos_3d, cam_target_ids)
            pos_3d: (N, 3) ndarray of reconstructed 3D particle coordinates in mm.
            cam_target_ids: (N, max(4, num_cams)) ndarray of corresponding target indices (-1 = not seen).
    """
    from openptv2.orientation import point_positions

    num_cams = len(cals)
    corrected = []
    wrapped_detections = []

    for i_cam in range(num_cams):
        targs = detections[i_cam]
        if hasattr(targs, "sort_y") and callable(targs.sort_y):
            if len(targs) > 0:
                targs.sort_y()
        wrapped_detections.append(targs)
        mc = MatchedCoords(targs, cpar, cals[i_cam])
        corrected.append(mc)

    sorted_pos, sorted_corresp, _ = correspondences(
        wrapped_detections, corrected, cals, vpar, cpar
    )

    total_matches = sum(s.shape[1] for s in sorted_pos)
    if total_matches == 0:
        empty_pos = np.empty((0, 3), dtype=np.float64)
        empty_ids = np.empty((0, max(4, num_cams)), dtype=np.int32)
        if return_rcm:
            return empty_pos, empty_ids, np.empty(0, dtype=np.float64)
        return empty_pos, empty_ids

    sorted_pos = np.concatenate(sorted_pos, axis=1)
    sorted_corresp = np.concatenate(sorted_corresp, axis=1)

    flat = np.array(
        [corr.get_by_pnrs(corresp) for corr, corresp in zip(corrected, sorted_corresp)]
    )

    pos, rcm = point_positions(flat.transpose(1, 0, 2), cpar, cals, vpar, method=method)

    if num_cams < 4:
        print_corresp = -1 * np.ones((4, sorted_corresp.shape[1]), dtype=np.int32)
        print_corresp[:num_cams, :] = sorted_corresp
    else:
        print_corresp = sorted_corresp.astype(np.int32)
    ids = print_corresp.T

    if shared_pass:
        extra = shared_blob_pass(wrapped_detections, ids, cpar, cals, vpar, method, float(shared_pass))
        if len(extra[0]):
            pos = np.vstack([np.asarray(pos), extra[0]])
            ids = np.vstack([ids, extra[1]])
            rcm = np.concatenate([np.asarray(rcm, dtype=np.float64), extra[2]])

    if return_rcm:
        return pos, ids, rcm
    return pos, ids


#: pixel variance of a view of a blob that was already used (shared) and of one that was not
SHARED_VIEW_VAR_PX2 = 1.0
OWN_VIEW_VAR_PX2 = 0.01

#: a new point needs at least this many views on blobs no other point used (its own)
MIN_OWN_VIEWS = 2

#: ratio used when ``ptv.shared_pass`` is simply switched on (true)
DEFAULT_SHARED_PASS = 1.7


def shared_pass_from_params(ptv: dict | None) -> float | None:
    """The ``shared_pass`` ratio of the ``ptv`` parameter section: ``None`` (off) for missing, false or 0, the
    default ratio for true, else the number given."""
    value = (ptv or {}).get("shared_pass", None)
    if value is None or value is False or value == 0:
        return None
    return DEFAULT_SHARED_PASS if value is True else float(value)


def shared_blob_pass(
    detections, ids, cpar, cals, vpar, method="lsq", ratio=DEFAULT_SHARED_PASS, min_own=MIN_OWN_VIEWS
):
    """Second matching pass: a blob that holds several particles may serve each of them.

    The standard matcher uses every target once, so when two particles share a blob in some cameras the first one
    takes it and the other is left with its clean cameras only (benchmark: 2 shared cameras of 4 -> 64 % found,
    docs/plans/2026-11-21-tracker-setup.md section 14). Here the blobs that look shared are offered again together
    with the targets no point used, the matcher runs once more on that reduced set, and its new points with at
    least 3 cameras and at least one unused target are added.

    A blob looks shared when it is brighter than ``ratio`` times the second-dimmest view of the same matched point
    (grey sums normalised by the camera's median blob), a test that needs no tracks.

    ``detections`` are the per-camera targets as matched (``ids`` index them), ``ids`` the standard result.
    Returns ``(pos (k, 3), ids (k, C), rcm (k,))`` of the new points.
    """
    from openptv2.tracking_framebuf import TargetArray

    n_cams = len(cals)
    ids = np.asarray(ids)
    empty = (np.empty((0, 3)), np.empty((0, ids.shape[1] if ids.ndim == 2 else 4), np.int32), np.empty(0))
    if len(ids) == 0:
        return empty
    attrs, used, gain = [], [], []
    for c in range(n_cams):
        t = detections[c]
        a = np.array([[x.sumg, x.n, x.nx, x.ny, x.x, x.y] for x in t], dtype=np.float64).reshape(-1, 6)
        attrs.append(a)
        u = np.zeros(len(t), bool)
        col = ids[:, c]
        u[col[col >= 0]] = True
        used.append(u)
        gain.append(float(np.median(a[:, 0])) if len(a) else 1.0)
    # grey sum of every view of every matched point, per camera gain
    bright = np.full((len(ids), n_cams), np.nan)
    for c in range(n_cams):
        m = ids[:, c] >= 0
        bright[m, c] = attrs[c][ids[m, c], 0] / max(gain[c], 1e-9)
    rows = np.flatnonzero((~np.isnan(bright)).sum(1) >= 3)
    if len(rows) == 0:
        return empty
    ref = np.sort(np.where(np.isnan(bright[rows]), np.inf, bright[rows]), axis=1)[:, 1]
    keep, new_dets = [], []
    flagged = [np.zeros(len(attrs[c]), bool) for c in range(n_cams)]
    for c in range(n_cams):
        hit = ~np.isnan(bright[rows, c]) & (bright[rows, c] > ratio * ref)
        flagged[c][ids[rows[hit], c]] = True
    for c in range(n_cams):
        k = np.flatnonzero(~used[c] | flagged[c])        # original order = y order, which the matcher needs
        keep.append(k)
        ta = TargetArray(len(k))
        for j, i in enumerate(k):
            sumg, n, nx, ny, x, y = attrs[c][i]
            ta[j].set_pnr(j)
            ta[j].set_pos((float(x), float(y)))
            ta[j].set_pixel_counts(int(n), int(nx), int(ny))
            ta[j].set_sum_grey_value(int(max(sumg, 1)))
            ta[j].set_tnr(-1)
        new_dets.append(ta)
    if any(len(k) == 0 for k in keep):
        return empty
    pos2, ids2, rcm2 = match_frame_correspondences(new_dets, cpar, cals, vpar, method=method, return_rcm=True)
    if len(ids2) == 0:
        return empty
    orig = np.full(ids2.shape, -1, dtype=np.int32)
    n_own = np.zeros(len(ids2), int)
    for c in range(n_cams):
        m = ids2[:, c] >= 0
        orig[m, c] = keep[c][ids2[m, c]]
        n_own[m] += ~used[c][orig[m, c]]
    ok = (n_own >= min_own) & ((orig >= 0).sum(1) >= 3)
    pos_new, orig, rcm_new = np.asarray(pos2, dtype=np.float64)[ok], orig[ok], np.asarray(rcm2, dtype=np.float64)[ok]
    if len(orig):
        # the centre of a shared blob is shifted by the other particle: those views count little (sd about 1 px,
        # against 0.1 px for a blob of its own), so the position rests on the particle's own views
        from openptv2.blob_model import triangulate_weighted

        px = np.full((len(orig), n_cams, 2), np.nan)
        var = np.full((len(orig), n_cams), np.nan)
        for c in range(n_cams):
            m = orig[:, c] >= 0
            px[m, c] = attrs[c][orig[m, c]][:, 4:6]
            var[m, c] = np.where(used[c][orig[m, c]], SHARED_VIEW_VAR_PX2, OWN_VIEW_VAR_PX2)
        pos_new = triangulate_weighted(px, var, cpar, cals, pos_new, n_iter=3)
    return pos_new, orig, rcm_new


def _correspondence_worker_chunk(
    frames, targets_data, cpar, cals, vpar, zarr_store_path=None, method="lsq", shared_pass=None
):
    """Worker function to process a chunk of frames in parallel."""
    results = []
    num_cams = len(cals)

    store = None
    if zarr_store_path is not None and targets_data is None:
        from openptv2.storage import RunStore

        store = RunStore(zarr_store_path, mode="r")

    for frame in frames:
        if targets_data is not None:
            detections = targets_data[frame]
        elif store is not None:
            detections = [store.read_targets(c, frame) for c in range(num_cams)]
        else:
            raise ValueError("Either targets_data or zarr_store_path must be provided")

        pos_3d, cam_target_ids, rcm = match_frame_correspondences(
            detections, cpar, cals, vpar, method=method, shared_pass=shared_pass, return_rcm=True
        )
        results.append((frame, pos_3d, cam_target_ids, rcm))

    return results


def write_frame_matches(store: Any, frame: int, pos_3d: Any, cam_target_ids: Any, rcm: Any, n_cams: int) -> tuple:
    """Store one frame's matching: the trajectory ROI, the 3D points and their camera targets, the ray miss
    distances (row-aligned), and the targets' pointers to the points. Returns the kept ``(pos, ids, rcm)``."""
    pos, ids, rcm = np.asarray(pos_3d), np.asarray(cam_target_ids), np.asarray(rcm, dtype=np.float64)
    keep = trajectory_roi_mask(pos)
    if keep is not None:
        pos, ids, rcm = pos[keep], ids[keep], rcm[keep]
    store.write_correspondences(frame=frame, pos_3d=pos, cam_target_ids=ids)
    store.write_rcm(frame=frame, rcm=rcm)
    sync_target_tnr(store, frame, ids, n_cams)
    return pos, ids, rcm


def sync_target_tnr(store: Any, frame: int, cam_target_ids: Any, n_cams: int) -> None:
    """Point every stored target of ``frame`` at the 3D point it belongs to (its ``tnr``), -1 when it belongs to none.

    The legacy tracker follows these pointers from a particle to its blob in each image. The sequence loop writes them
    together with the correspondences; a re-matching that writes only the correspondences (new calibration, new settings)
    would leave the pointers of the previous matching in place and the legacy tracker would find no links at all."""
    ids = np.asarray(cam_target_ids)
    if ids.ndim != 2:
        return
    for cam in range(n_cams):
        key = f"targets/cam_{cam}/frame_{int(frame):06d}"
        if key not in store.root:
            continue
        arr = np.array(store.root[key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 8:
            continue
        tnr = np.full(len(arr), -1.0)
        if ids.shape[1] > cam:
            rows = np.flatnonzero((ids[:, cam] >= 0) & (ids[:, cam] < len(arr)))
            tnr[ids[rows, cam].astype(np.int64)] = rows
        if not np.array_equal(arr[:, 7], tnr):
            arr[:, 7] = tnr
            store.write_targets(cam, frame, arr)


def match_correspondences_batch_parallel(
    frames,
    cpar,
    cals,
    vpar,
    targets=None,
    zarr_store_path=None,
    n_workers=None,
    write_to_store=True,
    method="lsq",
    shared_pass=None,
):
    """Process stereo correspondences and 3D point positions for a batch/sequence of frames
    in parallel using multi-processing.

    Args:
        frames: Sequence or iterable of frame integers (e.g. range(10001, 10005)).
        cpar: ControlParams instance.
        cals: List of Calibration instances.
        vpar: VolumeParams instance.
        targets: Optional dict mapping frame -> list of TargetArray/targets per camera.
        zarr_store_path: Optional path to Zarr store (res/run.zarr) to read targets from
            and/or write correspondences to.
        n_workers: Number of parallel worker processes. If None, auto-selects based on CPU count.
        write_to_store: If True and zarr_store_path is given, writes all correspondences into the Zarr store.
        method: triangulation method, "lsq" (default), "pairs" or "weighted".
        shared_pass: ratio of the shared-blob second pass (:func:`shared_blob_pass`), None = off.

    Returns:
        dict: Mapping frame -> (pos_3d, cam_target_ids)
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    frames_list = list(frames)
    if not frames_list:
        return {}

    num_frames = len(frames_list)
    cpu_count = os.cpu_count() or 1
    if n_workers is None:
        n_workers = min(cpu_count, num_frames)
    else:
        n_workers = max(1, min(n_workers, num_frames))

    results = {}
    ray_miss = {}

    # If single worker or single frame, run directly without multiprocessing overhead
    if n_workers <= 1:
        chunk_results = _correspondence_worker_chunk(
            frames_list, targets, cpar, cals, vpar, zarr_store_path, method, shared_pass
        )
        for frame, pos_3d, cam_target_ids, rcm in chunk_results:
            results[frame], ray_miss[frame] = (pos_3d, cam_target_ids), rcm
    else:
        # Split frames into roughly equal contiguous chunks
        chunk_size = (num_frames + n_workers - 1) // n_workers
        chunks = [
            frames_list[i : i + chunk_size] for i in range(0, num_frames, chunk_size)
        ]

        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(chunks), mp_context=mp_ctx
        ) as executor:
            futures = []
            for chunk in chunks:
                chunk_targets = (
                    {f: targets[f] for f in chunk} if targets is not None else None
                )
                fut = executor.submit(
                    _correspondence_worker_chunk,
                    chunk,
                    chunk_targets,
                    cpar,
                    cals,
                    vpar,
                    zarr_store_path,
                    method,
                    shared_pass,
                )
                futures.append(fut)

            for fut in futures:
                for frame, pos_3d, cam_target_ids, rcm in fut.result():
                    results[frame], ray_miss[frame] = (pos_3d, cam_target_ids), rcm

    # Write to store if requested
    if write_to_store and zarr_store_path is not None:
        from openptv2.storage import RunStore

        store = RunStore(zarr_store_path, mode="a")
        for frame in frames_list:
            if frame in results:
                pos_3d, cam_target_ids, _ = write_frame_matches(
                    store, frame, *results[frame], ray_miss[frame], len(cals))
                results[frame] = (pos_3d, cam_target_ids)

    return results


__all__ = [
    "MatchedCoords",
    "correspondences",
    "match_frame_correspondences",
    "match_correspondences_batch_parallel",
    "sync_target_tnr",
    "write_frame_matches",
    "shared_blob_pass",
    "shared_pass_from_params",
]
