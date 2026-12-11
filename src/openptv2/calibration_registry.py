"""Calibration source descriptors and registry.

openptv2 calibrates a camera from a `CalibrationPointSet` -- a plain set of
(lab XYZ, image xy) correspondences per camera, with an optional seed pose --
via the source-agnostic bundle adjustment in `autocalibration.py`
(`external_calibration`/`full_calibration`, wrapped by
`autocalibration._refine_and_select`). Any calibration *source* (a 3D
calibration object with known point positions, a checkerboard, a multiplane
target, or another package's calibration points) only needs to produce that
shape; it never needs to touch `.ori`/`.addpar` writing itself.

`CALIBRATION_SOURCE_REGISTRY` documents each available source the way
`tracking_registry.TRACKER_REGISTRY` documents each tracker: self-describing
metadata for a CLI table or GUI selector, not a dynamic plugin dispatcher
(there is only one source today; a name -> module dispatch table can be
added once there is more than one implementation to dispatch between).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CalibrationPointSet:
    """One camera's calibration correspondences, ready for bundle adjustment.

    `ref_pts` and `img_pts` are exactly what `external_calibration`/
    `full_calibration` (`algorithms/orientation.py`) already accept: plain
    arrays, no assumption about where the correspondences came from.
    """

    ref_pts: np.ndarray  # (n, 3) known lab positions
    img_pts: np.ndarray  # (n, 2) matched pixel observations
    seed: object | None = None  # optional Calibration to start refinement from


@dataclass(frozen=True)
class CalibrationSourceInfo:
    """Self-describing metadata for a calibration source."""

    name: str
    display_name: str
    short_description: str  # one-liner for tables

    algorithm_summary: str
    requires: str  # plain-English description of the physical inputs needed
    produces_seed: bool  # can this source bootstrap a pose without a manual click?

    best_for: str = ""
    avoid_when: str = ""
    citation: str = ""


CALIBRATION_SOURCE_REGISTRY: dict[str, CalibrationSourceInfo] = {}

CALIBRATION_OBJECT_INFO = CalibrationSourceInfo(
    name="calibration_object",
    display_name="3D calibration object (calblock)",
    short_description="Surveyed 3D target + 4-point manual seed (today's default)",
    algorithm_summary=(
        "A rigid body with known point positions (calblock.txt) is photographed once "
        "per camera. A 4-point manual click (or an existing .ori) seeds "
        "external_calibration, sortgrid matches the rest of the body's points to "
        "detected targets, and full_calibration bundle-adjusts exterior + interior + "
        "distortion, trying progressively richer distortion flag-sets and keeping the "
        "lowest reprojection RMS."
    ),
    requires=(
        "A calibration body with surveyed 3D point positions, one image per camera, "
        "and either an existing .ori/.addpar or 4 manually clicked seed points."
    ),
    produces_seed=False,
    best_for="Any setup with a physical calibration target available -- the reference path.",
    avoid_when="No physical calibration body exists, or points can't be surveyed.",
)
CALIBRATION_SOURCE_REGISTRY[CALIBRATION_OBJECT_INFO.name] = CALIBRATION_OBJECT_INFO

OPENCV_MODEL_INFO = CalibrationSourceInfo(
    name="opencv_model",
    display_name="OpenCV / COLMAP / Metashape pinhole+Brown",
    short_description="Existing pinhole+Brown (K,dist,rvec,tvec) → openPTV seed",
    algorithm_summary=(
        "Algebraic conversion of an existing OpenCV/COLMAP/Metashape "
        "calibration (K, dist, rvec, tvec) via calibration_from_opencv "
        "(verified to 1e-12 px when xh=yh=0; otherwise a seed for one "
        "full_calibration pass to absorb the distortion-centre offset). "
        "First three pinhole models are the same up to the p-swap, half-pixel "
        "origin, R vs Rᵀ and mm scaling — one converter with thin front-ends."
    ),
    requires="Per-camera OpenCV intrinsics (K, dist) + extrinsics (rvec, tvec), image size and pixel pitch.",
    produces_seed=True,
    best_for="a barrel rig / any dataset arriving from OpenCV, COLMAP or Metashape with an existing calibration.",
    avoid_when="Foreign model used rational/thin-prism/tilt terms (k4.., s1.., taux…) — use door C (resample) instead.",
)
CALIBRATION_SOURCE_REGISTRY[OPENCV_MODEL_INFO.name] = OPENCV_MODEL_INFO

POINTS_FILE_INFO = CalibrationSourceInfo(
    name="points_file",
    display_name="Universal points file (x y X Y Z)",
    short_description="5-col x y X Y Z per camera (already matched) → bundle adjust",
    algorithm_summary=(
        "One reader for proPTV markers_cN.txt, MyPTV camN_cal_points, "
        "Multiview-Calibration cN_xyXYZ.txt and DaVis plate exports — all the "
        "same five columns, differing only in separator/header.  Needs a seed "
        "pose from elsewhere; then presorted full_calibration with no sortgrid."
    ),
    requires="Per-camera 5-col file plus a seed pose (e.g. from opencv_model or rig_lookat).",
    produces_seed=False,
    best_for="proPTV / MyPTV / DaVis / Multiview-Calibration exports.",
    avoid_when="No point correspondences available — use a model or image door instead.",
)
CALIBRATION_SOURCE_REGISTRY[POINTS_FILE_INFO.name] = POINTS_FILE_INFO

RIG_LOOKAT_INFO = CalibrationSourceInfo(
    name="rig_lookat",
    display_name="Rig look-at + lens focal length (rig.yaml)",
    short_description="Tape-measure rig: position + target + focal_mm → .ori seed",
    algorithm_summary=(
        "Human-friendly rig description: each camera's position, what it looks "
        "at, and the lens focal length from the barrel.  Builds dm via "
        "dm_from_lookat and cc=focal_mm; position error ~ standoff × relative "
        "focal error (M2)."
    ),
    requires="rig.yaml with focal_mm per camera (no default — M5).",
    produces_seed=True,
    best_for="First-time setup with a tape measure and lens marking.",
    avoid_when="You need camera positions better than standoff × lens-marking error — use DLT instead.",
)
CALIBRATION_SOURCE_REGISTRY[RIG_LOOKAT_INFO.name] = RIG_LOOKAT_INFO

DLT_RESECTION_INFO = CalibrationSourceInfo(
    name="dlt_resection",
    display_name="DLT resection (≥6 known points)",
    short_description="DLT solves pose + cc from ≥6 non-coplanar points",
    algorithm_summary=(
        "Classic Abdel-Aziz & Karara DLT on known 3D↔2D correspondences.  The "
        "only tier that solves for cc without a prior."
    ),
    requires="≥6 non-coplanar identified correspondences per camera.",
    produces_seed=True,
    best_for="Any dataset with a points file and no prior calibration.",
    avoid_when="Points are coplanar or <6 — DLT degenerate.",
)
CALIBRATION_SOURCE_REGISTRY[DLT_RESECTION_INFO.name] = DLT_RESECTION_INFO

PROPTV_SOLOFF_INFO = CalibrationSourceInfo(
    name="proptv_soloff",
    display_name="proPTV Soloff polynomial (soloff_c{N}{x,y}.txt)",
    short_description="proPTV cubic mapping → resampled points → bundle adjust",
    algorithm_summary=(
        "proPTV calibrates with a Soloff cubic (19 coefficients v1.0 / 20 v1.1 "
        "per axis, one float per line) that has no camera centre or rotation "
        "to convert. The foreign model is evaluated on a grid over the "
        "measurement volume supplied by the user, regenerating (XYZ, uv) "
        "pairs; a DLT seed + presorted full_calibration then fit openptv2's "
        "physical model. Valid only inside the fitted volume — a cubic "
        "diverges fast outside it."
    ),
    requires=(
        "Per-camera soloff_c{N}x.txt / soloff_c{N}y.txt, the measurement "
        "volume bounds (mm) the polynomial was fitted over, sensor size and "
        "pixel pitch."
    ),
    produces_seed=False,
    best_for="A rig calibrated in proPTV with only its Soloff files surviving.",
    avoid_when="The volume bounds are unknown, or proPTV marker points (door A) are available instead.",
    citation="RobinBarta/proPTV (Soloff polynomial, code/main/functions/soloff.py)",
)
CALIBRATION_SOURCE_REGISTRY[PROPTV_SOLOFF_INFO.name] = PROPTV_SOLOFF_INFO

MYPTV_TSAI_INFO = CalibrationSourceInfo(
    name="myptv_tsai",
    display_name="MyPTV Tsai model (camN)",
    short_description="MyPTV Tsai pinhole+correction → resampled points → bundle adjust",
    algorithm_summary=(
        "MyPTV's Tsai camera file (centre O, angles theta, focal length in "
        "pixels, principal-point offsets, 3x5/3x9 correction matrix E) is "
        "evaluated exactly as MyPTV evaluates it — correction solve included "
        "— on a grid over the supplied measurement volume, then DLT-seeded "
        "and bundle-adjusted into openptv2's model. Resampling sidesteps "
        "MyPTV's pixel-unit focal length and absolute-pixel correction basis."
    ),
    requires="Per-camera MyPTV Tsai files (cam1, cam2, ...), volume bounds, pixel pitch.",
    produces_seed=False,
    best_for="A rig calibrated with MyPTV's Tsai model.",
    avoid_when="MyPTV camN_cal_points are available (door A points file is more direct), or the volume bounds are unknown.",
    citation="ronshnapp/MyPTV (myptv/TsaiModel/camera.py)",
)
CALIBRATION_SOURCE_REGISTRY[MYPTV_TSAI_INFO.name] = MYPTV_TSAI_INFO

MYPTV_EXTZOLOF_INFO = CalibrationSourceInfo(
    name="myptv_extended_zolof",
    display_name="MyPTV extended-Zolof model (camN)",
    short_description="MyPTV cubic forward polynomial → resampled points → bundle adjust",
    algorithm_summary=(
        "MyPTV's extended-Zolof camera file carries a cubic lab->image "
        "polynomial A (17/19/20 terms by per-axis order) plus ray-direction "
        "polynomials B/C. Only A defines the forward projection, so it is "
        "evaluated on a grid over the supplied volume and refit with "
        "openptv2's physical model (DLT seed + presorted bundle adjust). "
        "Valid only inside the fitted volume."
    ),
    requires="Per-camera MyPTV extendedZolof files, volume bounds, sensor size and pixel pitch.",
    produces_seed=False,
    best_for="A rig calibrated with MyPTV's extended-Zolof model.",
    avoid_when="The volume bounds are unknown, or MyPTV camN_cal_points are available instead.",
    citation="ronshnapp/MyPTV (myptv/extendedZolof/camera.py)",
)
CALIBRATION_SOURCE_REGISTRY[MYPTV_EXTZOLOF_INFO.name] = MYPTV_EXTZOLOF_INFO

PYOPENLPT_INFO = CalibrationSourceInfo(
    name="pyopenlpt",
    display_name="pyOpenLPT camera (PINHOLE/POLYNOMIAL/PINPLATE)",
    short_description="pyOpenLPT pinhole/polynomial/refractive models → resampled points",
    algorithm_summary=(
        "pyOpenLPT's sectioned camera files: PINHOLE (OpenCV-style K/dist/"
        "rvec/R/tvec, shipped with negative fy), POLYNOMIAL (per-axis "
        "power tables), and PINPLATE (pinhole + parallel-plate refractive "
        "stack). Each is evaluated with pyOpenLPT's own forward projection "
        "— scalar-Snell ray trace for PINPLATE — on a grid over the "
        "supplied volume, then DLT-seeded and bundle-adjusted. Resampling "
        "preserves the negative-fy and refraction conventions exactly "
        "inside the volume instead of converting them coefficient by "
        "coefficient."
    ),
    requires="Per-camera pyOpenLPT camN.txt files, volume bounds and pixel pitch (sensor size is in the files).",
    produces_seed=False,
    best_for="A rig calibrated in pyOpenLPT/OpenLPT, refractive setups included.",
    avoid_when="The foreign fit absorbed refraction into a pinhole model and real optics (--mmp) are then switched on — that double-counts refraction; refit in air or supply the real media deliberately.",
    citation="Shiyong-Tan/pyOpenLPT (inc/libMath/Camera.h, Camera.cpp)",
)
CALIBRATION_SOURCE_REGISTRY[PYOPENLPT_INFO.name] = PYOPENLPT_INFO

PYCALIB_INFO = CalibrationSourceInfo(
    name="pycalib",
    display_name="pycalib YAML/JSON (K, d, R, t)",
    short_description="nbhr/pycalib save_calib files → .ori seed, then refit",
    algorithm_summary=(
        "pycalib (Nobuhara) saves batched or per-camera YAML/JSON with OpenCV"
        "-convention K, 8-coefficient rational distortion d, R and t. When d"
        " is representable (k4.. zero) the camera converts algebraically via"
        " calibration_from_opencv; rational cameras (e.g. wide-angle GoPro"
        " fits) are resampled on a grid over the supplied volume and refit"
        " into openptv2's model. The pycalib world scale is arbitrary:"
        " --scale converts units to mm, and tracer self-calibration anchored"
        " to a known body/dumbbell then fixes scale and frame in openptv2's"
        " lab convention before tracking."
    ),
    requires="pycalib save_calib file(s) with R/t (BA result, not intrinsics-only), sensor size, pixel pitch, and (for rational distortion or refit without points) volume bounds in pycalib world units.",
    produces_seed=True,
    best_for="A rig calibrated with pycalib notebooks (ChAruCo intrinsics + BA extrinsics) whose files should seed openptv2 tracking.",
    avoid_when="The pycalib fit is intrinsics-only (no R/t), or its world scale/frame is unknown and no anchor (known body/dumbbell) is available to fix them afterwards.",
    citation="nbhr/pycalib (pycalib/util.py save_calib/load_calib, pycalib/ba.py)",
)
CALIBRATION_SOURCE_REGISTRY[PYCALIB_INFO.name] = PYCALIB_INFO


def get_source_info(name: str) -> CalibrationSourceInfo:
    """Look up a calibration source's metadata by name."""
    try:
        return CALIBRATION_SOURCE_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(CALIBRATION_SOURCE_REGISTRY))
        raise KeyError(
            f"Unknown calibration source {name!r}. Available: {available}"
        ) from None


def list_sources() -> list[str]:
    """Names of all registered calibration sources."""
    return sorted(CALIBRATION_SOURCE_REGISTRY)


__all__ = [
    "CALIBRATION_SOURCE_REGISTRY",
    "CalibrationPointSet",
    "CalibrationSourceInfo",
    "get_source_info",
    "list_sources",
]
