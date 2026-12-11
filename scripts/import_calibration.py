#!/usr/bin/env python
"""Import a foreign calibration into openPTV .ori/.addpar.

Doors → one bundle adjust, per docs/plans/2026-08-30-calibration-hub-multi-source.md
and ...-plate_rig-dots-plate-pipeline.md:

    # OpenCV model (+ optional already-matched points) -> seed + refine
    uv run python scripts/import_calibration.py \
        --model-dir <dir with calib_c*.txt> \
        --points-dir <dir with c*_xyXYZ.txt> \
        --num-cams 4 --imx 2560 --imy 2048 --pix 0.005 \
        --out cal_refined [--no-refine] [--pixel-origin corner|centre] [--json report.json]

    # Foreign package models (door C): evaluate the foreign model on a grid
    # over YOUR measurement volume, then DLT-seed + bundle-adjust.  The
    # volume bounds are required — a foreign polynomial is only valid
    # inside the volume it was fitted on, and guessing bounds would
    # silently extrapolate it.
    uv run python scripts/import_calibration.py --source proptv \
        --model-dir <dir with c<N>/soloff_c<N>{x,y}.txt> \
        --volume xmin,xmax,ymin,ymax,zmin,zmax --grid 5,5,5 \
        --num-cams 4 --imx 2560 --imy 2048 --pix 0.005 --out cal_refined

    uv run python scripts/import_calibration.py --source myptv-tsai \
        --model-dir <dir with cam1, cam2, ...> \
        --volume xmin,xmax,ymin,ymax,zmin,zmax --pix 0.005 --out cal_refined

    uv run python scripts/import_calibration.py --source myptv-extzolof \
        --model-dir <dir with cam1, cam2, ...> \
        --volume xmin,xmax,ymin,ymax,zmin,zmax \
        --num-cams 4 --imx 2560 --imy 2048 --pix 0.005 --out cal_refined

    uv run python scripts/import_calibration.py --source pyopenlpt \
        --model-dir <dir with cam1.txt, cam2.txt, ...> \
        --volume xmin,xmax,ymin,ymax,zmin,zmax --pix 0.005 --out cal_refined

    uv run python scripts/import_calibration.py --source auto \
        --model-dir <dir> --volume xmin,xmax,ymin,ymax,zmin,zmax \
        --pix 0.005 --out cal_refined

    # Already-matched points (MyPTV camN_cal_points, proPTV markers_cN.txt,
    # Multiview cN_xyXYZ.txt): DLT-seeded, no volume bounds needed.
    uv run python scripts/import_calibration.py --source points \
        --points-dir <dir> --num-cams 4 --imx 2560 --imy 2048 --pix 0.005 \
        --out cal_refined

    # pycalib save_calib files (batched BA result or per-camera YAML/JSON):
    # direct conversion when distortion allows, resampling for rational d.
    # --scale converts pycalib world units to mm (default 1.0).
    uv run python scripts/import_calibration.py --source pycalib \
        --model-dir <output-ba.json or dir with cam1.yaml, ...> \
        --num-cams 15 --imx 5312 --imy 2988 --pix 0.0016 --scale 1.0 \
        [--volume xmin,xmax,ymin,ymax,zmin,zmax] [--points-dir <dir>] \
        --out cal_refined

    uv run python scripts/import_calibration.py seed \
        --rig rig.yaml --dataset <dir> [--out <dir>] [--overwrite] [--dry-run]

``--source`` values: ``opencv`` (default, backward compatible), ``proptv``,
``myptv-tsai``, ``myptv-extzolof``, ``pyopenlpt``, ``pycalib``, ``points``,
``auto`` (sniff the model files).  For package sources the sensor size is read from the files when
MyPTV/pyOpenLPT provide it (pass ``--imx/--imy`` to override or when using
proPTV / extended-Zolof, whose files carry no sensor size).  ``--no-refine``
on a package source writes the DLT seed fitted to the resampled points
(those models have no algebraic .ori conversion); without it the seed is
bundle-adjusted presorted, exactly like the points door.

No cv2 dependency — numpy/scipy only.  The OpenCV converter is the verified
``S``-on-right block (hub 108); the points reader covers proPTV/MyPTV/
Multiview-Calibration/DaVis 5-col files.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

# allow `uv run python scripts/...` without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openptv2.algorithms.calibration import Calibration
from openptv2.algorithms.parameters import ControlPar, MmNp
from openptv2.autocalibration import calibrate_from_source, cross_camera_rcm
from openptv2.calibration_import import (
    calibration_from_opencv,
    calibration_from_pycalib,
    points_from_myptv_extended_zolof,
    points_from_myptv_tsai,
    points_from_proptv_soloff,
    points_from_pycalib_calib,
    points_from_pyopenlpt,
    pycalib_camera_dicts,
    read_myptv_extended_zolof,
    read_myptv_tsai,
    read_opencv_flat15,
    read_proptv_soloff,
    read_pycalib_calib,
    read_pyopenlpt_camera,
    read_xyXYZ,
)
from openptv2.calibration_registry import CalibrationPointSet
from openptv2.calibration_seed import seed_from_dlt


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")

    # default import command (no subcommand name for backwards compat — hub Step 5
    # shows `import_calibration.py --model-dir ...` with no subcommand)
    # We implement it as optional subcommand "import" plus top-level flags.
    ap_import = sub.add_parser("import", help="OpenCV model (+ optional points) → .ori")
    ap_seed = sub.add_parser("seed", help="rig.yaml look-at → .ori")

    def _add_import_args(p):
        p.add_argument(
            "--source",
            choices=["opencv", "proptv", "myptv-tsai", "myptv-extzolof", "pyopenlpt", "pycalib", "points", "auto"],
            default="opencv",
            help="foreign calibration source (default: opencv, backward compatible)",
        )
        p.add_argument(
            "--volume",
            type=str,
            default=None,
            help="xmin,xmax,ymin,ymax,zmin,zmax in mm (lab frame of the foreign "
            "model); REQUIRED for proptv/myptv-*/pyopenlpt resampling — the "
            "volume the foreign model was fitted on; never guessed",
        )
        p.add_argument(
            "--grid",
            type=str,
            default="5,5,5",
            help="resampling grid counts nx,ny,nz (package sources only)",
        )
        p.add_argument(
            "--scale",
            type=float,
            default=1.0,
            help="mm per pycalib world unit (pycalib source only; pycalib "
            "worlds are usually up-to-scale, so pass the mm value of a known "
            "length in that world, or 1.0 and fix scale later with an "
            "anchored self-calibration)",
        )
        p.add_argument(
            "--mmp",
            type=str,
            default=None,
            help="n1,n2,n3,d for the refinement optics (default: air 1,1,1,0). "
            "Only set real media together with a deliberate refit — a foreign "
            "calibration shot through water has refraction already absorbed "
            "into its terms, so switching indices on double-counts it.",
        )
        p.add_argument(
            "--model-dir",
            type=Path,
            help="dir with calib_c*.txt (OpenCV), soloff_c*, MyPTV camN, or pyOpenLPT camN.txt",
        )
        p.add_argument("--points-dir", type=Path, help="dir with c*_xyXYZ.txt (5-col)")
        p.add_argument("--num-cams", type=int, default=4)
        p.add_argument(
            "--imx", type=int, default=None,
            help="sensor width px (required for opencv/proptv/extzolof; derived "
            "from the camera files for myptv-tsai/pyopenlpt when omitted)",
        )
        p.add_argument(
            "--imy", type=int, default=None,
            help="sensor height px (see --imx)",
        )
        p.add_argument(
            "--pix",
            type=float,
            required=True,
            help="pixel pitch in mm (pix_x); pix_y derived as cc/fy",
        )
        p.add_argument(
            "--pix-y",
            type=float,
            default=None,
            help="override pix_y when fx!=fy is not isotropic",
        )
        p.add_argument(
            "--out",
            type=Path,
            required=True,
            help="output directory for camN.ori/.addpar",
        )
        p.add_argument(
            "--no-refine",
            action="store_true",
            help="pure algebraic import, no bundle adjust",
        )
        p.add_argument("--pixel-origin", choices=["corner", "centre"], default="corner")
        p.add_argument(
            "--json",
            type=Path,
            default=None,
            dest="json_path",
            help="write report JSON here",
        )
        p.add_argument(
            "--eps",
            type=int,
            default=15,
            help="sortgrid eps for refinement (presorted bypass still needs it for report)",
        )
        p.add_argument(
            "--glass-vec",
            nargs=3,
            type=float,
            default=[0, 0, 1],
            help="glass normal vector",
        )

    _add_import_args(ap)
    _add_import_args(ap_import)

    ap_seed.add_argument("--rig", type=Path, required=True, help="rig.yaml path")
    ap_seed.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="dataset root (for cam_files resolution)",
    )
    ap_seed.add_argument(
        "--out",
        type=Path,
        default=None,
        help="override output dir (default: dataset via cam_files)",
    )
    ap_seed.add_argument("--overwrite", action="store_true")
    ap_seed.add_argument(
        "--dry-run",
        action="store_true",
        help="print derived eps / sortgrid counts without writing",
    )

    args = ap.parse_args()
    # Normalize: if cmd is None but import flags given, treat as import
    if args.cmd is None and (
        getattr(args, "model_dir", None) is not None
        or getattr(args, "points_dir", None) is not None
        or getattr(args, "source", "opencv") != "opencv"
    ):
        args.cmd = "import"
    if args.cmd is None:
        ap.print_help()
        sys.exit(2)
    return args


def _detect_index_offset(exists: Callable[[int], bool]) -> int:
    """Indexing scheme of a numbered file family: 0 if the n=0 file exists,
    else 1 if the n=1 file exists, else 0.

    Detecting the scheme once per directory (instead of trying ``cam`` then
    ``cam + 1`` for every camera) prevents one camera's file being reused
    for the next camera when the family is 1-indexed: cam 0 picks ``..._1``
    and cam 1 would otherwise pick ``..._1`` again.
    """
    if exists(0):
        return 0
    if exists(1):
        return 1
    return 0


def _find_model_files(model_dir: Path, num_cams: int) -> list[Path]:
    templates = ["calib_c{n}.txt", "cam{n}.txt"]
    offset = _detect_index_offset(
        lambda n: any((model_dir / t.format(n=n)).exists() for t in templates)
    )
    cands = []
    for cam in range(num_cams):
        n = cam + offset
        for name in [t.format(n=n) for t in templates]:
            p = model_dir / name
            if p.exists():
                cands.append(p)
                break
        else:
            # glob fallback for nonstandard names: sorted matches, cam index
            matches = list(
                dict.fromkeys(
                    sorted(model_dir.glob(f"*c{n}*calib*.txt"))
                    + sorted(model_dir.glob("*calib*.txt"))
                )
            )
            if len(matches) >= num_cams:
                cands.append(matches[cam])
            else:
                raise FileNotFoundError(f"no model file for cam {cam} in {model_dir}")
    return cands


def _find_points_files(points_dir: Path, num_cams: int) -> list[Path]:
    # Template groups in priority order, each with its own detected indexing
    # scheme (see _detect_index_offset). proPTV markers and the demo's
    # markerlist files are 0-indexed; MyPTV camN_cal_points is 1-indexed.
    groups = [
        ["c{n}_xyXYZ.txt", "cam{n}_xyXYZ.txt"],
        ["markers_c{n}.txt", "markerlist_c{n}.txt"],
        ["cam{n}_cal_points", "cam{n}_cal_points.txt"],
    ]
    offsets = [
        _detect_index_offset(
            lambda n, g=group: any(
                (points_dir / t.format(n=n)).exists() for t in g
            )
        )
        for group in groups
    ]
    out = []
    for cam in range(num_cams):
        found = None
        tried: list[str] = []
        for group, offset in zip(groups, offsets):
            n = cam + offset
            for t in group:
                name = t.format(n=n)
                tried.append(name)
                p = points_dir / name
                if p.exists():
                    found = p
                    break
            if found is not None:
                break
        if found is not None:
            out.append(found)
            continue
        # glob fallback for nonstandard names: any known flavour, cam index
        matches: list[Path] = []
        for pat in ("*xyXYZ*.txt", "markers_c*.txt", "markerlist_c*.txt", "*_cal_points", "*_cal_points.txt"):
            matches.extend(sorted(points_dir.glob(pat)))
        matches = list(dict.fromkeys(matches))
        if len(matches) >= num_cams:
            out.append(matches[cam])
        else:
            raise FileNotFoundError(
                f"no points file for cam {cam} in {points_dir} "
                f"(tried {', '.join(tried)})"
            )
    return out


def _find_numbered_cam_files(model_dir: Path, num_cams: int) -> list[Path]:
    """MyPTV ``cam1, cam2, ...`` and pyOpenLPT ``cam1.txt, ...`` (1-indexed).

    A 0-indexed ``cam0...`` layout is also accepted, detected once for the
    whole directory (see :func:`_detect_index_offset`).
    """
    templates = ["cam{n}", "cam{n}.txt"]
    offset = _detect_index_offset(
        lambda n: any((model_dir / t.format(n=n)).exists() for t in templates)
    )
    out = []
    for cam in range(num_cams):
        n = cam + offset
        names = [t.format(n=n) for t in templates]
        found = None
        for name in names:
            p = model_dir / name
            if p.exists():
                found = p
                break
        if found is None:
            raise FileNotFoundError(
                f"no camera file for cam {cam + 1} in {model_dir} "
                f"(tried {', '.join(names)})"
            )
        out.append(found)
    return out


def _find_proptv_soloff_files(model_dir: Path, num_cams: int) -> list[tuple[Path, Path]]:
    """proPTV ``c{N}/soloff_c{N}{x,y}.txt`` (0-indexed; 1-indexed accepted).

    The indexing scheme is detected once for the whole directory (see
    :func:`_detect_index_offset`); within a camera the nested layout is
    tried before the flat one.
    """

    def _pairs(n: int) -> tuple[tuple[Path, Path], tuple[Path, Path]]:
        return (
            (model_dir / f"c{n}" / f"soloff_c{n}x.txt", model_dir / f"c{n}" / f"soloff_c{n}y.txt"),
            (model_dir / f"soloff_c{n}x.txt", model_dir / f"soloff_c{n}y.txt"),
        )

    offset = _detect_index_offset(
        lambda n: any(p[0].exists() and p[1].exists() for p in _pairs(n))
    )
    out = []
    for cam in range(num_cams):
        n = cam + offset
        found = None
        for cand in _pairs(n):
            if cand[0].exists() and cand[1].exists():
                found = cand
                break
        if found is None:
            raise FileNotFoundError(
                f"no proPTV Soloff pair for cam {cam} in {model_dir} "
                f"(tried c{n}/soloff_c{n}{{x,y}}.txt and flat soloff_c{n}{{x,y}}.txt)"
            )
        out.append(found)
    return out


def _parse_volume(text: str | None) -> tuple[float, ...]:
    if text is None:
        raise ValueError(
            "need --volume xmin,xmax,ymin,ymax,zmin,zmax (mm) for a package "
            "source: the foreign model is resampled on your measurement "
            "volume, and bounds are never guessed (a polynomial extrapolated "
            "outside its fitted volume diverges)"
        )
    parts = text.split(",")
    if len(parts) != 6:
        raise ValueError(f"--volume must be xmin,xmax,ymin,ymax,zmin,zmax, got {text!r}")
    try:
        bounds = tuple(float(v) for v in parts)
    except ValueError as exc:
        raise ValueError(f"--volume values must be numbers, got {text!r}") from exc
    if not (bounds[1] > bounds[0] and bounds[3] > bounds[2] and bounds[5] > bounds[4]):
        raise ValueError(f"--volume must have max > min per axis, got {text!r}")
    return bounds


def _parse_grid(text: str | None) -> tuple[int, int, int]:
    parts = (text or "5,5,5").split(",")
    if len(parts) != 3:
        raise ValueError(f"--grid must be nx,ny,nz, got {text!r}")
    try:
        grid = tuple(int(v) for v in parts)
    except ValueError as exc:
        raise ValueError(f"--grid values must be integers, got {text!r}") from exc
    if any(c < 2 for c in grid):
        raise ValueError(f"--grid counts must each be >= 2, got {text!r}")
    return grid  # type: ignore[return-value]


def _mmp_from_args(args) -> MmNp:
    text = getattr(args, "mmp", None)
    if text is None:
        return MmNp(n1=1.0, n2=[1.0], d=[0.0], n3=1.0)
    parts = text.split(",")
    if len(parts) != 4:
        raise ValueError(f"--mmp must be n1,n2,n3,d, got {text!r}")
    try:
        n1, n2, n3, d = (float(v) for v in parts)
    except ValueError as exc:
        raise ValueError(f"--mmp values must be numbers, got {text!r}") from exc
    if min(n1, n2, n3) <= 0:
        raise ValueError(f"--mmp refractive indices must be positive, got {text!r}")
    return MmNp(n1=n1, n2=[n2], d=[d], n3=n3)


_PACKAGE_REGISTRY_NAMES = {
    "proptv": "proptv_soloff",
    "myptv-tsai": "myptv_tsai",
    "myptv-extzolof": "myptv_extended_zolof",
    "pyopenlpt": "pyopenlpt",
    "points": "points_file",
}


def _resolve_source(source: str, model_dir: Path) -> str:
    if source != "auto":
        return source
    if sorted(model_dir.rglob("soloff_c*x.txt")):
        return "proptv"
    for pattern in ("cam*", "calib_c*"):
        for f in sorted(model_dir.glob(pattern)):
            if not f.is_file():
                continue
            try:
                head = f.read_text(errors="ignore")[:2000]
            except OSError:
                continue
            if "Tsai model camera" in head:
                return "myptv-tsai"
            if "extendedZolof" in head:
                return "myptv-extzolof"
            if "# Camera Model" in head:
                return "pyopenlpt"
    for pat in ("*.json", "*.yaml", "*.yml", "*.json.gz", "*.yaml.gz", "*.json.bz2"):
        for f in sorted(model_dir.glob(pat)):
            try:
                parsed = read_pycalib_calib(f)
            except Exception:
                continue
            if parsed.get("R") is not None:
                return "pycalib"
    if sorted(model_dir.glob("calib_c*.txt")):
        return "opencv"
    raise ValueError(
        f"--source auto: could not recognise any known calibration format in {model_dir} "
        "(looked for soloff_c*x.txt, MyPTV camN, pyOpenLPT camN.txt with '# Camera Model', calib_c*.txt)"
    )


def _write_report(results, cpar, out: Path, json_path: Path | None) -> None:
    """Per-camera RMS + cross-camera RCM + pairwise separations (stdout/JSON)."""
    rcm = cross_camera_rcm(results, cpar)
    if rcm:
        print(
            f"cross_camera RCM: median={rcm['median']:.4f}mm p90={rcm['p90']:.4f} n={rcm['n_points']} common={rcm['n_common']}"
        )
    else:
        print("cross_camera RCM: n/a (<2 cams or <3 common points)")
    poses = np.array([r.cal.get_pos() for r in results if r.cal is not None])
    if len(poses) >= 2:
        print("pairwise |C_a - C_b| [mm]:")
        for i in range(len(poses)):
            for j in range(len(poses)):
                if j > i:
                    print(f"  cam{i + 1}-cam{j + 1}: {float(np.linalg.norm(poses[i] - poses[j])):.1f}")
    if json_path is not None:
        rep = {
            "per_cam": [
                {
                    "cam": r.cam,
                    "matched": int(r.matched),
                    "nfix": int(r.nfix),
                    "rms": float(r.rms),
                    "flags": r.flags,
                }
                for r in results
            ],
            "rcm": rcm,
            "pairwise_sep": {
                f"{i + 1}-{j + 1}": float(np.linalg.norm(poses[i] - poses[j]))
                for i in range(len(poses))
                for j in range(i + 1, len(poses))
                if j > i
            },
            "out": str(out),
        }
        json_path.write_text(json.dumps(rep, indent=2))
        print(f"report JSON: {json_path}")


def _run_package_import(args, source: str) -> int:
    """Door C: resample a proPTV/MyPTV/pyOpenLPT model -> DLT seed -> refine."""
    try:
        # Points files are measurements, not a model to extrapolate: no
        # volume bounds needed (or used) for them.
        bounds = None if source == "points" else _parse_volume(getattr(args, "volume", None))
        grid = _parse_grid(getattr(args, "grid", None))
        mm = _mmp_from_args(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model_dir: Path | None = getattr(args, "model_dir", None)
    num_cams: int = int(args.num_cams or 4)
    pix = float(args.pix)
    out: Path = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registry_name = _PACKAGE_REGISTRY_NAMES[source]

    # Per-camera resampled correspondences (+ sensor size where the file has one).
    per_cam_points: list[tuple[np.ndarray, np.ndarray, str]] = []
    derived_imx: int | None = args.imx
    derived_imy: int | None = args.imy
    if source == "points":
        points_dir = getattr(args, "points_dir", None)
        if points_dir is None:
            print("error: need --points-dir for --source points", file=sys.stderr)
            return 2
        for f in _find_points_files(Path(points_dir), num_cams):
            img, ref = read_xyXYZ(f)
            per_cam_points.append((ref, img, str(f)))
    elif source == "proptv":
        for cam, (xf, yf) in enumerate(_find_proptv_soloff_files(model_dir, num_cams)):
            sol = read_proptv_soloff(xf, yf)
            ref, img = points_from_proptv_soloff(
                sol["ax"], sol["ay"], bounds, grid, imx=args.imx, imy=args.imy
            )
            per_cam_points.append((ref, img, f"{xf} + {yf}"))
    elif source == "myptv-tsai":
        for f in _find_numbered_cam_files(model_dir, num_cams):
            camd = read_myptv_tsai(f)
            ref, img = points_from_myptv_tsai(
                camd, bounds, grid, imx=args.imx, imy=args.imy
            )
            per_cam_points.append((ref, img, str(f)))
            if derived_imx is None and camd.get("resolution") is not None:
                derived_imx, derived_imy = camd["resolution"]
    elif source == "myptv-extzolof":
        for f in _find_numbered_cam_files(model_dir, num_cams):
            camd = read_myptv_extended_zolof(f)
            ref, img = points_from_myptv_extended_zolof(
                camd, bounds, grid, imx=args.imx, imy=args.imy
            )
            per_cam_points.append((ref, img, str(f)))
    elif source == "pyopenlpt":
        for f in _find_numbered_cam_files(model_dir, num_cams):
            camd = read_pyopenlpt_camera(f)
            ref, img = points_from_pyopenlpt(
                camd, bounds, grid, imx=args.imx, imy=args.imy
            )
            per_cam_points.append((ref, img, str(f)))
            if derived_imx is None:
                derived_imx, derived_imy = camd.get("imx"), camd.get("imy")
    else:  # pragma: no cover - guarded by _resolve_source choices
        print(f"error: unknown package source {source!r}", file=sys.stderr)
        return 2

    if derived_imx is None or derived_imy is None:
        print(
            f"error: need --imx/--imy for --source {source} "
            "(its camera files carry no sensor size)",
            file=sys.stderr,
        )
        return 2

    cpar = ControlPar(
        num_cams=num_cams,
        imx=int(derived_imx),
        imy=int(derived_imy),
        pix_x=pix,
        pix_y=float(args.pix_y) if args.pix_y is not None else pix,
        mm=mm,
        chfield=0,
        tiff_flag=1,
        hp_flag=1,
        allCam_flag=0,
        img_base_name=[""] * num_cams,
        cal_img_base_name=[""] * num_cams,
    )
    eps = int(getattr(args, "eps", 15))
    no_refine = bool(getattr(args, "no_refine", False))
    results = []
    for cam, (ref, img, label) in enumerate(per_cam_points):
        seed = seed_from_dlt(ref, img, cpar)
        origin = label if source == "points" else f"resampled from {label}"
        print(
            f"cam{cam + 1}: {len(ref)} points ({origin}); "
            f"DLT seed C=({seed.ext_par.x0:.1f},{seed.ext_par.y0:.1f},{seed.ext_par.z0:.1f}) "
            f"cc={seed.int_par.cc:.3f}"
        )
        if no_refine:
            ori = out / f"cam{cam + 1}.ori"
            add = out / f"cam{cam + 1}.addpar"
            if ori.exists():
                shutil.copy2(ori, Path(str(ori) + ".autobck"))
            seed.to_file(str(ori), str(add))
            print(f"wrote {ori} + {add}")
            continue
        ps = CalibrationPointSet(ref_pts=ref, img_pts=img, seed=seed)
        res = calibrate_from_source(registry_name, cam, cpar, ps, eps=eps, presorted=True)
        results.append(res)
        ori = out / f"cam{cam + 1}.ori"
        add = out / f"cam{cam + 1}.addpar"
        if ori.exists():
            shutil.copy2(ori, Path(str(ori) + ".autobck"))
        res.cal.to_file(str(ori), str(add))
        print(
            f"cam{cam + 1}: refined matched {res.matched}/{res.nfix} RMS={res.rms:.4f}px flags={'+'.join(res.flags)} -> {ori}"
        )
    if no_refine:
        print(
            "note: --no-refine writes the DLT seed fitted to the resampled "
            "points only; re-run without --no-refine for the bundle adjustment"
        )
        return 0
    _write_report(results, cpar, out, getattr(args, "json_path", None))
    return 0


_PYCALIB_EXTS = (".json", ".yaml", ".yml", ".json.gz", ".yaml.gz", ".yml.gz", ".json.bz2", ".yaml.bz2")


def _load_pycalib_cameras(model_dir: Path, num_cams: int):
    """Load pycalib cameras: per-camera cam{N} files, else one batched file.

    Returns ``(cams, effective_num_cams)`` where each cam is a
    ``{K, d, R, t}`` dict.  A batched file's camera count wins over the
    CLI ``--num-cams`` (the user pointed at that file explicitly).
    """
    model_dir = Path(model_dir)
    if model_dir.is_file():
        parsed = read_pycalib_calib(model_dir)
        return pycalib_camera_dicts(parsed), parsed["n_cameras"]
    # One indexing scheme per directory (see _detect_index_offset): trying
    # cam{cam+1} then cam{cam} per camera would reuse cam1 for cam 2 in a
    # 0-indexed layout.
    offset = _detect_index_offset(
        lambda n: any((model_dir / f"cam{n}{ext}").exists() for ext in _PYCALIB_EXTS)
    )
    per_cam: list[Path] = []
    for cam in range(num_cams):
        found = None
        for ext in _PYCALIB_EXTS:
            p = model_dir / f"cam{cam + offset}{ext}"
            if p.exists():
                found = p
                break
        if found is None:
            per_cam = []
            break
        per_cam.append(found)
    if per_cam:
        cams = []
        for f in per_cam:
            dicts = pycalib_camera_dicts(read_pycalib_calib(f))
            if len(dicts) != 1:
                raise ValueError(f"{f}: per-camera file must contain exactly 1 camera, got {len(dicts)}")
            cams.append(dicts[0])
        return cams, num_cams
    fallback = None
    for pat in ("*.json", "*.yaml", "*.yml", "*.json.gz", "*.yaml.gz", "*.yml.gz", "*.json.bz2", "*.yaml.bz2"):
        for f in sorted(model_dir.glob(pat)):
            try:
                parsed = read_pycalib_calib(f)
                dicts = pycalib_camera_dicts(parsed)
            except Exception:
                continue
            if fallback is None:
                fallback = (dicts, len(dicts))
            if len(dicts) >= num_cams:
                return dicts, len(dicts)
    if fallback is not None:
        return fallback
    raise FileNotFoundError(
        f"no pycalib calibration found in {model_dir} "
        f"(tried per-camera cam1... files and batched save_calib *.json/*.yaml with R/t)"
    )


def _run_pycalib_import(args) -> int:
    """pycalib door: direct OpenCV-style conversion, resample fallback for rational d.

    Cameras with representable distortion convert algebraically (seed);
    rational-distortion cameras (e.g. wide-angle fits) are resampled on the
    ``--volume`` grid and DLT-seeded.  Refinement uses ``--points-dir`` if
    given, else the resampled grid, else (direct cameras only) the algebraic
    conversion is written as-is.  ``--scale`` converts pycalib world units
    to mm; with neither scale nor anchor the result keeps pycalib's arbitrary
    scale — fix that afterwards with an anchored self-calibration.
    """
    try:
        mm = _mmp_from_args(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.imx is None or args.imy is None:
        print(
            "error: need --imx/--imy for --source pycalib "
            "(pycalib files carry no sensor size)",
            file=sys.stderr,
        )
        return 2
    scale = float(getattr(args, "scale", 1.0))
    if scale <= 0:
        print(f"error: --scale must be positive, got {scale}", file=sys.stderr)
        return 2
    try:
        cams, num_cams = _load_pycalib_cameras(Path(args.model_dir), int(args.num_cams or 4))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if len(cams) != int(args.num_cams or 4):
        print(f"note: pycalib file(s) contain {len(cams)} cameras; using that count")
    imx, imy, pix = int(args.imx), int(args.imy), float(args.pix)
    out: Path = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = int(getattr(args, "eps", 15))
    no_refine = bool(getattr(args, "no_refine", False))
    points_files = (
        _find_points_files(Path(args.points_dir), num_cams)
        if getattr(args, "points_dir", None) is not None
        else None
    )

    # Direct algebraic conversion per camera (fails only on rational terms).
    directs: list = []
    pix_y_used = float(args.pix_y) if args.pix_y is not None else None
    for camd in cams:
        try:
            cal, py_used = calibration_from_pycalib(
                camd["K"], camd["d"], camd["R"], camd["t"],
                imx=imx, imy=imy, pix_x=pix, pix_y=args.pix_y, scale=scale,
                glass_vec=tuple(getattr(args, "glass_vec", [0, 0, 1])),
                pixel_origin=getattr(args, "pixel_origin", "corner"),
                n1=float(mm.n1), n2=float(mm.n2[0]), n3=float(mm.n3),
                glass_d=float(mm.d[0]),
            )
            directs.append(cal)
            if pix_y_used is None:
                pix_y_used = float(py_used)
        except ValueError as exc:
            if "no representation" not in str(exc):
                raise
            directs.append(None)
    if pix_y_used is None:
        pix_y_used = pix

    use_resample = points_files is None and (
        getattr(args, "volume", None) is not None or any(d is None for d in directs)
    )
    bounds = grid = None
    if use_resample:
        try:
            bounds = _parse_volume(getattr(args, "volume", None))
            grid = _parse_grid(getattr(args, "grid", None))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    cpar = ControlPar(
        num_cams=num_cams,
        imx=imx, imy=imy, pix_x=pix, pix_y=pix_y_used, mm=mm,
        chfield=0, tiff_flag=1, hp_flag=1, allCam_flag=0,
        img_base_name=[""] * num_cams, cal_img_base_name=[""] * num_cams,
    )
    results = []
    for cam, camd in enumerate(cams):
        direct = directs[cam]
        ori = out / f"cam{cam + 1}.ori"
        add = out / f"cam{cam + 1}.addpar"
        if ori.exists():
            shutil.copy2(ori, Path(str(ori) + ".autobck"))
        if direct is not None:
            print(
                f"cam{cam + 1}: direct seed C=({direct.ext_par.x0:.3f},"
                f"{direct.ext_par.y0:.3f},{direct.ext_par.z0:.3f}) cc={direct.int_par.cc:.3f}"
            )
        else:
            print(f"cam{cam + 1}: rational distortion — resampling route")

        if no_refine and points_files is None:
            seed = direct
            if seed is None:
                ref, img = points_from_pycalib_calib(
                    camd, bounds, grid, scale=scale, imx=imx, imy=imy
                )
                seed = seed_from_dlt(ref, img, cpar)
            seed.to_file(str(ori), str(add))
            print(f"wrote {ori} + {add}")
            continue

        if points_files is not None:
            img, ref = read_xyXYZ(points_files[cam])
            label = points_files[cam].name
        elif use_resample:
            ref, img = points_from_pycalib_calib(
                camd, bounds, grid, scale=scale, imx=imx, imy=imy
            )
            label = "resampled pycalib model"
        elif direct is not None:
            direct.to_file(str(ori), str(add))
            print(f"wrote {ori} + {add} (algebraic conversion; pass --points-dir or --volume to refit)")
            continue
        else:  # pragma: no cover - volume parsing above already errors out
            print(f"error: cam{cam + 1}: need --volume or --points-dir", file=sys.stderr)
            return 2

        seed = direct if direct is not None else seed_from_dlt(ref, img, cpar)
        ps = CalibrationPointSet(ref_pts=ref, img_pts=img, seed=seed)
        res = calibrate_from_source("pycalib", cam, cpar, ps, eps=eps, presorted=True)
        results.append(res)
        res.cal.to_file(str(ori), str(add))
        print(
            f"cam{cam + 1}: refined matched {res.matched}/{res.nfix} RMS={res.rms:.4f}px "
            f"flags={'+'.join(res.flags)} points from {label} -> {ori}"
        )
    if results:
        _write_report(results, cpar, out, getattr(args, "json_path", None))
    return 0


def _run_import(args) -> int:
    model_dir: Path | None = getattr(args, "model_dir", None)
    points_dir: Path | None = getattr(args, "points_dir", None)
    num_cams: int = int(getattr(args, "num_cams", 4) or 4)
    source = getattr(args, "source", "opencv") or "opencv"
    if source == "points":
        return _run_package_import(args, "points")
    if model_dir is None:
        print("need --model-dir for import", file=sys.stderr)
        return 2
    try:
        resolved_source = _resolve_source(source, model_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if resolved_source == "pycalib":
        return _run_pycalib_import(args)
    if resolved_source != "opencv":
        return _run_package_import(args, resolved_source)
    if args.imx is None or args.imy is None:
        print(
            "error: need --imx/--imy for the OpenCV import "
            "(package sources derive the sensor size from their files when possible)",
            file=sys.stderr,
        )
        return 2
    imx = int(args.imx)
    imy = int(args.imy)
    pix = float(args.pix)
    pix_y = getattr(args, "pix_y", None)
    out: Path = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pixel_origin = getattr(args, "pixel_origin", "corner")
    no_refine = bool(getattr(args, "no_refine", False))
    glass_vec = tuple(getattr(args, "glass_vec", [0, 0, 1]))
    json_path: Path | None = getattr(args, "json_path", None)
    eps = int(getattr(args, "eps", 15))

    if model_dir is None:
        print("need --model-dir for import", file=sys.stderr)
        return 2
    model_files = _find_model_files(model_dir, num_cams)
    points_files = None
    if points_dir is not None and not no_refine:
        points_files = _find_points_files(points_dir, num_cams)

    # Build ControlPar for refinement (air by default — hub optics policy;
    # --mmp overrides deliberately, see its help)
    try:
        mm = _mmp_from_args(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cpar = ControlPar(
        num_cams=num_cams,
        imx=imx,
        imy=imy,
        pix_x=pix,
        pix_y=pix_y if pix_y is not None else pix,
        mm=mm,
        chfield=0,
        tiff_flag=1,
        hp_flag=1,
        allCam_flag=0,
        img_base_name=[""] * num_cams,
        cal_img_base_name=[""] * num_cams,
    )

    seeds: list[Calibration] = []
    for cam, mf in enumerate(model_files):
        rec = read_opencv_flat15(mf)
        K = np.array(
            [[rec["fx"], 0, rec["cx"]], [0, rec["fy"], rec["cy"]], [0, 0, 1.0]]
        )
        cal, pix_y_used = calibration_from_opencv(
            K,
            rec["dist"],
            rec["rvec"],
            rec["tvec"],
            imx=imx,
            imy=imy,
            pix_x=pix,
            pix_y=pix_y,
            glass_vec=glass_vec,
            pixel_origin=pixel_origin,
        )
        seeds.append(cal)
        if pix_y is None:
            cpar.pix_y = float(pix_y_used)
        print(
            f"cam{cam + 1}: seed C=({cal.ext_par.x0:.1f},{cal.ext_par.y0:.1f},{cal.ext_par.z0:.1f}) cc={cal.int_par.cc:.3f} pix_y={pix_y_used:.6f}"
        )

    if no_refine or points_files is None:
        for cam, cal in enumerate(seeds):
            ori = out / f"cam{cam + 1}.ori"
            add = out / f"cam{cam + 1}.addpar"
            if ori.exists():
                shutil.copy2(ori, Path(str(ori) + ".autobck"))
            cal.to_file(str(ori), str(add))
            print(f"wrote {ori} + {add}")
        return 0

    # Refine per cam on all points (presorted)
    results = []
    for cam in range(num_cams):
        img_pts, ref_pts = read_xyXYZ(points_files[cam])
        print(f"cam{cam + 1}: {len(ref_pts)} points from {points_files[cam].name}")
        ps = CalibrationPointSet(ref_pts=ref_pts, img_pts=img_pts, seed=seeds[cam])
        res = calibrate_from_source(
            "points_file", cam, cpar, ps, eps=eps, presorted=True
        )
        results.append(res)
        ori = out / f"cam{cam + 1}.ori"
        add = out / f"cam{cam + 1}.addpar"
        if ori.exists():
            shutil.copy2(ori, Path(str(ori) + ".autobck"))
        res.cal.to_file(str(ori), str(add))
        print(
            f"cam{cam + 1}: refined matched {res.matched}/{res.nfix} RMS={res.rms:.4f}px flags={'+'.join(res.flags)} -> {ori}"
        )

    _write_report(results, cpar, out, json_path)
    return 0


def _run_seed(args) -> int:
    from openptv2.calibration_seed import seed_rig, write_rig_ori

    rig = Path(args.rig)
    dataset = Path(args.dataset)
    if getattr(args, "out", None):
        # write_rig_ori resolves its paths inside dataset_dir via cam_files, so
        # there is nowhere to put an override.  This used to be parsed and then
        # dropped on the floor, quietly writing to the dataset instead.
        print(
            "error: seed --out is not implemented; .ori are written into the "
            "dataset via cam_files",
            file=sys.stderr,
        )
        return 2
    overwrite = bool(getattr(args, "overwrite", False))
    dry_run = bool(getattr(args, "dry_run", False))

    if dry_run:
        cals = seed_rig(rig)
        for cam, cal in cals.items():
            print(
                f"cam{cam + 1}: C=({cal.ext_par.x0:.1f},{cal.ext_par.y0:.1f},{cal.ext_par.z0:.1f}) "
                f"angles=({cal.ext_par.omega:.4f},{cal.ext_par.phi:.4f},{cal.ext_par.kappa:.4f}) "
                f"cc={cal.int_par.cc:.3f}"
            )
        print("dry-run: nothing written")
        return 0

    written = write_rig_ori(rig, dataset, overwrite=overwrite)
    for p in written:
        print(f"wrote {p}")
    return 0


def main() -> int:
    args = _parse_args()
    if args.cmd == "seed":
        return _run_seed(args)
    # import (including top-level without subcommand)
    return _run_import(args)


if __name__ == "__main__":
    sys.exit(main())
