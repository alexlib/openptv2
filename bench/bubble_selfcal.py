"""Phase 1 of docs/plans/2026-12-12-two-rig-setup-recalibration.md: self-calibration on long bubble tracks.

Reads a finished run (its parameters YAML, its calibration and ``res/run.zarr``) and the plate detections of the
setup (``labelled_all_frames.npz``: the labelled dots of every plate frame, per camera). Then:

  data      points seen by every camera, each on a blob of its own, on tracks of ``--long`` frames or more (real
            bubbles: a wrong match rarely lasts). The odd frames are fitted, the even frames only tested.
  anchor    the plate's reference frame (``--ref-frame``, the frame that defines the world: origin, axes, scale).
            Its dots, at their known positions, are held in the fit with a 3D prior (``--body-sigma``), so the
            scale and the frame stay where the plate put them. No camera is held fixed.
  fit       ``openptv2.selfcal.joint_self_calibrate``, one variant per ``--variants`` entry:
              ext       the camera positions and angles
              ext+pp    and the principal point
              ext+pp+k1 and the first radial distortion term (lens terms are limited to about ``--edge-px`` px
                        at the sensor corner)
              ext+pp+k1k2(+p)  and the second radial term (and the decentering terms p1, p2)
  re-anchor the fit holds the reference dots only loosely (the bubbles outnumber them), so the fitted cameras are
            moved together by one rotation and shift that puts the triangulated reference dots back on their known
            positions; the images the cameras make do not change. The scale stays as fitted
  report    per variant, against the cameras of the run:
              bubbles   held-out (even frames) residual of each camera: blob minus the projection of the point
                        triangulated from all cameras, p50 / p90 (px)
              plate     the reference frame: each camera's reprojection of the known dots (median px), the
                        triangulated dots' distance from their known positions, and the pitch in x and y (mm, the
                        plate's is 120 mm). The other plate frames, which no fit saw: planarity (rms distance from
                        a fitted plane, mm) and pitch error, by distance from the reference plane
              volume    how the triangulated bubbles move: the best affine map old -> new as a scale, its
                        stretches, and the mean shift (mm)
With ``--out`` the cameras of every variant are written to ``<out>/<variant>/`` with the run's file names (never
over the run's calibration).

usage: uv run python bench/bubble_selfcal.py <run folder> --plate <cal folder>/labelled_all_frames.npz
           --first F --last L [--long 10] [--variants ext ext+pp ext+pp+k1] [--out DIR] [--json out.json]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np

VARIANTS = {
    "ext": dict(free_pp=False, free_radial=(), free_decentering=False),
    "ext+pp": dict(free_pp=True, free_radial=(), free_decentering=False),
    "ext+pp+k1": dict(free_pp=True, free_radial=("k1",), free_decentering=False),
    "ext+pp+k1k2": dict(free_pp=True, free_radial=("k1", "k2"), free_decentering=False),
    "ext+pp+k1k2+p": dict(free_pp=True, free_radial=("k1", "k2"), free_decentering=True),
}


def long_track_mask(store, frames: list[int], min_len: int) -> dict:
    """{frame: bool mask over the frame's points}: the point lies on a track of ``min_len`` frames or more."""
    prv, nxt = {}, {}
    for f in frames:
        pv, nx, _ = store.read_linkage(f)
        prv[f], nxt[f] = np.asarray(pv), np.asarray(nx)
    fwd = {frames[-1]: np.ones(len(nxt[frames[-1]]), int)}
    for f in reversed(frames[:-1]):
        j = nxt[f]
        ok = (j >= 0) & (j < len(fwd[f + 1]))
        fwd[f] = np.ones(len(j), int)
        fwd[f][ok] += fwd[f + 1][j[ok]]
    bwd = {frames[0]: np.ones(len(prv[frames[0]]), int)}
    for f in frames[1:]:
        j = prv[f]
        ok = (j >= 0) & (j < len(bwd[f - 1]))
        bwd[f] = np.ones(len(j), int)
        bwd[f][ok] += bwd[f - 1][j[ok]]
    return {f: fwd[f] + bwd[f] - 1 >= min_len for f in frames}


def bubble_points(store, frames: list[int], n: int, min_len: int) -> dict:
    """Blob centres (k, n, 2) and frames of the points seen by every camera, each on a blob of its own, on long tracks."""
    on_long = long_track_mask(store, frames, min_len)
    ctr_l, fr_l = [], []
    for f in frames:
        pos, ids = store.read_correspondences(f)
        pos = np.asarray(pos, float).reshape(-1, 3)
        if not len(pos):
            continue
        ids = np.asarray(ids)[:, :n]
        ok = (ids >= 0).all(1) & np.isfinite(pos).all(1) & on_long[f]
        centre = np.full((len(pos), n, 2), np.nan)
        for c in range(n):
            t = np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"], float)
            sel = np.flatnonzero(ok)
            centre[sel, c] = t[ids[sel, c], 1:3]
            _, inv, cnt = np.unique(ids[sel, c], return_inverse=True, return_counts=True)
            ok[sel[cnt[inv] >= 2]] = False
        ctr_l.append(centre[ok])
        fr_l.append(np.full(int(ok.sum()), f))
    return dict(centre=np.concatenate(ctr_l), frame=np.concatenate(fr_l))


def triangulate(px: np.ndarray, cals: list, cpar, vpar) -> np.ndarray:
    """Least-squares 3D positions from pixels (k, n, 2); NaN = the camera did not see the point."""
    from openptv2.algorithms.constants import COORD_UNUSED
    from openptv2.loco import pixels_to_flat
    from openptv2.orientation import point_positions

    flat = np.full(px.shape, COORD_UNUSED, float)
    for c, cal in enumerate(cals):
        ok = np.isfinite(px[:, c, 0])
        if ok.any():
            flat[ok, c] = pixels_to_flat(px[ok, c], cal, cpar)
    out = np.full((len(px), 3), np.nan)
    for lo in range(0, len(px), 100_000):
        out[lo:lo + 100_000] = np.asarray(point_positions(flat[lo:lo + 100_000], cpar, cals, vpar, method="lsq")[0])
    return out


def residuals(px: np.ndarray, cals: list, cpar, vpar) -> np.ndarray:
    """|blob - projection| (k, n) of the point triangulated from all cameras."""
    from openptv2.loco import project_pixels

    pos = triangulate(px, cals, cpar, vpar)
    return np.stack([np.linalg.norm(project_pixels(pos, cal, cpar) - px[:, c], axis=1) for c, cal in enumerate(cals)], 1)


def plate_frames(path: Path, n: int, block: np.ndarray) -> dict:
    """{frame name: pixels (42, n, 2), NaN where a camera did not label the dot}."""
    z = np.load(path)
    names = sorted({k.split("_")[1] for k in z.files})
    out = {}
    for fr in names:
        px = np.full((len(block), n, 2), np.nan)
        for c in range(n):
            if f"c{c}_{fr}_ids" in z.files:
                ids = z[f"c{c}_{fr}_ids"].astype(int) - 1
                px[ids, c] = z[f"c{c}_{fr}_px"]
        out[fr] = px
    return out


def pitch(xyz: np.ndarray) -> tuple[float, float]:
    """Median neighbour distance along the plate's rows (x) and columns (y); dot id - 1 = 6 * iy + ix."""
    i = np.arange(len(xyz))
    dx = [np.linalg.norm(xyz[k + 1] - xyz[k]) for k in i[:-1] if (k % 6) < 5 and np.isfinite(xyz[[k, k + 1], 0]).all()]
    dy = [np.linalg.norm(xyz[k + 6] - xyz[k]) for k in i[:-6] if np.isfinite(xyz[[k, k + 6], 0]).all()]
    return float(np.median(dx)) if dx else np.nan, float(np.median(dy)) if dy else np.nan


def plate_report(plates: dict, ref: str, block: np.ndarray, cals: list, cpar, vpar, nominal: float) -> dict:
    from openptv2.loco import project_pixels

    px = plates[ref]
    reproj = []
    for c, cal in enumerate(cals):
        ok = np.isfinite(px[:, c, 0])
        reproj.append(float(np.median(np.linalg.norm(project_pixels(block[ok], cal, cpar) - px[ok, c], axis=1))))
    allc = np.isfinite(px[:, :, 0]).all(1)
    xyz = np.full((len(block), 3), np.nan)
    xyz[allc] = triangulate(px[allc], cals, cpar, vpar)
    rep = {"ref_reproj_px": reproj, "ref_abs_mm": float(np.nanmedian(np.linalg.norm(xyz - block, axis=1))),
           "ref_pitch_mm": pitch(xyz)}
    others, rp = [], [[] for _ in cals]
    for fr, p in plates.items():
        if fr == ref:
            continue
        allc = np.isfinite(p[:, :, 0]).all(1)
        if allc.sum() < 20:
            continue
        x = np.full((len(block), 3), np.nan)
        x[allc] = triangulate(p[allc], cals, cpar, vpar)
        q = x[allc]
        for c, cal in enumerate(cals):
            rp[c].append(np.linalg.norm(project_pixels(q, cal, cpar) - p[allc, c], axis=1))
        cen = q.mean(0)
        sv = np.linalg.svd(q - cen, full_matrices=False)
        planar = float(sv[1][2] / np.sqrt(len(q)))
        px_, py_ = pitch(x)
        others.append({"frame": fr, "depth": float(abs(cen[2])), "planar": planar,
                       "pitch_err": float(np.nanmean([abs(px_ - nominal), abs(py_ - nominal)]))})
    rep["frames"] = others
    rep["frames_reproj_px"] = [float(np.median(np.concatenate(r))) for r in rp]
    return rep


def reanchor(cals: list, ref_px: np.ndarray, block: np.ndarray, cpar, vpar) -> tuple[list, dict]:
    """Move the cameras together (one rotation and shift) so that the reference dots, triangulated with them, land on
    their known positions again. The images the cameras make do not change. The scale is left as fitted: scaling
    onto the reference dots made the plate's pitch worse at every depth (+0.3 %)."""
    import copy

    from openptv2.calibration_import import similarity_from_correspondences
    from openptv2.calibration_seed import angles_from_dm
    from openptv2.loco import project_pixels

    allc = np.isfinite(ref_px[:, :, 0]).all(1)
    src = triangulate(ref_px[allc], cals, cpar, vpar)
    rot, shift, scale = similarity_from_correspondences(src, block[allc], with_scale=False)
    out = []
    for cal in cals:
        new = copy.deepcopy(cal)
        new.set_pos(scale * rot @ np.asarray(cal.get_pos(), float) + shift)
        new.set_angles(np.asarray(angles_from_dm(rot @ np.asarray(cal.get_rotation_matrix(), float))))
        out.append(new)
    same = max(float(np.abs(project_pixels(scale * src @ rot.T + shift, n, cpar) - project_pixels(src, o, cpar)).max())
               for n, o in zip(out, cals, strict=True))
    angle = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))))
    return out, {"scale": scale, "angle_deg": angle, "shift_mm": float(np.linalg.norm(shift)), "image_change_px": same,
                 "dots_before_mm": float(np.median(np.linalg.norm(src - block[allc], axis=1)))}


def volume_change(old: np.ndarray, new: np.ndarray) -> dict:
    ok = np.isfinite(old).all(1) & np.isfinite(new).all(1)
    a = np.c_[old[ok], np.ones(int(ok.sum()))]
    coef = np.linalg.lstsq(a, new[ok], rcond=None)[0]
    st = np.sort(np.linalg.svd(coef[:3], compute_uv=False))
    return {"scale": float(np.prod(st) ** (1 / 3)), "stretches": st.tolist(),
            "shift_mm": float(np.linalg.norm(np.mean(new[ok] - old[ok], axis=0))),
            "move_p50_mm": float(np.median(np.linalg.norm(new[ok] - old[ok], axis=1)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--plate", type=Path, required=True, help="labelled_all_frames.npz of the plate calibration")
    ap.add_argument("--ref-frame", default="00000000", help="the plate frame that defines the world")
    ap.add_argument("--pitch", type=float, default=120.0, help="the plate's dot pitch (mm)")
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--yaml", default="parameters_Run1.yaml")
    ap.add_argument("--long", type=int, default=10)
    ap.add_argument("--n-fit", type=int, default=15000, help="bubble points used in the fit (odd frames)")
    ap.add_argument("--variants", nargs="+", default=["ext", "ext+pp", "ext+pp+k1"], choices=list(VARIANTS))
    ap.add_argument("--body-sigma", type=float, default=0.3, help="prior on the reference dots' positions (mm)")
    ap.add_argument("--edge-px", type=float, default=1.0)
    ap.add_argument("--nfev", type=int, default=200)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c
    from openptv2.selfcal import KnownBody, joint_self_calibrate
    from openptv2.storage import RunStore

    run = a.run.expanduser().resolve()
    plate_path = a.plate.expanduser().resolve()
    out_dir = a.out.expanduser().resolve() if a.out else None
    os.chdir(run)
    pm = ParameterManager()
    pm.from_yaml(run / a.yaml)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, _spar, vpar, _tp, _tpar, cals, _ep = py_start_proc_c(pm)
    cals = list(cals)
    n = len(cals)
    cal_cfg = pm.parameters["cal_ori"]
    ori_names = [Path(p).name for p in cal_cfg["img_ori"]][:n]
    block = np.loadtxt(run / cal_cfg["fixp_name"])[:, 1:4]

    store = RunStore(run / "res" / "run.zarr", mode="r")
    d = bubble_points(store, list(range(a.first, a.last + 1)), n, a.long)
    odd = d["frame"] % 2 == 1
    rng = np.random.default_rng(0)
    fit = rng.choice(np.flatnonzero(odd), min(a.n_fit, int(odd.sum())), replace=False)
    test = d["centre"][~odd]
    print(f"{run.name}: {len(d['frame'])} points on tracks of {a.long}+ frames seen by all {n} cameras; "
          f"fit on {len(fit)} (odd frames), test on {len(test)} (even frames)")

    plates = plate_frames(plate_path, n, block)
    ref = plates[a.ref_frame]
    keep = np.isfinite(ref[:, :, 0]).sum(1) >= 2
    body = KnownBody(block[keep], ref[keep])
    print(f"anchor: plate frame {a.ref_frame}, {int(keep.sum())} dots, seen per camera "
          f"{np.isfinite(ref[keep, :, 0]).sum(0).tolist()}; other plate frames with 20+ dots in all cameras: "
          f"{sum(np.isfinite(p[:, :, 0]).all(1).sum() >= 20 for k, p in plates.items() if k != a.ref_frame)}")

    def summary(name: str, cs: list, extra: dict) -> dict:
        r = residuals(test, cs, cpar, vpar)
        pr = plate_report(plates, a.ref_frame, block, cs, cpar, vpar, a.pitch)
        row = {"bubbles_p50": np.median(r, 0).tolist(), "bubbles_p90": np.percentile(r, 90, 0).tolist(), **pr, **extra}
        fr = pr["frames"]
        bins = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 1e9)]
        print(f"\n{name}")
        print("  bubbles (held out) p50 px " + " ".join(f"{v:5.2f}" for v in row["bubbles_p50"])
              + " | p90 " + " ".join(f"{v:5.2f}" for v in row["bubbles_p90"]))
        print("  plate ref: reprojection px " + " ".join(f"{v:5.2f}" for v in pr["ref_reproj_px"])
              + f" | dots from known {pr['ref_abs_mm']:.2f} mm | pitch x {pr['ref_pitch_mm'][0]:.2f} "
              f"y {pr['ref_pitch_mm'][1]:.2f} mm")
        print("  plate, other frames: camera vs triangulated dots, p50 px "
              + " ".join(f"{v:5.2f}" for v in pr["frames_reproj_px"]))
        for lo, hi in bins:
            sel = [f for f in fr if lo <= f["depth"] < hi]
            if sel:
                print(f"  plate {lo:4.0f}-{min(hi, 9999):4.0f} mm from ref ({len(sel):2d} frames): planarity p50 "
                      f"{np.median([f['planar'] for f in sel]):6.2f} mm, pitch error p50 "
                      f"{np.median([f['pitch_err'] for f in sel]):6.2f} mm")
        if "volume" in extra:
            v = extra["volume"]
            print(f"  volume: scale {v['scale']:.5f}, stretches " + " ".join(f"{s:.5f}" for s in v["stretches"])
                  + f", mean shift {v['shift_mm']:.2f} mm, point move p50 {v['move_p50_mm']:.2f} mm")
        if "seconds" in extra:
            print(f"  fit rms {extra['rms_before']:.3f} -> {extra['rms_after']:.3f} px, known dots after "
                  f"{extra['body_rms_mm']:.2f} mm, {extra['seconds']:.0f} s")
        return row

    report = {"run": run.name, "points": len(d["frame"]), "fit": len(fit), "test": len(test),
              "old": summary("cameras of the run", cals, {})}
    x_old = triangulate(test, cals, cpar, vpar)
    x0 = triangulate(d["centre"][fit], cals, cpar, vpar)
    for name in a.variants:
        t0 = time.time()
        res = joint_self_calibrate(d["centre"][fit], x0, cals, cpar, hold_cam=-1, body=body, vpar=vpar,
                                   body_sigma_mm=a.body_sigma, edge_px=a.edge_px, ext_sigma_scale=3.0,
                                   max_nfev=a.nfev, **VARIANTS[name])
        new_cals, anchor = reanchor(res.cals, ref, block, cpar, vpar)
        print(f"\n{name}: re-anchored on the reference dots (from {anchor['dots_before_mm']:.2f} mm): scale "
              f"{anchor['scale']:.5f}, rotation {anchor['angle_deg']:.4f} deg, shift {anchor['shift_mm']:.2f} mm "
              f"(images unchanged to {anchor['image_change_px']:.1e} px)")
        extra = {"volume": volume_change(x_old, triangulate(test, new_cals, cpar, vpar)), "reanchor": anchor,
                 "rms_before": res.rms_before_px, "rms_after": res.rms_after_px,
                 "body_rms_mm": float(res.body_rms_mm_after or np.nan), "seconds": time.time() - t0,
                 "change": {str(k): v for k, v in res.change.items()}}
        report[name] = summary(name, new_cals, extra)
        if out_dir:
            vdir = out_dir / name
            vdir.mkdir(parents=True, exist_ok=True)
            for cal, ori in zip(new_cals, ori_names, strict=True):
                cal.write(str(vdir / ori), str(vdir / ori.replace(".ori", ".addpar")))
            shutil.copy(run / cal_cfg["fixp_name"], vdir / Path(cal_cfg["fixp_name"]).name)
    if a.json:
        a.json.write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
