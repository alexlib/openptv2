"""Self-calibration of both rigs together: all eight cameras, with the bubbles both rigs see as shared points.

Fitting each rig alone (``bubble_selfcal.py``) makes each rig agree with itself, but the two rigs' copies of a bubble
still differ by a smooth bend of a few mm: inside one rig that bend costs nothing, so the fit cannot see it. Here a
bubble seen by all four cameras of both rigs is ONE point with eight observations, which removes that freedom.

  start     each rig's cameras from ``--cal-a`` / ``--cal-b`` (the run's own when omitted); rig B is moved into rig A's
            world with the rig-joining map (``--join``, JSON of ``rig_join.py``; the images do not change)
  data      per rig, points seen by all four cameras on tracks of ``--long``+ frames; a point of A and one of B closer
            than ``--tight`` mm in the same frame (mutual nearest) become one shared point. Odd frames are fitted,
            even frames only tested
  anchor    rig A's plate reference frame (its dots at their known positions); afterwards all eight cameras are moved
            together so these dots land on their known positions again. Rig B's plates are NOT in the fit: they check it
  scale     bubbles carry no scale, and with ``--free-cc`` the fitted focal lengths can shrink or grow the whole scene
            (0.37 % on the two-rig setup). ``--rescale-pitch`` measures the dot pitch of rig A's reference plate with
            the fitted cameras and scales all eight camera positions about the origin so it equals ``--pitch``
            (pixels and residuals do not change), before the re-anchoring
  report    for the start and the fit: per camera, the held-out residual of each rig's own points (p50 / p90 px); the
            distance between the two rigs' copies of a held-out shared bubble (p50 / p90 mm) and how much of it a
            smooth field explains; each rig's plates (planarity, pitch error, reprojection)

With ``--out-a`` / ``--out-b`` the fitted cameras are written with the runs' file names; rig B's are in rig A's world,
so joining the rigs then needs no map.

usage: uv run python bench/two_rig_selfcal.py <run A> <run B> --plate-a NPZ --plate-b NPZ --join JSON
           --first F --last L [--cal-a DIR] [--cal-b DIR] [--out-a DIR] [--out-b DIR] [--json out.json]
           [--free-cc --rescale-pitch]

Each run folder holds ``parameters_Run1.yaml`` and ``res/run.zarr`` (``bench/rematch_targets.py`` makes one).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bubble_residuals import poly  # noqa: E402
from bubble_selfcal import (  # noqa: E402
    bubble_points,
    pitch,
    plate_frames,
    plate_report,
    triangulate,
)


def load_rig(run: Path, cal_dir: Path | None):
    from openptv2.algorithms.calibration import Calibration
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c

    pm = ParameterManager()
    with contextlib.redirect_stdout(io.StringIO()):
        pm.from_yaml(run / "parameters_Run1.yaml")
        cpar, _s, vpar, _t, _tp, cals, _e = py_start_proc_c(pm)
    cfg = pm.parameters["cal_ori"]
    names = [Path(p).name for p in cfg["img_ori"]][: pm.num_cams]
    if cal_dir is not None:
        cals = []
        for nm in names:
            c = Calibration()
            c.from_file(str(cal_dir / nm), str(cal_dir / nm.replace(".ori", ".addpar")))
            cals.append(c)
    block_file = run / cfg["fixp_name"]
    return {"cpar": cpar, "vpar": vpar, "cals": list(cals), "names": names, "block_file": block_file,
            "block": np.loadtxt(block_file)[:, 1:4]}


def move_cameras(cals: list, rot: np.ndarray, shift: np.ndarray) -> list:
    """The same cameras in a world turned by ``rot`` and shifted by ``shift`` (images unchanged)."""
    from openptv2.calibration_seed import angles_from_dm

    out = []
    for cal in cals:
        new = copy.deepcopy(cal)
        new.set_pos(rot @ np.asarray(cal.get_pos(), float) + shift)
        new.set_angles(np.asarray(angles_from_dm(rot @ np.asarray(cal.get_rotation_matrix(), float))))
        out.append(new)
    return out


def shared_points(pa: dict, pb: dict, tight: float) -> list:
    """Per frame, (index in A, index in B) of mutual nearest points closer than ``tight`` mm."""
    out = []
    for xa, xb in zip(pa["pos"], pb["pos"], strict=True):
        if not len(xa) or not len(xb):
            out.append((np.zeros(0, int), np.zeros(0, int)))
            continue
        d, j = cKDTree(xb).query(xa, distance_upper_bound=tight)
        ok = np.flatnonzero(np.isfinite(d))
        back = cKDTree(xa).query(xb[j[ok]])[1]
        keep = back == ok
        out.append((ok[keep], j[ok][keep]))
    return out


def split_frames(d: dict, frames: list[int]) -> dict:
    """Points of a rig grouped per frame: centres (k, 4, 2)."""
    return {"centre": [d["centre"][d["frame"] == f] for f in frames]}


def assemble(ca: list, cb: list, pairs: list, frames: list[int], keep_frame) -> tuple[np.ndarray, np.ndarray]:
    """Observations (N, 8, 2) and a kind per point (0 rig A only, 1 rig B only, 2 shared) for the selected frames."""
    obs, kind = [], []
    for k, f in enumerate(frames):
        if not keep_frame(f):
            continue
        ia, ib = pairs[k]
        a, b = ca[k], cb[k]
        only_a = np.setdiff1d(np.arange(len(a)), ia)
        only_b = np.setdiff1d(np.arange(len(b)), ib)
        o = np.full((len(only_a) + len(only_b) + len(ia), 8, 2), np.nan)
        o[: len(only_a), :4] = a[only_a]
        o[len(only_a): len(only_a) + len(only_b), 4:] = b[only_b]
        o[len(only_a) + len(only_b):, :4] = a[ia]
        o[len(only_a) + len(only_b):, 4:] = b[ib]
        obs.append(o)
        kind.append(np.r_[np.zeros(len(only_a), int), np.ones(len(only_b), int), np.full(len(ia), 2)])
    return np.concatenate(obs), np.concatenate(kind)


def evaluate(name: str, cals8: list, cpar, vpar, test_obs: np.ndarray, test_kind: np.ndarray, rigs: dict,
             plates: dict, pitch: float) -> dict:
    from openptv2.loco import project_pixels

    row: dict = {}
    for r, sl in (("A", slice(0, 4)), ("B", slice(4, 8))):
        sel = test_kind != (1 if r == "A" else 0)
        px = test_obs[sel][:, sl]
        cs = cals8[sl]
        pos = triangulate(px, cs, cpar, vpar)
        res = np.stack([np.linalg.norm(project_pixels(pos, c, cpar) - px[:, i], axis=1) for i, c in enumerate(cs)], 1)
        row[f"bubbles_{r}"] = {"p50": np.median(res, 0).tolist(), "p90": np.percentile(res, 90, 0).tolist()}
        pr = plate_report(plates[r], "00000000", rigs[r]["block"], cs, cpar, vpar, pitch)
        bins = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 1e9)]
        row[f"plates_{r}"] = {
            "frames_reproj_px": pr["frames_reproj_px"], "ref_pitch_mm": pr["ref_pitch_mm"],
            "planar_p50": [float(np.median([f["planar"] for f in pr["frames"] if lo <= f["depth"] < hi] or [np.nan]))
                           for lo, hi in bins],
            "pitch_err_p50": [float(np.median([f["pitch_err"] for f in pr["frames"] if lo <= f["depth"] < hi]
                                              or [np.nan])) for lo, hi in bins],
        }
    sh = test_kind == 2
    xa = triangulate(test_obs[sh][:, :4], cals8[:4], cpar, vpar)
    xb = triangulate(test_obs[sh][:, 4:], cals8[4:], cpar, vpar)
    d = xb - xa
    dist = np.linalg.norm(d, axis=1)
    pn = (xa - xa.mean(0)) / xa.std(0)
    half = np.arange(len(d)) % 2 == 0
    coef = np.linalg.lstsq(poly(pn, 2)[half], d[half], rcond=None)[0]
    left = d[~half] - poly(pn, 2)[~half] @ coef
    row["join"] = {"n": int(sh.sum()), "dist_p50": float(np.median(dist)), "dist_p90": float(np.percentile(dist, 90)),
                   "mean_mm": d.mean(0).tolist(), "left_after_field_p50": float(np.median(np.linalg.norm(left, axis=1)))}
    print(f"\n{name}")
    for r in ("A", "B"):
        b, p = row[f"bubbles_{r}"], row[f"plates_{r}"]
        print(f"  rig {r} bubbles p50 px " + " ".join(f"{v:5.2f}" for v in b["p50"]) + " | p90 "
              + " ".join(f"{v:5.2f}" for v in b["p90"]))
        print(f"  rig {r} plates: reprojection p50 px " + " ".join(f"{v:5.2f}" for v in p["frames_reproj_px"])
              + f" | ref pitch {p['ref_pitch_mm'][0]:.2f} {p['ref_pitch_mm'][1]:.2f} | planarity by depth "
              + " ".join(f"{v:4.2f}" for v in p["planar_p50"]) + " | pitch error by depth "
              + " ".join(f"{v:4.2f}" for v in p["pitch_err_p50"]))
    j = row["join"]
    print(f"  shared bubbles ({j['n']}): rigs' copies {j['dist_p50']:.2f} / {j['dist_p90']:.2f} mm apart (p50/p90), "
          f"mean {np.round(j['mean_mm'], 2).tolist()}, left after a smooth field {j['left_after_field_p50']:.2f} mm")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--plate-a", type=Path, required=True)
    ap.add_argument("--plate-b", type=Path, required=True)
    ap.add_argument("--join", type=Path, required=True, help="rig_join.py JSON for the starting cameras")
    ap.add_argument("--cal-a", type=Path)
    ap.add_argument("--cal-b", type=Path)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--long", type=int, default=10)
    ap.add_argument("--tight", type=float, default=10.0)
    ap.add_argument("--n-shared", type=int, default=10000)
    ap.add_argument("--n-single", type=int, default=5000, help="points of one rig only, per rig")
    ap.add_argument("--body-sigma", type=float, default=0.3)
    ap.add_argument("--pitch", type=float, default=120.0)
    ap.add_argument("--nfev", type=int, default=200)
    ap.add_argument("--free-cc", action="store_true", help="fit each camera's focal length too")
    ap.add_argument("--rescale-pitch", action="store_true",
                    help="after the fit, scale the scene so rig A's reference plate has the pitch --pitch")
    ap.add_argument("--edge-px", type=float, default=1.0, help="prior on the lens terms: px at the sensor corner")
    ap.add_argument("--ext-sigma-scale", type=float, default=3.0, help="prior on the camera moves (larger = freer)")
    ap.add_argument("--out-a", type=Path)
    ap.add_argument("--out-b", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.selfcal import KnownBody, joint_self_calibrate
    from openptv2.storage import RunStore

    rigs = {"A": load_rig(a.run_a.expanduser().resolve(), a.cal_a and a.cal_a.expanduser().resolve()),
            "B": load_rig(a.run_b.expanduser().resolve(), a.cal_b and a.cal_b.expanduser().resolve())}
    cpar, vpar = copy.copy(rigs["A"]["cpar"]), rigs["A"]["vpar"]
    cpar.num_cams = 8
    jm = json.loads(a.join.read_text())["free"]
    rot, shift = np.asarray(jm["matrix"], float), np.asarray(jm["shift_mm"], float)
    cals8 = rigs["A"]["cals"] + move_cameras(rigs["B"]["cals"], rot, shift)

    frames = list(range(a.first, a.last + 1))
    data = {}
    for r, run in (("A", a.run_a), ("B", a.run_b)):
        store = RunStore(run.expanduser().resolve() / "res" / "run.zarr", mode="r")
        data[r] = split_frames(bubble_points(store, frames, 4, a.long), frames)
    sl = {"A": slice(0, 4), "B": slice(4, 8)}
    for r in ("A", "B"):
        data[r]["pos"] = [triangulate(c, cals8[sl[r]], cpar, vpar) if len(c) else np.zeros((0, 3))
                          for c in data[r]["centre"]]
    pairs = shared_points(data["A"], data["B"], a.tight)
    fit_obs, fit_kind = assemble(data["A"]["centre"], data["B"]["centre"], pairs, frames, lambda f: f % 2 == 1)
    test_obs, test_kind = assemble(data["A"]["centre"], data["B"]["centre"], pairs, frames, lambda f: f % 2 == 0)
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.flatnonzero(fit_kind == k), min(n, int((fit_kind == k).sum())), replace=False)
                           for k, n in ((2, a.n_shared), (0, a.n_single), (1, a.n_single))])
    print(f"points on tracks of {a.long}+ frames: rig A {sum(map(len, data['A']['centre']))}, rig B "
          f"{sum(map(len, data['B']['centre']))}; shared (mutual, < {a.tight} mm) {int(sum(len(p[0]) for p in pairs))}; "
          f"fit on {len(pick)} (odd frames: {int((fit_kind[pick] == 2).sum())} shared), test on {len(test_obs)}")

    plates = {"A": plate_frames(a.plate_a.expanduser(), 4, rigs["A"]["block"]),
              "B": plate_frames(a.plate_b.expanduser(), 4, rigs["B"]["block"])}
    ref_a = plates["A"]["00000000"]
    keep = np.isfinite(ref_a[:, :, 0]).sum(1) >= 2
    body_obs = np.full((int(keep.sum()), 8, 2), np.nan)
    body_obs[:, :4] = ref_a[keep]
    body = KnownBody(rigs["A"]["block"][keep], body_obs)

    report = {"start": evaluate("start: each rig fitted alone, rig B moved by the rigid join", cals8, cpar, vpar,
                                test_obs, test_kind, rigs, plates, a.pitch)}
    t0 = time.time()
    x0 = triangulate(fit_obs[pick], cals8, cpar, vpar)
    res = joint_self_calibrate(fit_obs[pick], x0, cals8, cpar, hold_cam=-1, body=body, vpar=vpar,
                               body_sigma_mm=a.body_sigma, edge_px=a.edge_px, ext_sigma_scale=a.ext_sigma_scale, max_nfev=a.nfev,
                               free_pp=True, free_cc=a.free_cc, free_radial=("k1", "k2"), free_decentering=True)
    if a.free_cc:
        print("focal length (mm) " + " ".join(f"{o.int_par.cc:.4f}->{n.int_par.cc:.4f}"
                                              for o, n in zip(cals8, res.cals, strict=True)))
    fitted = res.cals
    if a.rescale_pitch:
        s = a.pitch / ref_pitch(fitted[:4], ref_a, rigs["A"]["cpar"], vpar)
        fitted = scale_cameras(fitted, s)
        print(f"scene scaled by {s:.5f} (rig A reference plate pitch -> {a.pitch} mm)")
    new8 = reanchor_all(fitted, ref_a, rigs["A"]["block"], rigs["A"]["cpar"], vpar)
    print(f"\nfit: rms {res.rms_before_px:.3f} -> {res.rms_after_px:.3f} px, {time.time() - t0:.0f} s; "
          f"re-anchored on rig A's reference dots")
    report["fit"] = evaluate("all eight cameras fitted together", new8, cpar, vpar, test_obs, test_kind, rigs,
                             plates, a.pitch)
    for r, out in (("A", a.out_a), ("B", a.out_b)):
        if out:
            out = out.expanduser().resolve()
            out.mkdir(parents=True, exist_ok=True)
            for cal, nm in zip(new8[sl[r]], rigs[r]["names"], strict=True):
                cal.write(str(out / nm), str(out / nm.replace(".ori", ".addpar")))
            shutil.copy(rigs[r]["block_file"], out / rigs[r]["block_file"].name)
    if a.json:
        a.json.write_text(json.dumps(report, indent=1, default=float))


def ref_pitch(cals4: list, ref_a: np.ndarray, cpar, vpar) -> float:
    """Mean dot pitch [mm] (rows and columns) of rig A's reference plate, triangulated with ``cals4``."""
    allc = np.isfinite(ref_a[:, :, 0]).all(1)
    xyz = np.full((len(ref_a), 3), np.nan)
    xyz[allc] = triangulate(ref_a[allc], cals4, cpar, vpar)
    return float(np.mean(pitch(xyz)))


def scale_cameras(cals: list, s: float) -> list:
    """The same cameras in a world scaled by ``s`` about the origin: positions (and the glass vector) times ``s``,
    angles and lens unchanged, so every pixel stays where it was and the scene is ``s`` times larger. Exact in air
    (all refractive indices 1); through glass the glass thickness is not scaled."""
    out = []
    for cal in cals:
        new = copy.deepcopy(cal)
        new.set_pos(np.asarray(cal.get_pos(), float) * s)
        new.set_glass_vec(np.array([cal.glass_par.vec_x, cal.glass_par.vec_y, cal.glass_par.vec_z], float) * s)
        out.append(new)
    return out


def reanchor_all(cals8: list, ref_a: np.ndarray, block: np.ndarray, cpar, vpar) -> list:
    """Move all eight cameras together (one rotation and shift) so rig A's reference dots land on their known
    positions."""
    from openptv2.calibration_import import similarity_from_correspondences

    allc = np.isfinite(ref_a[:, :, 0]).all(1)
    src = triangulate(ref_a[allc], cals8[:4], cpar, vpar)
    rot, shift, _s = similarity_from_correspondences(src, block[allc], with_scale=False)
    return move_cameras(cals8, rot, shift)


if __name__ == "__main__":
    main()
