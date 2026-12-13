"""How does one rig's world sit in the other's?  Measured from bubbles both rigs see in the same frame.

Two rigs of the two-rig setup are calibrated in their own worlds (the front and the back face of the plate). Both see
the bubbles in the middle of the volume, in the same frame (rig B fires 3 ms after rig A, a bubble moves well under
1 mm in that time). This script takes the points seen by all four cameras of each rig, on tracks of ``--long`` frames
or more, and finds the map ``p_A = R p_B + t``:

  1. ``flowtracks.merge.estimate_rigid_map``, as the merge does today: R is one of two candidates (no turn, or 180
     degrees about the vertical), t from the densest bin of the pair differences, refined by the median;
  2. then R is set free as well: a rotation and shift fitted to the close pairs (closer than ``--tight`` mm after
     the current map), three rounds.

Reported for both: the close pairs, their spread (median absolute deviation per axis) and the distance between the
two rigs' copies of a bubble (p50 / p90, mm). Run it once with each calibration to compare them.

usage: uv run python bench/rig_join.py <run folder rig A> <run folder rig B> --first F --last L [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROTATIONS = [("yaw 0 deg", np.diag([1.0, 1.0, 1.0])), ("yaw 180 deg", np.diag([-1.0, 1.0, -1.0]))]


def four_camera_points(run: Path, frames: list[int], min_len: int, store_name: str = "run.zarr") -> dict[int, np.ndarray]:
    """{frame: (k, 3) mm}: points seen by every camera, on tracks of ``min_len``+ frames."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bubble_selfcal import long_track_mask

    from openptv2.storage import RunStore

    store = RunStore(run / "res" / store_name, mode="r")
    on_long = long_track_mask(store, frames, min_len) if min_len > 1 else None
    out = {}
    for f in frames:
        pos, ids = store.read_correspondences(f)
        pos = np.asarray(pos, float).reshape(-1, 3)
        ok = (np.asarray(ids) >= 0).all(1) & np.isfinite(pos).all(1) if len(pos) else np.zeros(0, bool)
        if on_long is not None and len(pos):
            ok &= on_long[f]
        out[f] = pos[ok]
    return out


def close_pairs(pairs: list, rot: np.ndarray, t: np.ndarray, tight: float) -> tuple[np.ndarray, np.ndarray]:
    """The (A, B) points closer than ``tight`` mm once B is mapped into A."""
    a_l, b_l = [], []
    for pa, pb in pairs:
        if not len(pa) or not len(pb):
            continue
        dist, j = cKDTree(pb @ rot.T + t).query(pa, distance_upper_bound=tight)
        ok = np.isfinite(dist)
        a_l.append(pa[ok])
        b_l.append(pb[j[ok]])
    return np.vstack(a_l), np.vstack(b_l)


def summary(a: np.ndarray, b: np.ndarray, rot: np.ndarray, t: np.ndarray) -> dict:
    d = b @ rot.T + t - a
    dist = np.linalg.norm(d, axis=1)
    return {"matrix": rot.tolist(), "shift_mm": t.tolist(), "n_pairs": len(a),
            "spread_mm": np.median(np.abs(d - np.median(d, 0)), 0).tolist(),
            "dist_p50_mm": float(np.median(dist)), "dist_p90_mm": float(np.percentile(dist, 90))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--long", type=int, default=10)
    ap.add_argument("--tight", type=float, default=8.0)
    ap.add_argument("--store", default="run.zarr", help="run store name inside each run folder's res/")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    from flowtracks.merge import estimate_rigid_map

    from openptv2.calibration_import import similarity_from_correspondences

    frames = list(range(a.first, a.last + 1))
    pa = four_camera_points(a.run_a.expanduser().resolve(), frames, a.long, a.store)
    pb = four_camera_points(a.run_b.expanduser().resolve(), frames, a.long, a.store)
    pairs = [(pa[f], pb[f]) for f in frames]
    print(f"points on tracks of {a.long}+ frames seen by all cameras: A {sum(map(len, pa.values()))}, "
          f"B {sum(map(len, pb.values()))}, frames {a.first}-{a.last}")
    est = estimate_rigid_map(pairs, ROTATIONS, tight=a.tight, log=None)
    rot0, t0 = np.asarray(est["matrix"], float), -np.asarray(est["offset"], float)
    fixed = summary(*close_pairs(pairs, rot0, t0, a.tight), rot0, t0)
    fixed["label"] = est["label"]
    rot, t = rot0, t0
    for _ in range(3):
        xa, xb = close_pairs(pairs, rot, t, a.tight)
        rot, t, _s = similarity_from_correspondences(xb, xa)
    free = summary(*close_pairs(pairs, rot, t, a.tight), rot, t)
    free["turn_from_candidate_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(rot @ rot0.T) - 1) / 2, -1, 1))))
    for name, r in (("turn fixed (" + est["label"] + ")", fixed), ("turn free", free)):
        print(f"{name:22s} pairs {r['n_pairs']:6d}  shift " + " ".join(f"{v:7.2f}" for v in r["shift_mm"])
              + "  spread " + " ".join(f"{v:5.2f}" for v in r["spread_mm"])
              + f"  distance p50 {r['dist_p50_mm']:5.2f} p90 {r['dist_p90_mm']:5.2f} mm")
    print(f"free turn differs from the candidate by {free['turn_from_candidate_deg']:.3f} deg")
    if a.json:
        a.json.write_text(json.dumps({"fixed": fixed, "free": free, "first": a.first, "last": a.last,
                                      "long": a.long, "convention": "p_A = matrix @ p_B + shift_mm (mm)"}, indent=1))


if __name__ == "__main__":
    main()
