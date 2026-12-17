"""Phase 0 of docs/plans/archive/2026-12-12-soap-bubble-detector.md: does joining close blobs into one target help?

For one parameters YAML (background on, the relaxed targ_rec limits), the whole pipeline (detection, matching,
tracking) runs once per variant over first..last, each in its own folder under ``--root``:
  standard            the standard detector: every blob is a target (soap_bubble with group_radius 0)
  <centre>_r<R>       soap_bubble, blobs closer than R px joined, the spot placed by <centre>
                      (midpoint, weighted, brightest, box)
Reported per variant:
  targets / cam       targets per camera per frame
  3D / frame          matched points per frame;  all cams: share of them seen by every camera
  miss p50 / p90      how far the cameras' rays pass each other at a point seen by every camera (mm, rcm)
  long tracks         tracks of 10+ frames; pts on long / frame: their points per frame
  jitter              a long track's median |change of step| / its median step (lower is smoother)
  motionless          long tracks whose median step is under 10 % of the typical step (static spots)
  run s               wall time of the run (rough when runs share the machine, --jobs > 1)

usage: uv run python bench/bubble_join.py <parameters.yaml> --root DIR --first F --last L
           [--radii 3 5 7] [--centres midpoint weighted brightest box] [--link cal=PATH --link background=PATH]
           [--root-link images_cam1=PATH ...] [--jobs 2] [--analyse-only] [--json out.json]
Folders named by --link are symlinked into every run folder, those named by --root-link into --root itself (for
image paths like ../images/...): the YAML's relative paths must find them. Link a ready median background, or the
first run builds it and the others wait.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

LONG = 10


def variants(radii: list[float], centres: list[str]) -> dict[str, dict]:
    out = {"standard": {"group_radius": 0.0, "centre": "weighted"}}
    for c in centres:
        for r in radii:
            out[f"{c}_r{r:g}"] = {"group_radius": float(r), "centre": c}
    return out


def prepare(src: Path, root: Path, name: str, opts: dict, first: int, last: int, links: dict[str, Path]) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    p = yaml.safe_load(src.read_text())
    p["sequence"]["first"], p["sequence"]["last"] = first, last
    p.setdefault("plugins", {})["selected_detection"] = "soap_bubble"
    p["soap_bubble"] = opts
    (d / "parameters_Run1.yaml").write_text(yaml.safe_dump(p, sort_keys=False))
    for link, target in links.items():
        if not (d / link).exists():
            os.symlink(target, d / link)
    return d


def run(d: Path, first: int, last: int) -> float:
    shutil.rmtree(d / "res", ignore_errors=True)
    batch = shutil.which("openptv2-batch") or str(Path(sys.executable).with_name("openptv2-batch"))
    t0 = time.time()
    with open(d / "run.log", "w") as log:
        done = subprocess.run([batch, str(d / "parameters_Run1.yaml"), str(first), str(last), "--mode", "both"],
                              stdout=log, stderr=subprocess.STDOUT, cwd=d)
    seconds = time.time() - t0
    (d / "run_seconds.txt").write_text(f"{seconds:.0f}\n")
    if done.returncode:
        raise RuntimeError(f"{d.name}: openptv2-batch exit {done.returncode}, see {d / 'run.log'}")
    return seconds


def tracks(store, frames: list[int]) -> list[np.ndarray]:
    nxt, pos = {}, {}
    for f in frames:
        _, nx, p = store.read_linkage(f)
        nxt[f], pos[f] = np.asarray(nx), np.asarray(p, float).reshape(-1, 3)
    has_prev = {f: np.zeros(len(pos[f]), bool) for f in frames}
    for f in frames[:-1]:
        j = nxt[f][nxt[f] >= 0]
        has_prev[f + 1][j[j < len(pos[f + 1])]] = True
    out = []
    for f in frames:
        for i in np.flatnonzero(~has_prev[f]):
            pts, g, k = [pos[f][i]], f, int(i)
            while g + 1 in nxt and 0 <= int(nxt[g][k]) < len(pos[g + 1]):
                k, g = int(nxt[g][k]), g + 1
                pts.append(pos[g][k])
            out.append(np.array(pts))
    return out


def analyse(d: Path, first: int, last: int, num_cams: int) -> dict:
    from openptv2.storage import RunStore

    store = RunStore(d / "res" / "run.zarr", mode="r")
    frames = list(range(first, last + 1))
    targets = np.mean([[len(store.read_targets(c, f)) for c in range(num_cams)] for f in frames])
    n3d, full, miss = [], 0, []
    for f in frames:
        pos, cam_ids = store.read_correspondences(f)
        n3d.append(len(pos))
        every = np.all(np.asarray(cam_ids) >= 0, axis=1) if len(pos) else np.zeros(0, bool)
        full += int(every.sum())
        rcm = store.read_rcm(f)
        if rcm is not None and len(rcm) == len(every):
            miss.append(rcm[every])
    miss = np.concatenate(miss) if miss else np.zeros(0)
    tr = [t for t in tracks(store, frames) if len(t) >= LONG]
    steps = [np.median(np.linalg.norm(np.diff(t, axis=0), axis=1)) for t in tr]
    jerk = [np.median(np.linalg.norm(np.diff(t, 2, axis=0), axis=1)) for t in tr]
    typical = float(np.median(steps)) if steps else float("nan")
    secs = d / "run_seconds.txt"
    return {
        "targets_per_cam": float(targets), "points_per_frame": float(np.mean(n3d)),
        "all_cams_share": full / max(1, sum(n3d)),
        "miss_p50_mm": float(np.median(miss)) if len(miss) else float("nan"),
        "miss_p90_mm": float(np.percentile(miss, 90)) if len(miss) else float("nan"),
        "long_tracks": len(tr), "points_on_long_per_frame": sum(len(t) for t in tr) / len(frames),
        "jitter": float(np.median(np.array(jerk) / np.array(steps))) if tr else float("nan"),
        "motionless": int(sum(s < 0.1 * typical for s in steps)),
        "run_s": float(secs.read_text()) if secs.exists() else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml", type=Path)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--radii", type=float, nargs="*", default=[3, 5, 7], help="join radii (none: the standard detector only)")
    ap.add_argument("--centres", nargs="+", default=["midpoint", "weighted", "brightest", "box"])
    ap.add_argument("--link", action="append", default=[], help="name=path, symlinked into every run folder")
    ap.add_argument("--root-link", action="append", default=[], help="name=path, symlinked into --root")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    links = {k: Path(v).expanduser().resolve() for k, v in (s.split("=", 1) for s in a.link)}
    a.root.mkdir(parents=True, exist_ok=True)
    for k, v in (s.split("=", 1) for s in a.root_link):
        if not (a.root / k).exists():
            os.symlink(Path(v).expanduser().resolve(), a.root / k)
    num_cams = int(yaml.safe_load(a.yaml.read_text())["num_cams"])
    todo = {n: prepare(a.yaml, a.root, n, o, a.first, a.last, links) for n, o in variants(a.radii, a.centres).items()}
    if not a.analyse_only:
        first_name, *rest = todo  # the first run alone: it builds a missing background the others then share
        print(f"{first_name}: {run(todo[first_name], a.first, a.last):.0f} s", flush=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            for name, secs in zip(rest, pool.map(lambda n: run(todo[n], a.first, a.last), rest)):
                print(f"{name}: {secs:.0f} s", flush=True)
    rows = {n: analyse(d, a.first, a.last, num_cams) for n, d in todo.items()}
    head = (f"{'variant':16s} {'targets/cam':>11s} {'3D/frame':>8s} {'all cams':>8s} {'miss p50':>8s} {'p90':>6s} "
            f"{'long tr':>7s} {'pts on long/fr':>14s} {'jitter':>6s} {'motionless':>10s} {'run s':>6s}")
    print(f"\n{a.yaml.name}, frames {a.first}-{a.last}\n{head}")
    for n, r in rows.items():
        print(f"{n:16s} {r['targets_per_cam']:11.0f} {r['points_per_frame']:8.0f} {r['all_cams_share']:8.2f} "
              f"{r['miss_p50_mm']:8.3f} {r['miss_p90_mm']:6.3f} {r['long_tracks']:7d} "
              f"{r['points_on_long_per_frame']:14.0f} {r['jitter']:6.3f} {r['motionless']:10d} {r['run_s']:6.0f}")
    if a.json:
        a.json.write_text(json.dumps({"yaml": a.yaml.name, "first": a.first, "last": a.last, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
