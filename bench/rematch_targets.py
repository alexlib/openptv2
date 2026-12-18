"""Make a self-calibration input run: re-match stored detections with other settings, then track.

No image is read. The detections (targets) of FIRST..LAST are copied from SOURCE_STORE, matched again with the
cameras and the ``criteria:`` of YAML, optionally with other observed-volume limits, and tracked with the YAML's
``track:`` settings (``two_phase``). The result is a run folder that ``bench/two_rig_selfcal.py`` and
``bench/bubble_selfcal.py`` read:

  OUT/parameters_Run1.yaml   copy of YAML; only the limits given on the command line and ``output.store`` changed
  OUT/<dir>                  links to the folders of YAML's folder that it names (cameras, calibration block,
                             background), so the copy reads the same files
  OUT/res/run.zarr           the re-matched and tracked frames

Used on the two-rig setup to fit the cameras over the whole chamber depth: the earlier runs had ``X_lay`` and
``Zmin_lay``/``Zmax_lay`` at +-1500 mm, so the far half of each rig's view was never matched. The rigs face each
other along z (cameras at |z| ~ 3000 mm), so the limits are one-sided:

    uv run python bench/rematch_targets.py RIG_1-4/parameters_stage2.yaml RIG_1-4/res/run.zarr RIG_1-4/selfcal_fullz \\
        --first 1901 --last 2100 --x-lay 3700 --zmin -3600 --zmax 2000
    uv run python bench/rematch_targets.py RIG_5-8/parameters_stage2.yaml RIG_5-8/res/run.zarr RIG_5-8/selfcal_fullz \\
        --first 1901 --last 2100 --x-lay 3700 --zmin -2000 --zmax 3600
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml


def linked_dirs(params: dict) -> set[str]:
    """Top-level folders (relative to the YAML) that the YAML's camera, block and background entries live in."""
    cfg = params.get("cal_ori", {})
    paths = list(cfg.get("img_ori", [])) + [cfg.get("fixp_name", "")]
    dirs = {Path(p).parts[0] for p in paths if p and len(Path(p).parts) > 1 and not Path(p).is_absolute()}
    return dirs | {"background"}


def main() -> None:
    from openptv2.plugins.two_phase_tracking import track_store
    from openptv2.recorrespond import correspond_frame, load_parameters
    from openptv2.storage.run_store import RunStore

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("yaml", type=Path)
    ap.add_argument("source_store", type=Path, help="store that holds the detections (targets) of the frames")
    ap.add_argument("out", type=Path, help="new run folder (must not hold res/run.zarr yet)")
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--x-lay", type=float, help="criteria.X_lay = [-X, X] [mm]")
    ap.add_argument("--zmin", type=float, help="criteria.Zmin_lay = [Z, Z] [mm]")
    ap.add_argument("--zmax", type=float, help="criteria.Zmax_lay = [Z, Z] [mm]")
    a = ap.parse_args()

    src_yaml = a.yaml.expanduser().resolve()
    out = a.out.expanduser().resolve()
    if (out / "res" / "run.zarr").exists():
        raise SystemExit(f"{out}/res/run.zarr exists: not overwriting")
    out.mkdir(parents=True, exist_ok=True)
    d = yaml.safe_load(src_yaml.read_text())
    for name in sorted(linked_dirs(d)):
        target, link = src_yaml.parent / name, out / name
        if target.exists() and not link.exists():
            link.symlink_to(target)
    changed = []
    if a.x_lay is not None:
        d["criteria"]["X_lay"] = [-a.x_lay, a.x_lay]
        changed.append("X_lay")
    if a.zmin is not None:
        d["criteria"]["Zmin_lay"] = [a.zmin, a.zmin]
        changed.append("Zmin_lay")
    if a.zmax is not None:
        d["criteria"]["Zmax_lay"] = [a.zmax, a.zmax]
        changed.append("Zmax_lay")
    d.setdefault("output", {})["store"] = "res/run.zarr"
    (out / "parameters_Run1.yaml").write_text(
        f"# copy of {src_yaml} made by bench/rematch_targets.py; changed: {', '.join(changed) or 'nothing'}, "
        "output.store\n" + yaml.safe_dump(d, sort_keys=False))

    cpar, vpar, cals, params = load_parameters(out / "parameters_Run1.yaml")
    src = RunStore(a.source_store.expanduser().resolve(), mode="r")
    frames = [f for f in range(a.first, a.last + 1) if all(src.has_targets(c, f) for c in range(len(cals)))]
    if not frames:
        raise SystemExit(f"no frame of {a.first}..{a.last} has detections of every camera in {a.source_store}")
    t0 = time.time()
    dst = RunStore(out / "res" / "run.zarr", mode="w")
    n = 0
    for f in frames:
        pos, ids = correspond_frame(src, f, cpar, cals, vpar)
        n += len(pos)
        for c in range(len(cals)):
            dst.write_targets(c, f, np.asarray(src.root[f"targets/cam_{c}/frame_{f:06d}"]))
        dst.write_correspondences(f, pos, ids)
    t1 = time.time()
    cfg = dict(params["track"])
    cfg["bidirectional"] = cfg.get("direction") == "both"
    links = track_store(dst, frames, cfg, cals, cpar)
    print(f"frames {frames[0]}-{frames[-1]} ({len(frames)}), {n / len(frames):.0f} points/frame, matching "
          f"{t1 - t0:.0f} s, tracking {time.time() - t1:.0f} s, {len(links)} links -> {out / 'res' / 'run.zarr'}")


if __name__ == "__main__":
    main()
