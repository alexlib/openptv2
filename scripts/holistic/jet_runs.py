"""Isolated batch runs on the recorded jet. Supply a fresh output directory."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import yaml

ROOT = Path.home() / "Downloads/3d_jet"
SOURCE = ROOT / "14022019/Sequence1"
SETUP = ROOT / "14022019_work/Sequence1"


def run(base, rounds, last=100, source=SOURCE, setup=SETUP, **overrides):
    base.mkdir(parents=True)
    shutil.copytree(
        source.parent / "calibration",
        base / "cal",
        ignore=shutil.ignore_patterns("*.bck", "*_targets", "*_pix"),
    )
    (base / "img").mkdir()
    (base / "res").mkdir()
    cfg = yaml.safe_load((setup / "parameters_Run1.yaml").read_text())
    for c in range(4):
        (folder,) = source.glob(f"Cam{c}_*")
        assert all((folder / f"{i:08d}.tif").is_file() for i in range(1, last + 1))
        dest = base / "img" / f"cam{c}"
        dest.mkdir()
        for i in range(1, last + 1):
            name = f"{i:08d}.tif"
            (dest / name).symlink_to(folder / name)
    cfg["sequence"]["last"] = last
    if source.parent.name == "15022019":
        cfg["criteria"].update(X_lay=[-10, 70], Zmin_lay=[-25, -25], Zmax_lay=[30, 30])
        cfg["track"].update(angle=100.0, dacc=0.3)
    for key, value in overrides.items():
        section, k = key.split("__")
        cfg[section][k] = value
    param = base / "parameters_Run1.yaml"
    param.write_text(yaml.safe_dump(cfg))
    cmd = [
        "openptv2-batch",
        str(param),
        "--first",
        "1",
        "--last",
        str(last),
        "--tracker",
        "two_phase",
        "--direction",
        "both",
        "--holistic-rounds",
        str(rounds),
        "--no-shared-correction",
    ]
    with (base / "stdout.log").open("w") as log:
        start = perf_counter()
        subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240
        )
        elapsed = perf_counter() - start
    result = dict(
        wall=elapsed,
        cmd=cmd,
        log=json.loads((base / "run_log.jsonl").read_text().splitlines()[-1]),
    )
    (base / "time.json").write_text(json.dumps(result, indent=2))
    print(base, elapsed, flush=True)


def jet_settings():
    return dict(
        criteria__eps0=0.021,
        track__v_max=0.65,
        targ_rec__gvthres=[70, 65, 55, 50],
        targ_rec__sumg_min=600,
    )


def wider(highpass=False):
    return dict(
        criteria__eps0=0.021,
        track__v_max=0.65,
        targ_rec__gvthres=[45 if highpass else 70] * 4,
        targ_rec__sumg_min=300 if highpass else 1000,
        targ_rec__nxmax=30,
        targ_rec__nymax=30,
        targ_rec__nnmax=500,
        ptv__hp_flag=highpass,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--setup", type=Path)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument(
        "--preset", choices=["original", "gain", "wide", "highpass"], default="wide"
    )
    args = parser.parse_args()
    source = args.source.resolve()
    setup = args.setup or SETUP
    for n in (0, 2):
        run(
            args.out.resolve() / f"r{n}",
            n,
            args.last,
            source,
            setup,
            **{
                "original": {},
                "gain": jet_settings(),
                "wide": wider(),
                "highpass": wider(True),
            }[args.preset],
        )
