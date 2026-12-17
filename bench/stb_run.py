"""Shake-The-Box on an openptv2 experiment (docs/plans/2026-12-10-shake-the-box.md, S3): the particle image model is
fitted on the first frame, then every frame is processed in order; the tracks are saved as .npz (positions and frames
per track, object arrays).

usage: uv run python bench/stb_run.py <parameters.yaml> <first> <last> <out.npz> --max-disp MM
                                      [--compose sum|max] [--detector peaks|blobs] [--ipr-loops N]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np


def frame_images(pm, yaml_path: Path, frame: int, n_cams: int, cpar) -> list:
    """The camera images of ``frame`` as the pipeline sees them: its reader (splitter views, negative, masks, ROI),
    then its high-pass filter when ``ptv.hp_flag`` is set."""
    from openptv2.pipeline.ptv import (
        DEFAULT_HIGHPASS_FILTER_SIZE,
        read_frame_images,
        simple_highpass,
    )

    bases = [b if b == "---" else str(yaml_path.parent / b) for b in pm.parameters["sequence"]["base_name"]]
    images = read_frame_images(pm, bases, n_cams, frame)
    ptv = pm.parameters.get("ptv", {})
    if ptv.get("hp_flag", False):
        images = [simple_highpass(im, cpar, ptv.get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)) for im in images]
    return [np.asarray(im, float) for im in images]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("out")
    ap.add_argument("--max-disp", type=float, required=True, help="largest displacement per frame [mm]")
    ap.add_argument("--compose", default="sum")
    ap.add_argument("--detector", default="peaks")
    ap.add_argument("--ipr-loops", type=int, default=3)
    ap.add_argument("--init-ipr-loops", type=int, default=4)
    ap.add_argument("--ratio", type=float, help="new particles: brightest / dimmest camera at most this")
    ap.add_argument("--move-in-image", action="store_true", help="the move limit counts image pixels, not mm")
    ap.add_argument("--max-move-px", type=float, default=1.5, help="largest move from the prediction [px at the particle]")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c
    from openptv2.stb import image_model as im
    from openptv2.stb.ipr import detect
    from openptv2.stb.tracking import ShakeTheBox

    yaml_path = Path(a.yaml).resolve()
    pm = ParameterManager()
    pm.from_yaml(yaml_path)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, _, vpar, _, tpar, cals, _ = py_start_proc_c(pm)
    cals = list(cals)
    n_cams = len(cals)
    first = frame_images(pm, yaml_path, a.first, n_cams, cpar)
    blobs = detect(first, tpar, cpar, "blobs")
    sig, peak = zip(*[im.fit_width(first[c], np.array([[t.x, t.y] for t in blobs[c]])) for c in range(n_cams)])
    model = im.ParticleImage(sig, peak, radius=max(2, int(np.ceil(2.5 * max(sig)))), compose=a.compose)
    print(f"particle image: width {np.round(sig, 3)} px, peak {np.round(peak, 1)}, radius {model.radius}")
    stb = ShakeTheBox(model, cals, cpar, vpar, tpar, max_disp=a.max_disp, detector=a.detector, ipr_loops=a.ipr_loops,
                      init_ipr_loops=a.init_ipr_loops, max_move_px=a.max_move_px, ratio=a.ratio,
                      move_in_image=a.move_in_image)
    t0 = time.time()
    for f in range(a.first, a.last + 1):
        t = time.time()
        stb.process(f, first if f == a.first else frame_images(pm, yaml_path, f, n_cams, cpar))
        if stb.log and stb.log[-1]["frame"] == f:
            print(json.dumps({**stb.log[-1], "s": round(time.time() - t, 1)}))
    tracks = stb.tracks()
    pos = np.empty(len(tracks), object)
    frm = np.empty(len(tracks), object)
    for k, (p, fr) in enumerate(tracks):
        pos[k], frm[k] = p, fr
    np.savez(a.out, positions=pos, frames=frm)
    print(f"{len(tracks)} tracks in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
