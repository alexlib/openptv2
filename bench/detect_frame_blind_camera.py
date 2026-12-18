"""Detect one frame in which one camera's image cannot be read (a damaged file), so the frame can still be matched.

The batch stops at an unreadable image. This script detects that frame the way the batch does (same reader, same
background subtraction, same particle search) for every other camera, and stores an empty particle list for the
blind camera. The frame can then be matched with ``openptv2-batch YAML F F --mode match``: the points are found by
the cameras that see them (three of four). Tracking then runs over the whole range as usual.

On the two-rig setup, camera 8's image of frame 2333 is truncated; that frame was handled with

    uv run python bench/detect_frame_blind_camera.py RIG_5-8/parameters_stage2.yaml 2333 3

after detecting 1901-2332 and 2334-2400 with ``--mode sequence`` (store opened in append mode, so the runs add up).

usage: uv run python bench/detect_frame_blind_camera.py YAML FRAME BLIND_CAMERA_INDEX (0-based)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def main() -> None:
    from openptv2.background import apply_backgrounds, ensure_background
    from openptv2.batch.pyptv_batch import build_processing_experiment
    from openptv2.pipeline.ptv import (
        _frame_image_name,
        _read_gray_uint8,
        _stage_context,
        apply_roi_mask,
        find_particles,
        negative,
        number_targets,
        write_targets,
    )

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("yaml", type=Path)
    ap.add_argument("frame", type=int)
    ap.add_argument("blind", type=int, help="0-based index of the camera whose image is unusable")
    a = ap.parse_args()

    yaml_path = a.yaml.expanduser().resolve()
    os.chdir(yaml_path.parent)
    exp = build_processing_experiment(yaml_path, a.frame, a.frame)
    st = _stage_context(exp)
    ptv = st.pm.get_parameter("ptv") or {}
    if ptv.get("splitter", False):
        raise SystemExit("splitter mode: all cameras share one image, there is no single blind camera")
    if not 0 <= a.blind < st.num_cams:
        raise SystemExit(f"camera index {a.blind} outside 0..{st.num_cams - 1}")
    ensure_background(st.pm)

    images = []
    for cam in range(st.num_cams):
        if cam == a.blind:
            images.append(None)
            continue
        img = _read_gray_uint8(_frame_image_name(st.image_names[cam], a.frame))
        images.append(negative(img) if ptv.get("negative", False) else img)
    shape = next(img for img in images if img is not None).shape
    images[a.blind] = np.zeros(shape, np.uint8)
    images = apply_backgrounds(images, st.pm.get_parameter("masking"), getattr(st.pm, "exp_path", None))
    images = [apply_roi_mask(img, cam) for cam, img in enumerate(images)]
    images[a.blind] = np.zeros(shape, np.uint8)  # nothing to find, whatever the background did to a black image

    found = find_particles(st, images)
    for cam, targs in enumerate(found):
        number_targets(targs)
        write_targets(targs, exp.target_filenames[cam], a.frame, store=st.store)
    print(f"frame {a.frame}: {[len(t) for t in found]} particles per camera (camera {a.blind} blind) "
          f"-> {st.store.store_path}")


if __name__ == "__main__":
    main()
