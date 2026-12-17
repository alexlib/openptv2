"""Background subtraction before detection (YAML ``masking`` section), and the median background creator.

See docs/recipes/background.md (how to use it) and docs/plans/archive/2026-12-11-background-creator.md (why, with measurements).

Two ways to give each camera a background image:

- ``masking.median_background: true`` -- openptv2 builds it: per pixel, the median (``background_percentile``, 50)
  of ``background_frames`` (60) frames spread evenly through the whole recording -- every frame whose images are on
  disk for all cameras, whatever ``sequence.first..last`` a run processes (that range only when the frames cannot be
  listed, e.g. the native image store) -- read exactly as the sequence step reads them (8-bit, splitter views,
  negative, ROI). It is written to ``background/bg_cam%d.tif`` next to the YAML with ``background/background.json``
  (what it was built from), and rebuilt when that changes; a short test run over a few frames reuses it. A recording
  of fewer than 20 frames is refused unless ``background_allow_few_frames: true``: such a background still contains
  particles and subtracting it removes them.
- ``masking.mask_flag: true`` -- subtract your own images, ``masking.mask_base_name``: ``%d`` is the camera number
  1..n, ``#`` the camera index 0..n-1 (old GUI parameter sets), a name with neither is used for every camera; a
  relative name is read from the YAML folder (the working directory when that is unknown).

The median background wins when both are on. Either way the background is read like the frames (8-bit grey), pixels
darker than it become 0 (signed subtraction, then clipped), a missing or wrongly sized background is an error, and the
sequence step does not high-pass the subtracted image (measured: the high-pass after a background only lost
particles).
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from openptv2.algorithms import background_kernels as _kernels
from openptv2.config.parameter_models import default

#: where the median background is written, relative to the YAML folder
DEFAULT_BASE_NAME = "background/bg_cam%d.tif"
#: the settings the median background was built with, next to its images
INFO_NAME = "background.json"
#: fewer sampled frames than this are refused unless ``masking.background_allow_few_frames``
MIN_FRAMES = 20


# ---------------------------------------------------------------------------------------------------- subtraction


def background_path(base: str, i_cam: int, folder: str | Path | None = None) -> Path:
    """The background file of camera ``i_cam`` (counted from 0) for ``masking.mask_base_name`` = ``base``."""
    name = str(base).replace("\\", "/")
    if "%" in name:
        name = name % (i_cam + 1)
    elif "#" in name:
        name = name.replace("#", str(i_cam))
    path = Path(name)
    if folder is not None and not path.is_absolute():
        path = Path(folder) / path
    return path


def read_background(path: str | Path) -> np.ndarray:
    """Read a background image the way the frames are read: 2D, 8-bit grey."""
    from openptv2.pipeline.ptv import _read_gray_uint8

    return _read_gray_uint8(Path(path))


def subtract_background(image: np.ndarray, background: np.ndarray) -> np.ndarray:
    """``image - background``, clipped to 0..255, as uint8; pixels darker than the background become 0."""
    if background.shape != image.shape:
        raise ValueError(f"the background image size {background.shape} differs from the image size {image.shape}")
    if _kernels.COMPILED and image.dtype == np.uint8 and background.dtype == np.uint8:
        out = np.empty(image.shape, np.uint8)
        cast(Any, _kernels.subtract_clip)(np.ascontiguousarray(image), np.ascontiguousarray(background), out)
        return out
    diff = image.astype(np.int32) - background.astype(np.int32)
    return np.clip(diff, 0, 255).astype(np.uint8)


def median_background_on(masking: Mapping | None) -> bool:
    return bool(masking and masking.get("median_background", default("masking", "median_background")))


def background_active(masking: Mapping | None) -> bool:
    """True when a background is subtracted (median background or ``mask_flag``): detection then skips the high-pass."""
    return median_background_on(masking) or bool(masking and masking.get("mask_flag", default("masking", "mask_flag")))


def subtract_camera_background(
    image: np.ndarray, masking: Mapping | None, i_cam: int, folder: str | Path | None = None
) -> np.ndarray:
    """Subtract camera ``i_cam``'s background when one is switched on; otherwise return ``image``."""
    if median_background_on(masking):
        base, hint = DEFAULT_BASE_NAME, "the sequence step builds it, or run: openptv2-background <parameters.yaml>"
    elif masking and masking.get("mask_flag", default("masking", "mask_flag")):
        base = masking.get("mask_base_name") or ""
        if not base:
            raise ValueError("masking.mask_flag is on but masking.mask_base_name is empty")
        hint = f"masking.mask_base_name = {base!r}"
    else:
        return image
    path = background_path(base, i_cam, folder)
    if not path.exists():
        raise FileNotFoundError(f"background image of camera {i_cam + 1} not found: {path} ({hint})")
    return subtract_background(image, read_background(path))


def apply_backgrounds(
    images: Sequence[np.ndarray], masking: Mapping | None, folder: str | Path | None = None
) -> list[np.ndarray]:
    """``subtract_camera_background`` for every camera."""
    return [subtract_camera_background(image, masking, i_cam, folder) for i_cam, image in enumerate(images)]


# ---------------------------------------------------------------------------------------------------- creator


def stack_percentile(stack: np.ndarray, percentile: float = 50.0) -> np.ndarray:
    """Per pixel, the ``percentile`` of a stack of 8-bit frames (N, H, W): the value of rank
    round(percentile / 100 * (N - 1)) in sorted order (the middle value for the median of an odd N)."""
    stack = np.ascontiguousarray(stack, dtype=np.uint8)
    n = stack.shape[0]
    if n == 0:
        raise ValueError("no frames to build a background from")
    rank = int(min(max(np.floor(percentile / 100.0 * (n - 1) + 0.5), 0), n - 1))
    if _kernels.COMPILED:
        out = np.empty(stack.shape[1:], np.uint8)
        cast(Any, _kernels.stack_rank)(stack, rank, out)
        return out
    return np.asarray(np.partition(stack, rank, axis=0)[rank], np.uint8)


def sample_frames(available: Sequence[int], n_frames: int) -> list[int]:
    """``n_frames`` of the ``available`` frame numbers, spread evenly (all of them when there are fewer)."""
    frames = sorted(int(f) for f in available)
    if not frames:
        return []
    idx = np.unique(np.linspace(0, len(frames) - 1, max(1, min(int(n_frames), len(frames)))).astype(int))
    return [frames[i] for i in idx]


_PRINTF_INT = re.compile(r"%0?\d*d")


def _frames_on_disk(base: str, folder: Path) -> set[int]:
    """The frame numbers of the files that match ``base`` (a name with one ``%d``-style field in the file name)."""
    name = str(base).replace("\\", "/")
    path = Path(name) if Path(name).is_absolute() else folder / name
    match = _PRINTF_INT.search(path.name)
    if match is None or "%" in str(path.parent) or not path.parent.is_dir():
        return set()
    pattern = re.compile(re.escape(path.name[: match.start()]) + r"(\d+)" + re.escape(path.name[match.end():]))
    found = set()
    for entry in path.parent.iterdir():
        hit = pattern.fullmatch(entry.name)
        if hit:
            found.add(int(hit.group(1)))
    return found


def recording_frames(pm: Any) -> list[int]:
    """Every frame of the recording: the frame numbers whose image files exist for all cameras (the one multiplexed
    image in splitter mode); ``sequence.first..last`` when the files cannot be listed."""
    seq = pm.get_parameter("sequence") or {}
    ptv = pm.get_parameter("ptv") or {}
    bases = [str(b) for b in seq.get("base_name", []) if str(b) != "---"]
    if ptv.get("splitter", default("ptv", "splitter")):
        bases = bases[:1]
    folder = _folder(pm)
    common: set[int] | None = None
    for base in bases:
        frames = _frames_on_disk(base, folder)
        common = frames if common is None else common & frames
    if not common:
        return list(range(int(seq["first"]), int(seq["last"]) + 1))
    return sorted(common)


def background_settings(pm: Any) -> dict:
    """What the median background depends on: the YAML's settings and how its frames are read."""
    masking = pm.get_parameter("masking") or {}
    seq = pm.get_parameter("sequence") or {}
    ptv = pm.get_parameter("ptv") or {}
    recording = recording_frames(pm)
    return {
        "recording": [recording[0], recording[-1], len(recording)] if recording else [],
        "base_name": [str(b) for b in seq.get("base_name", [])],
        "frames": int(masking.get("background_frames", default("masking", "background_frames"))),
        "percentile": float(masking.get("background_percentile", default("masking", "background_percentile"))),
        "negative": bool(ptv.get("negative", default("ptv", "negative"))),
        "splitter": bool(ptv.get("splitter", default("ptv", "splitter"))),
        "splitter_order": list(ptv.get("splitter_order") or []),
        "num_cams": int(pm.num_cams),
    }


def _folder(pm: Any) -> Path:
    return Path(getattr(pm, "exp_path", None) or Path.cwd())


def build_backgrounds(pm: Any, allow_few_frames: bool | None = None, log: Callable[[str], None] = print,
                      n_frames: int | None = None,
                      percentile: float | None = None) -> tuple[list[np.ndarray], list[int]]:
    """The median background of every camera and the frames it was built from (see the module docstring).
    ``n_frames`` / ``percentile`` replace the YAML's ``background_frames`` / ``background_percentile`` (the viewer)."""
    from openptv2.pipeline.ptv import _ParamView, read_frame_images

    settings = background_settings(pm)
    if n_frames is not None:
        settings["frames"] = int(n_frames)
    if percentile is not None:
        settings["percentile"] = float(percentile)
    masking = pm.get_parameter("masking") or {}
    if allow_few_frames is None:
        allow_few_frames = bool(masking.get("background_allow_few_frames", default("masking", "background_allow_few_frames")))
    recording = recording_frames(pm)
    frames = sample_frames(recording, settings["frames"])
    if not frames:
        raise ValueError("no frames to build the median background from (sequence.base_name finds no images)")
    if len(frames) < MIN_FRAMES and not allow_few_frames:
        raise ValueError(
            f"only {len(frames)} frames in the recording ({recording[0]}..{recording[-1]}) to build the median "
            f"background from; at least {MIN_FRAMES} are needed, or particles stay in the background and subtracting "
            "it removes them. Record more frames, or set masking.background_allow_few_frames: true."
        )
    folder = _folder(pm)
    bases = [b if b == "---" or Path(b).is_absolute() else str(folder / b) for b in settings["base_name"]]
    view = _ParamView(ptv=pm.get_parameter("ptv") or {}, masking={})
    n_cams = settings["num_cams"]
    stacks: list[np.ndarray] = []
    log(f"median background: reading {len(frames)} frames of the recording ({recording[0]}..{recording[-1]})")
    for k, frame in enumerate(frames):
        images = read_frame_images(view, bases, n_cams, frame)
        if not stacks:
            stacks = [np.empty((len(frames), *np.shape(im)), np.uint8) for im in images]
        for c, im in enumerate(images):
            stacks[c][k] = im
    backgrounds = [stack_percentile(s, settings["percentile"]) for s in stacks]
    return backgrounds, frames


def suggested_threshold(noise: float) -> int:
    """A grey threshold for detection after the background: 3 x the camera noise, at least 3. Thresholds chosen for
    the high-pass are usually much higher; after the background they hide faint particles (a two-rig setup, cameras 1-4:
    15 -> 4 gave 18 times more particles on long moving tracks; cameras 5-8 matched best at 2-3; the aorta twin
    found 77.6 % at 3 against 75.7 % at 10; docs/plans/archive/2026-12-11-background-creator.md section 13)."""
    return int(max(3, np.ceil(3.0 * float(noise))))


def camera_noise(pm: Any, backgrounds: Sequence[np.ndarray], frames: Sequence[int], n_frames: int = 5) -> list[float]:
    """Per camera, the noise left after subtracting the background: the RMS of (frame - background) over the pixels
    where it is within +-4 grey (particles and edges left out; a median absolute deviation reads 0 for sub-grey
    noise on 8-bit images), the median over ``n_frames`` of ``frames``."""
    from openptv2.pipeline.ptv import _ParamView, read_frame_images

    folder = _folder(pm)
    seq = pm.get_parameter("sequence") or {}
    bases = [str(b) if str(b) == "---" or Path(str(b)).is_absolute() else str(folder / str(b))
             for b in seq.get("base_name", [])]
    view = _ParamView(ptv=pm.get_parameter("ptv") or {}, masking={})
    per_cam: list[list[float]] = [[] for _ in backgrounds]
    for frame in sample_frames(frames, n_frames):
        for c, image in enumerate(read_frame_images(view, bases, len(backgrounds), frame)):
            d = np.asarray(image, np.float32) - np.asarray(backgrounds[c], np.float32)
            quiet = d[np.abs(d) <= 4.0]
            per_cam[c].append(float(np.sqrt(np.mean(quiet**2))) if quiet.size else 0.0)
    return [round(float(np.median(v)), 2) if v else 0.0 for v in per_cam]


def noise_report(pm: Any, noise: Sequence[float]) -> str:
    """One line: the camera noise, the YAML's thresholds and the suggested thresholds with the background."""
    thresholds = [int(t) for t in (pm.get_parameter("targ_rec") or {}).get("gvthres", [])][: len(noise)]
    return (f"camera noise after the background: {', '.join(f'{n:.2f}' for n in noise)} grey; detection threshold "
            f"targ_rec.gvthres {thresholds}; suggested with the background: "
            f"{[suggested_threshold(n) for n in noise]} (3 x noise, at least 3)")


def write_backgrounds(pm: Any, backgrounds: Sequence[np.ndarray], frames: Sequence[int],
                      noise: Sequence[float] | None = None) -> list[Path]:
    """Write ``background/bg_cam%d.tif`` and ``background/background.json`` next to the YAML (with the camera noise
    and suggested thresholds when ``noise`` is given)."""
    from imageio.v3 import imwrite

    folder = _folder(pm)
    paths = [background_path(DEFAULT_BASE_NAME, c, folder) for c in range(len(backgrounds))]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for path, bg in zip(paths, backgrounds, strict=True):  # each file appears whole (another process may read it)
        tmp = path.with_name(path.name + ".part")
        imwrite(tmp, np.asarray(bg, np.uint8), extension=".tif")
        os.replace(tmp, path)
    info: dict[str, Any] = {"settings": background_settings(pm), "frames_used": [int(f) for f in frames]}
    if noise is not None:
        info["noise_grey"] = [float(n) for n in noise]
        info["suggested_threshold"] = [suggested_threshold(n) for n in noise]
    tmp = paths[0].parent / (INFO_NAME + ".part")
    tmp.write_text(json.dumps(info, indent=1))
    os.replace(tmp, paths[0].parent / INFO_NAME)
    return paths


def background_is_current(pm: Any) -> bool:
    """The median background files exist and were built with the YAML's current settings."""
    folder = _folder(pm)
    paths = [background_path(DEFAULT_BASE_NAME, c, folder) for c in range(int(pm.num_cams))]
    info = paths[0].parent / INFO_NAME
    if not info.exists() or not all(p.exists() for p in paths):
        return False
    try:
        return bool(json.loads(info.read_text()).get("settings") == background_settings(pm))
    except (OSError, ValueError):
        return False


def ensure_background(pm: Any, log: Callable[[str], None] = print) -> bool:
    """Build the median background when ``masking.median_background`` is on and it is missing or out of date.
    Returns True when it was (re)built."""
    if not median_background_on(pm.get_parameter("masking")) or background_is_current(pm):
        return False
    backgrounds, frames = build_backgrounds(pm, log=log)
    noise = camera_noise(pm, backgrounds, frames)
    paths = write_backgrounds(pm, backgrounds, frames, noise)
    log(f"median background written: {paths[0].parent} ({len(paths)} cameras, {len(frames)} frames)")
    log(noise_report(pm, noise))
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """``openptv2-background <parameters.yaml>``: build the median background now, with the YAML's settings."""
    import argparse

    from openptv2.config.parameter_manager import ParameterManager

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("yaml", help="the experiment's parameters YAML")
    ap.add_argument("--allow-few-frames", action="store_true",
                    help=f"build even from fewer than {MIN_FRAMES} frames (particles may stay in the background)")
    a = ap.parse_args(argv)
    pm = ParameterManager()
    pm.from_yaml(Path(a.yaml))
    try:
        backgrounds, frames = build_backgrounds(pm, allow_few_frames=a.allow_few_frames or None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    noise = camera_noise(pm, backgrounds, frames)
    paths = write_backgrounds(pm, backgrounds, frames, noise)
    for path, bg in zip(paths, backgrounds, strict=True):
        p1, p50, p99 = np.percentile(bg, [1, 50, 99])
        print(f"{path}: grey p1 {p1:.0f}, median {p50:.0f}, p99 {p99:.0f}")
    print(noise_report(pm, noise))
    if not median_background_on(pm.get_parameter("masking")):
        print("to use it, set masking.median_background: true (GUI: Main parameters, 'Median background')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
