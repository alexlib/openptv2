"""Subtract a fixed background image per camera before detection (YAML ``masking`` section).

One rule for every reader of the images (sequence step, parallel workers, GUI, the native image store), see
docs/plans/2026-12-11-background-creator.md:

- ``masking.mask_base_name`` names one image per camera: ``%d`` is the camera number 1..n, ``#`` the camera index
  0..n-1 (old GUI parameter sets), and a name with neither is used for every camera;
- a relative name is read from the YAML folder (the working directory when that is unknown);
- the background is read like the images (8-bit grey) and subtracted with signed arithmetic, so pixels darker than
  the background become 0 rather than wrapping around to bright;
- a background that is missing or of another size is an error, not a printed warning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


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
    diff = image.astype(np.int32) - background.astype(np.int32)
    return np.clip(diff, 0, 255).astype(np.uint8)


def subtract_camera_background(
    image: np.ndarray, masking: Mapping | None, i_cam: int, folder: str | Path | None = None
) -> np.ndarray:
    """Subtract camera ``i_cam``'s background when ``masking.mask_flag`` is on; otherwise return ``image``."""
    if not masking or not masking.get("mask_flag", False):
        return image
    base = masking.get("mask_base_name") or ""
    if not base:
        raise ValueError("masking.mask_flag is on but masking.mask_base_name is empty")
    path = background_path(base, i_cam, folder)
    if not path.exists():
        raise FileNotFoundError(
            f"background image of camera {i_cam + 1} not found: {path} (masking.mask_base_name = {base!r})"
        )
    return subtract_background(image, read_background(path))


def apply_backgrounds(
    images: Sequence[np.ndarray], masking: Mapping | None, folder: str | Path | None = None
) -> list[np.ndarray]:
    """``subtract_camera_background`` for every camera."""
    return [subtract_camera_background(image, masking, i_cam, folder) for i_cam, image in enumerate(images)]
