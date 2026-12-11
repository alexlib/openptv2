"""Background subtraction (``masking`` section) before detection: docs/plans/2026-12-11-background-creator.md."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from imageio.v3 import imwrite

from openptv2.pipeline import ptv


class _Params:
    """The parameter sections ``read_frame_images`` reads, plus the YAML folder."""

    def __init__(self, folder: Path | None, **sections):
        self._sections = sections
        if folder is not None:
            self.exp_path = folder

    def get_parameter(self, name):
        return self._sections.get(name) or {}


def _case(tmp_path: Path, mask_base_name: str, n_cams: int = 2, bg_index_base: int = 1) -> list[str]:
    """Frame 1 of ``n_cams`` cameras: a flat image of grey 10 with one particle (grey 200); backgrounds of grey 20
    with a brighter wall (grey 60) in the first rows."""
    (tmp_path / "img").mkdir()
    (tmp_path / "bg").mkdir()
    bases = []
    for c in range(n_cams):
        img = np.full((32, 32), 10, np.uint8)
        img[16, 16] = 200
        imwrite(tmp_path / "img" / f"cam{c + 1}.1.tif", img)
        bases.append(str(tmp_path / "img" / f"cam{c + 1}.%d.tif"))
        bg = np.full((32, 32), 20, np.uint8)
        bg[:4] = 60
        name = mask_base_name.replace("%d", str(c + bg_index_base)).replace("#", str(c + bg_index_base))
        imwrite(tmp_path / name, bg)
    return bases


def test_pixels_darker_than_the_background_stay_dark(tmp_path, monkeypatch):
    """The image (10) is darker than the background (20) almost everywhere: the result must be 0 there, not 246
    (uint8 subtraction wrapped around before the clip)."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    images = ptv.read_frame_images(pm, bases, 2, 1)
    for img in images:
        assert img.dtype == np.uint8
        assert img[30, 30] == 0
        assert img[0, 0] == 0
        assert img[16, 16] == 180


def test_relative_names_are_read_from_the_yaml_folder(tmp_path, monkeypatch):
    """``mask_base_name`` relative to the YAML folder works from any working directory."""
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[0][16, 16] == 180


def test_hash_means_camera_index_from_zero(tmp_path, monkeypatch):
    """Old GUI parameter sets use ``#`` for the camera index counted from 0."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam#.tif", bg_index_base=0)
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam#.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[1][16, 16] == 180


def test_a_missing_background_is_an_error(tmp_path, monkeypatch):
    """A background that cannot be read stops the run instead of silently detecting on the raw image."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/missing_%d.tif"})
    with pytest.raises(FileNotFoundError, match="missing_1.tif"):
        ptv.read_frame_images(pm, bases, 2, 1)


def test_a_background_of_another_size_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    imwrite(tmp_path / "bg" / "bg_cam1.tif", np.zeros((16, 16), np.uint8))
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    with pytest.raises(ValueError, match="size"):
        ptv.read_frame_images(pm, bases, 2, 1)


def test_a_16_bit_background_is_on_the_images_grey_scale(tmp_path, monkeypatch):
    """Images are read as 8-bit; a 16-bit background file is brought to the same scale, not subtracted raw."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    for c in (1, 2):
        imwrite(tmp_path / "bg" / f"bg_cam{c}.tif", np.full((32, 32), 20 * 257, np.uint16))
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[0][16, 16] == 180


def test_no_subtraction_when_the_flag_is_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": False, "mask_base_name": "bg/missing_%d.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[0][16, 16] == 200
