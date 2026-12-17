"""Regression test for negative=True on 4D native images.zarr stores."""

import numpy as np
import zarr

from openptv2.config.parameter_manager import ParameterManager
from openptv2.pipeline.ptv import _read_frame_from_native_zarr


def test_native_zarr_4d_honors_negative_flag(tmp_path, monkeypatch):
    """4D native images.zarr must return inverted pixels when negative=True."""
    monkeypatch.chdir(tmp_path)
    res_dir = tmp_path / "res"
    res_dir.mkdir()

    raw = np.arange(2 * 6 * 6, dtype=np.uint8).reshape(1, 2, 6, 6)
    root = zarr.open_group(str(res_dir / "images.zarr"), mode="w")
    root.create_array("raw_images", data=raw)

    pm = ParameterManager()
    ptv_params = {"splitter": False, "negative": True}

    imgs_neg = _read_frame_from_native_zarr(
        pm, ptv_params, apply_negative=True, num_cams=2, frame=1
    )
    assert imgs_neg is not None
    assert len(imgs_neg) == 2
    for cam in range(2):
        np.testing.assert_array_equal(imgs_neg[cam], 255 - raw[0, cam])

    imgs_pos = _read_frame_from_native_zarr(
        pm, {**ptv_params, "negative": False}, apply_negative=False, num_cams=2, frame=1
    )
    assert imgs_pos is not None
    for cam in range(2):
        np.testing.assert_array_equal(imgs_pos[cam], raw[0, cam])
