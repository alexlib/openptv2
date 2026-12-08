"""``autocalibration._cam_view``: the image one camera sees, from a calibration image that is either one file per view
or a multiplexed splitter frame."""

import numpy as np
import pytest

from openptv2.autocalibration import _cam_view

pytestmark = pytest.mark.unit


def _base(tmp_path, splitter, imx=8, imy=6):
    (tmp_path / "parameters_Run1.yaml").write_text(
        f"ptv:\n  splitter: {str(splitter).lower()}\n  imx: {imx}\n  imy: {imy}\n  splitter_order: [0, 1, 2, 3]\n"
    )
    return tmp_path


def test_a_calibration_image_that_is_already_one_view_is_used_as_it_is(tmp_path):
    """wp2: ptv.splitter is true (the recordings are multiplexed) but each camera has its own single-view calibration
    image; cutting that into quadrants gave a quarter of it (a reshape error in the detector)."""
    raw = np.arange(48).reshape(6, 8)
    out = _cam_view(_base(tmp_path, True), 2, raw)
    assert out.shape == (6, 8) and np.array_equal(out, raw)


def test_a_multiplexed_calibration_frame_is_split_into_the_cameras_views(tmp_path):
    raw = np.arange(12 * 16).reshape(12, 16)
    base = _base(tmp_path, True)
    quadrants = [raw[:6, :8], raw[:6, 8:], raw[6:, :8], raw[6:, 8:]]
    for cam in range(4):
        assert np.array_equal(_cam_view(base, cam, raw), quadrants[cam])


def test_without_a_splitter_the_image_is_never_cut(tmp_path):
    raw = np.arange(12 * 16).reshape(12, 16)
    assert _cam_view(_base(tmp_path, False), 1, raw) is raw


def test_a_yaml_without_the_sensor_size_still_splits(tmp_path):
    (tmp_path / "parameters_Run1.yaml").write_text("ptv:\n  splitter: true\n  splitter_order: [0, 1, 2, 3]\n")
    raw = np.arange(12 * 16).reshape(12, 16)
    assert _cam_view(tmp_path, 3, raw).shape == (6, 8)
