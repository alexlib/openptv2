"""Native ``res/images.zarr`` frames must apply ROI masks like on-disk frames."""

from pathlib import Path

import numpy as np
import pytest
import zarr
from imageio.v3 import imwrite

from openptv2.pipeline import ptv


class _Params:
    def __init__(self, folder: Path | None = None, **sections):
        self._sections = sections
        if folder is not None:
            self.exp_path = folder

    def get_parameter(self, name):
        return self._sections.get(name) or {}


def _write_left_half_mask(folder: Path, n_cams: int = 2) -> None:
    for c in range(n_cams):
        (folder / f"mask_{c}.txt").write_text("0 0\n3 0\n3 5\n0 5\n")


def test_native_zarr_and_disk_apply_roi_mask(tmp_path, monkeypatch):
    pytest.importorskip("zarr")
    raw = np.full((1, 2, 6, 6), 200, dtype=np.uint8)

    # Native Zarr branch (res/images.zarr is checked first).
    zarr_dir = tmp_path / "zarr"
    (zarr_dir / "res").mkdir(parents=True)
    _write_left_half_mask(zarr_dir)
    root = zarr.open_group(str(zarr_dir / "res" / "images.zarr"), mode="w")
    root.create_array("raw_images", data=raw)
    monkeypatch.chdir(zarr_dir)
    zarr_images = ptv.read_frame_images(_Params(ptv={}), [], 2, 1)

    # On-disk branch: same pixels and masks, no res/images.zarr.
    disk_dir = tmp_path / "disk"
    (disk_dir / "img").mkdir(parents=True)
    _write_left_half_mask(disk_dir)
    bases = []
    for c in range(2):
        imwrite(disk_dir / "img" / f"cam{c + 1}.1.tif", raw[0, c])
        bases.append(str(disk_dir / "img" / f"cam{c + 1}.%d.tif"))
    monkeypatch.chdir(disk_dir)
    disk_images = ptv.read_frame_images(_Params(ptv={}), bases, 2, 1)

    for images in (zarr_images, disk_images):
        assert len(images) == 2
        for img in images:
            assert img[2, 1] == 200  # inside left-half polygon
            assert img[2, 5] == 0  # outside polygon, zeroed
    for cam in range(2):
        np.testing.assert_array_equal(zarr_images[cam], disk_images[cam])
