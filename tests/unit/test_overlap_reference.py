"""Check reference row alignment, indexing and clipping to the chosen window."""

import numpy as np
import pytest
import zarr

from scripts.overlap_recovery.reference import load_reference


@pytest.fixture
def run(tmp_path):
    root = zarr.open_group(tmp_path / "res" / "run.zarr", mode="w")
    root.create_group("meta").attrs["raw_units"] = "mm"
    for frame in (3, 4):
        key = f"frame_{frame:06d}"
        pos = np.array([[frame, 1, 2], [frame, 2, 3]], dtype=float)
        corr = np.column_stack((pos, [[1, 0, -1, 1], [0, 1, 0, -1]]))
        root.create_array(f"correspondences/{key}", data=corr)
        links = root.create_group(f"linkage/ptv_is/{key}")
        links.create_array("pos", data=pos)
        links.create_array("prev", data=np.array([-1, 0]))
        links.create_array("next", data=np.array([1, -1]))
        for cam in range(4):
            targets = np.array([[0, 1, cam], [1, 2, cam]], dtype=float)
            root.create_array(f"targets/cam_{cam}/{key}", data=targets)
    return tmp_path, root


def test_load_reference(run):
    path, _ = run
    xyz, edges, pixels = load_reference(path, 3, 4)
    assert edges == {(3, 0, 4, 1)}
    np.testing.assert_array_equal(xyz[4][1], [4, 2, 3])
    np.testing.assert_equal(pixels[3][0], [[2, 0], [1, 1], [np.nan, np.nan], [2, 3]])
    assert load_reference(path, 4, 4)[1] == set()


@pytest.mark.parametrize(
    ("dataset", "index", "value", "message"),
    [
        ("linkage/ptv_is/frame_000004/prev", 1, -1, "Nonreciprocal"),
        ("linkage/ptv_is/frame_000003/next", 0, 2, "Nonreciprocal"),
        ("linkage/ptv_is/frame_000003/pos", (0, 0), 0, "rows disagree"),
        ("correspondences/frame_000003", (0, 3), 2, "target indices"),
        ("targets/cam_0/frame_000003", (1, 0), 0, "target indices"),
    ],
)
def test_reject_misalignment(run, dataset, index, value, message):
    path, root = run
    root[dataset][index] = value
    with pytest.raises(ValueError, match=message):
        load_reference(path, 3, 4)
