"""Read frozen, block-packed reference positions in original millimetres."""

import imageio.v3 as iio
import numpy as np
import pytest
import zarr

from openptv2.storage.linkage_blocks import BlockSet
from scripts.overlap_recovery.experimental import load, read_views


@pytest.fixture
def pair(tmp_path):
    raw = tmp_path / "CompleteTest/wp1/test"
    other = tmp_path / "CompleteTest-lesson-full/wp1/test"
    (raw / "img").mkdir(parents=True)
    other.mkdir(parents=True)
    (other / "img").symlink_to(raw / "img", target_is_directory=True)
    for path in (raw, other):
        (path / "parameters_Run2.yaml").write_text(
            'ptv: {splitter_order: [0, 1, 3, 2]}\nsequence:\n  base_name: ["img/raw_%06d.tif"]\n'
        )
    g = zarr.open_group(other / "res/run.zarr", mode="w")
    g.create_group("meta").attrs.update({"sealed": True, "raw_units": "mm"})
    pos = [np.array([[1.0, 2.0, t]]) for t in [1, 2]]
    BlockSet(g.create_group("linkage/ptv_is")).write(
        [1, 2],
        dict(
            pos=pos,
            prev=[np.array([-1]), np.array([0])],
            next=[np.array([0]), np.array([-2])],
        ),
        block_frames=1,
    )
    for t, p in enumerate(pos, 1):
        k = f"frame_{t:06d}"
        g.create_array(
            f"correspondences/{k}", data=np.column_stack((p, [[0, -1, 0, 0]]))
        )
        for j in range(4):
            g.create_array(
                f"targets/cam_{j}/{k}", data=np.array([[0, j + 0.5, t + 0.5]])
            )
    return raw, g


def test_read_raw(pair):
    raw, _ = pair
    a = np.kron(
        np.arange(4, dtype=np.uint8).reshape(2, 2), np.ones((512, 512), dtype=np.uint8)
    )
    iio.imwrite(raw / "img/raw_000002.tif", a)
    views = read_views(raw, 2)
    assert views.shape == (4, 512, 512)
    assert views[:, 100, 100].tolist() == [0, 1, 3, 2]


def test_load_blocks(pair):
    raw, g = pair
    xyz, edges, xy = load(raw, 1, 2)
    assert edges == {(1, 0, 2, 0)}
    assert xyz[2].tolist() == [[1.0, 2.0, 2.0]]
    assert np.isnan(xy[1][0, 1]).all()
    assert xy[2][0, 3].tolist() == [3.5, 2.5]
    assert load(raw, 2, 2)[1] == set()
    g["meta"].attrs["raw_units"] = "m"
    with pytest.raises(ValueError, match="mm"):
        load(raw, 1, 2)


def test_reject_different_images(pair):
    raw, _ = pair
    other = raw.parents[1].with_name("CompleteTest-lesson-full") / "wp1/test/img"
    other.unlink()
    other.mkdir()
    with pytest.raises(ValueError, match="matching store"):
        load(raw, 1, 2)
