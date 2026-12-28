import numpy as np
import pytest

from scripts.holistic.jet_blobs import decode, stream
from scripts.holistic.jet_check import patch, summary


def test_blob_record(tmp_path):
    # x 12.25 and y 23.75, area 30, bounds [10,15] x [20,26].
    words = np.array(
        [[10 + 15 * 65536, 20 + 26 * 65536, 30 + (64 << 24), 12 + (6080 << 12)]],
        dtype="<u4",
    )
    invalid, a = decode(words)
    assert invalid == 0
    np.testing.assert_allclose(a[0, :6], [0, 12.75, 24.25, 30, 6, 7])
    f = tmp_path / "b0.dat"
    header = np.array([1] + [0] * 14 + [50000, 123, 1], dtype="<u4")
    f.write_bytes(header.tobytes() + words.tobytes())
    assert stream(f, True)[0] == [123]
    f.write_bytes(f.read_bytes() + bytes(4))
    with pytest.raises(ValueError):
        stream(f)
    words[0, 3] = 0
    assert decode(words)[0] == 1


def test_no_bridging_gaps():
    data = np.array([[0, t, 0, t, 0] for t in [0, 1, 2, 3, 4, 6, 7, 8, 9]])
    assert summary(data)["links"] == 4


def test_support():
    im = np.full((60, 60), 35)
    im[25, 25] = 100
    point, hit, contrast = patch(im, np.array([[25.5, 25.5], [49.5, 25.5], [0.0, 0.0]]))
    np.testing.assert_array_equal(hit, [True, False, False])
    assert contrast[0] == 65
    np.testing.assert_allclose(point[0], [25.5, 25.5])
