"""Camera-specific evidence from splitter patches."""

import imageio.v3 as iio
import numpy as np

from scripts.overlap_recovery.appearance import distance, features


def test_order_missing_clipping_and_shared(tmp_path):
    (tmp_path / "parameters_Run1.yaml").write_text(
        'ptv: {splitter_order: [0, 1, 3, 2]}\nsequence:\n  base_name: ["syn_%06d.tif"]\n'
    )
    raw = np.zeros((64, 64), dtype=np.uint8)
    for q in range(4):
        y, x = 10 + 32 * (q // 2), 10 + 32 * (q % 2)
        raw[y - 1 : y + 2, x - 1 : x + 2] = 50
        raw[y, x] = 120
        raw[y + 9 : y + 12, x + 9 : x + 12] = 50
        raw[y + 10, x + 10] = 120
    iio.imwrite(tmp_path / "syn_000001.tif", raw)
    raw[42, 10] = 255
    raw[10, 10] = 210
    iio.imwrite(tmp_path / "syn_000002.tif", raw)
    xy = np.full((4, 4, 2), 10.5)
    xy[1] = 1.5
    xy[2:] = 20.5
    xy[2:, :, 0] += np.array([0.0, 1.0])[:, None]
    xy[0, 1] = np.nan
    z = features(tmp_path, {1: xy, 2: xy, 3: xy})
    assert np.isnan(z[3]).all()
    assert np.isnan(z[1][1:]).all()
    assert np.isfinite(z[2][0, :, 0]).tolist() == [True, False, True, False]
    assert z[2][0, 0, 0] > z[1][0, 0, 0]
    assert distance(z[1][0], z[1][0]) == 0
    assert distance(z[1][0], z[2][0]) > 0
    assert np.isnan(distance(z[1][0], z[3][0]))


def test_no_shared_camera():
    a = np.full((4, 3), np.nan)
    a[0] = 0
    assert np.isnan(distance(a, a[::-1]))
    assert features(None, {}) == {}
