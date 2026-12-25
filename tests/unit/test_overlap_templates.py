"""Exercise training boundaries, camera order and phase conventions."""

import imageio.v3 as iio
import numpy as np
import pytest

from scripts.overlap_recovery.templates import learn


def test_phase_library(tmp_path):
    (tmp_path / "parameters_Run1.yaml").write_text(
        'ptv: {splitter_order: [0, 1, 3, 2]}\nsequence:\n  base_name: ["syn_%06d.tif"]\n'
    )
    raw = np.zeros((64, 64), dtype=np.uint8)
    for q in range(4):
        i, j = 12 + 32 * (q // 2), 12 + 32 * (q % 2)
        raw[i - 1 : i + 2, j - 1 : j + 2] = 20 + 10 * q
        raw[i, j] = 255 if q == 2 else 160
    for f in (1, 100, 101):
        iio.imwrite(tmp_path / f"syn_{f:06d}.tif", raw)
    xy = np.full((1, 4, 2), 12.5)
    xy[0, 1] = np.nan
    lib = learn(tmp_path, dict.fromkeys([0, 1, 2, 100, 101], xy))
    assert lib.counts.tolist() == [2, 0, 2, 0]
    assert lib.phase_counts[:, 2, 2].tolist() == lib.counts.tolist()
    assert lib.kernel(2, 0, 0)[3, 4] == pytest.approx(50 / 160)
    for cam in range(4):
        p = lib.kernel(cam, 0.5, 0)
        assert p.shape == (7, 7)
        assert p.max() == 1 and p.min() >= 0
        assert p[3, 4] > p[3, 2]
        np.testing.assert_allclose(p[:, 1:], lib.kernel(cam, -0.5, 0)[:, :-1])
        assert lib.kernel(cam, 0, -0.4)[2, 3] > lib.kernel(cam, 0, -0.4)[4, 3]
    with pytest.raises(ValueError, match="No isolated"):
        learn(tmp_path, {101: xy})
    with pytest.raises(ValueError, match="No isolated"):
        learn(tmp_path, {1: np.repeat(xy, 2, axis=0)})
