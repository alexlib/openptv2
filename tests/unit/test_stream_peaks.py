import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.holistic.stream_peaks import TARGET, Raster, points


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler required")
    dst = tmp_path_factory.mktemp("stream") / "detector.so"
    src = Path(__file__).resolve().parents[2] / "scripts/holistic/stream_peaks.c"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-shared",
            "-fPIC",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src),
            "-lm",
            "-o",
            str(dst),
        ],
        check=True,
    )
    return dst


def test_chunking_and_reuse(lib):
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(47, 55), dtype=np.uint8)
    det = Raster(lib, 55, 47, 65, 24)
    det.push(img)
    a, n = det.finish()
    assert len(a) > 0 and not n
    assert TARGET.itemsize == 16
    for size in [1, 3, 7, 13]:
        for i in range(0, len(img), size):
            strip = img[i : i + size].copy()
            det.push(strip)
            strip.fill(0)
        b, dropped = det.finish()
        assert not dropped and not det.lines.any()
        np.testing.assert_array_equal(a, b)
    det.push(np.zeros_like(img))
    assert len(det.finish()[0]) == 0


def test_centers_and_overflow(lib):
    y, x = np.indices((30, 30))
    img = np.rint(150 * np.exp(-0.65 * ((x - 7.25) ** 2 + (y - 6.75) ** 2))).astype(
        np.uint8
    )
    img[15, 15:17] = 255
    img[24, 24] = 145
    img[1, 1] = 200
    for cap in [1, 3]:
        d = Raster(lib, 30, 30, 50, 20, cap)
        d.push(img)
        data, lost = d.finish()
        assert len(data) == cap and lost == 3 - cap
        np.testing.assert_allclose(points(data)[0], [7.75, 7.25], atol=0.01)
        np.testing.assert_allclose(points(data, True)[0], [7.75, 7.25], atol=0.04)
        if cap == 3:
            assert data[1]["flags"] & 1


def test_invalid(lib):
    d = Raster(lib, 12, 20, 50, 20)
    with pytest.raises(ValueError):
        d.push(np.ones((1, 12), np.uint16))
    with pytest.raises(ValueError):
        d.finish()
    with pytest.raises(ValueError):
        d.push(np.zeros((21, 12), np.uint8))


def test_tiers(lib):
    img = np.full((24, 24), 40, np.uint8)
    img[7, 7] = 89
    img[15, 15] = 90
    for wide in (False, True):
        det = Raster(lib, 24, 24, 55, 15, wide=wide)
        det.push(img)
        data, n = det.finish()
        assert not n
        np.testing.assert_array_equal(data["flags"] & 4, [0, 4])
        np.testing.assert_allclose(points(data, True), [[7.5, 7.5], [15.5, 15.5]])
