import numpy as np
import pandas as pd

from scripts.holistic.volume_faint import wide
from scripts.holistic.volume_field import polynomial, split
from scripts.holistic.volume_pixels import windows


def test_no_track_leakage():
    train, test = split(
        pd.DataFrame({"track": [1, 2, 3, 1, 4], "t": [1, 48, 50, 54, 53]})
    )
    assert list(train.track) == [1, 2] and list(test.track) == [4]


def test_depth_and_outliers():
    rng = np.random.default_rng(39)
    x = rng.normal(size=(600, 3))
    d = np.c_[x[:, 2], x[:, 1] * x[:, 0]]
    damaged = d[:500].copy()
    damaged[:10] += 25
    pred = polynomial(x[:500], damaged, x[500:])
    assert np.median(np.linalg.norm(pred - d[500:], axis=1)) < 0.05


def test_centroid_and_exclusions():
    im = np.full((50, 50), 40, np.uint8)
    im[24, 28] = 130
    np.testing.assert_allclose(wide(im, 25.0, 25.0), [28.5, 24.5])
    assert wide(im, 23.0, 25.0) is None
    im[26, 26] = 255
    assert wide(im, 25.0, 25.0) is None


def test_window_rejects_gaps_and_identity_change():
    cols = "cam seq dist u v x y z strong_u strong_v maxval err_raw err_same err_other raw same other dx dy".split()
    df = pd.DataFrame(30.0, index=range(11), columns=cols)
    df["t"] = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    df["track"] = [0] * 7 + [1] * 4
    assert list(windows(df).t) == [3]
