"""Forward projection in OpenPTV's native mm and pixel coordinates."""

from pathlib import Path

import numpy as np
import pytest

from scripts.holistic.projection import fit

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity"


def test_cavity_camera_order_and_pixel_convention():
    # Fixed regression values for the repository's refracting cavity rig.
    # The tolerance catches an accidental shift to zero-centred pixel indices.
    project = fit(CAVITY, {}, {})
    result = project([[0, 0, 0], [np.nan, 0, 1], [1, 2, 3]])
    assert result.shape == (3, 4, 2)
    assert np.isnan(result[1]).all()
    np.testing.assert_allclose(
        result[0],
        [
            [569.06939, 612.73186],
            [589.70082, 613.90417],
            [650.82983, 640.23753],
            [685.13242, 559.02916],
        ],
        atol=1e-4,
        rtol=0,
    )
    np.testing.assert_allclose(result[2, 0], [554.00370, 590.43880], atol=1e-4, rtol=0)


def test_empty_batch_and_invalid_shape():
    project = fit(CAVITY, None, None)
    assert project(np.empty((0, 3))).shape == (0, 4, 2)
    with pytest.raises(ValueError, match="array in mm"):
        project(np.zeros((4, 2)))
