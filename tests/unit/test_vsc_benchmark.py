"""The volume self-calibration benchmark measures what it says (openptv2.vsc.benchmark)."""

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.vsc import benchmark as b

pytestmark = pytest.mark.unit

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


@pytest.fixture(scope="module")
def setup():
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    with contextlib.redirect_stdout(io.StringIO()):
        return b.cavity_setup(particles=300, frames=2)


def test_the_true_cameras_have_no_error(setup):
    g = b.geometry(setup.rig, setup.rig.cals, setup, n=300)
    # the library's multimedia lookup table against the exact tracer: below 0.001 px
    assert g.disparity_px < 1e-3 and g.err3d_um < 0.2


@pytest.mark.parametrize("kind, size", [("drift", 1.0), ("wedge", 0.5), ("warp", 0.3)])
def test_a_case_has_the_disparity_it_asks_for(setup, kind, size):
    case = b.make_case(setup, kind, size)
    assert b.geometry(case.truth, case.model, setup, n=300).disparity_px == pytest.approx(size, rel=0.03)


def test_no_warp_is_the_plain_rig(setup):
    base = setup.rig
    plain = b.WarpedRig(**{k: getattr(base, k) for k in b.TruthRig.__dataclass_fields__})
    pts = b.volume_points(setup, 50, seed=0)
    assert np.array_equal(plain.project_cam(0, pts), base.project_cam(0, pts))


def test_a_wrong_calibration_loses_matches(setup, tmp_path):
    case = b.make_case(setup, "drift", 2.0)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        positions = b.record(setup, case.truth, tmp_path / "blobs.zarr")
        right = b.match(setup, case.truth.cals, tmp_path / "blobs.zarr", positions)
        wrong = b.match(setup, case.model, tmp_path / "blobs.zarr", positions)
    assert right["recall"] > 0.95
    assert wrong["recall"] < 0.5 * right["recall"]
