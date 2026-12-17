"""The calibration-target layout study: the uncertainty of the calibration in the measured volume."""

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.vsc import benchmark as b
from openptv2.vsc import design
from openptv2.vsc.frame import MODELS

pytestmark = pytest.mark.unit

SPLITTER = Path(__file__).resolve().parents[2] / "test_data" / "test_splitter" / "parameters_Run1.yaml"
FREE = MODELS["exterior + interior + lens (openptv2 selfcal)"]


@pytest.fixture(scope="module")
def rows():
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        setup = b.experiment_setup(SPLITTER, [-12, 60, -11, 65, -20, 20])
        layouts = {"across the volume": [-20, -7, 7, 20], "far block": [-70, -55, -40, -25], "far plane": [-47]}
        return {r.name: r for r in design.study(setup, FREE, n_points=100, layouts=layouts)}


def test_a_target_in_the_volume_leaves_less_calibration_error_than_one_far_away(rows):
    assert rows["across the volume"].rms_um < rows["far block"].rms_um < rows["far plane"].rms_um


def test_the_error_is_mostly_in_depth(rows):
    for r in rows.values():
        assert r.xyz_um[2] > 2.5 * max(r.xyz_um[0], r.xyz_um[1])  # cameras on one side measure depth worst


def test_more_noise_means_more_uncertainty_in_proportion():
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        setup = b.experiment_setup(SPLITTER, [-12, 60, -11, 65, -20, 20])
        lay = {"across": [-20, -7, 7, 20]}
        low = design.study(setup, FREE, 100, 0.1, lay)[0]
        high = design.study(setup, FREE, 100, 0.4, lay)[0]
    assert 2.5 < high.rms_um / low.rms_um < 4.5  # about the ratio of the noises (4); the weak prior bends it a little


def test_the_table_lists_every_layout(rows):
    text = design.table(list(rows.values()))
    assert all(name in text for name in rows) and "velocity change" in text
    assert np.isfinite([r.varying for r in rows.values()]).all()
