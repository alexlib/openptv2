"""The calibration-block weight sweep (openptv2.vsc.anchorshare): the simulated blocks and one case of the sweep."""

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.vsc import anchorshare as a
from openptv2.vsc import benchmark as b

pytestmark = pytest.mark.unit

SPLITTER = Path(__file__).resolve().parents[2] / "test_data" / "test_splitter" / "parameters_Run1.yaml"


@pytest.fixture(scope="module")
def setup():
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return b.experiment_setup(SPLITTER, [-12, 60, -11, 65, -20, 20])


def _ideal_px(setup, anchors):
    from openptv2.vsc.frame import _project

    return [np.linalg.norm(px - _project(xyz, [setup.rig.cals[c]], setup.rig.cpar)[:, 0], axis=1)
            for c, (xyz, px) in enumerate(anchors.per_camera())]


def test_an_ideal_block_reprojects_within_its_noise(setup):
    block = a.make_block(setup, setup.rig, "ideal", seed=0, noise_px=0.25)
    miss = np.concatenate(_ideal_px(setup, block))
    assert len(block.xyz) > 50
    assert np.median(miss) < 0.5  # noise 0.25 px per axis


def test_the_block_variants_do_what_their_names_say(setup):
    ideal = a.make_block(setup, setup.rig, "ideal", seed=0)
    small = a.make_block(setup, setup.rig, "16 points", seed=0)
    assert len(small.xyz) <= 16 < len(ideal.xyz)
    wrong = a.make_block(setup, setup.rig, "10 % wrong dots", seed=0)
    far_off = np.concatenate(_ideal_px(setup, wrong)) > 2.0  # wrong dots are moved by 3 px
    assert 0.05 < far_off.mean() < 0.15
    shifted = a.make_block(setup, setup.rig, "known z wrong by 1 mm", seed=0)
    realistic = a.make_block(setup, setup.rig, "realistic", seed=0)  # same points and plane errors, no shift
    np.testing.assert_allclose(shifted.xyz[:, 2] - realistic.xyz[:, 2], 1.0, atol=1e-9)
    np.testing.assert_allclose(shifted.xyz[:, :2], realistic.xyz[:, :2])


def test_one_case_of_the_sweep(setup):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = a.run_case(setup, "A", "drift", 0.5, "ideal", seed=0, shares=(0.05,), particles=600)
    methods = [r["method"] for r in rows]
    assert methods == ["start", "no block", "share 0.05"]
    err = {r["method"]: r["err3d"] for r in rows}
    assert err["share 0.05"] < err["start"]  # a good block and the tracers fix a camera drift
    for r in rows:
        assert np.isfinite([r["err3d"], r["nonrigid"], r["disparity"], r["block_px"], r["tracer_px"]]).all()
    text = a.table(rows)
    assert text.count("\n") == 2 and "drift 0.5" in text and "share 0.05" in text
