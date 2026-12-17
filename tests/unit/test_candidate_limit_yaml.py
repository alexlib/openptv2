"""The epipolar candidate limit is a YAML key, applied by every run.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decision 15:
``criteria.candidate_limit: 200`` (``null``: no limit). It used to be a
process-wide setting only (``set_candidate_limit``), so a GUI session or a
script that changed it changed every later run without the YAML saying so.
"""

import contextlib
import io
import shutil
import warnings
from pathlib import Path

import pytest
import yaml

from openptv2.algorithms.correspondences import get_candidate_limit, set_candidate_limit
from openptv2.config.parameter_models import CriteriaParams

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"

CRITERIA = {
    "X_lay": [-40.0, 40.0], "Zmin_lay": [-20.0, -20.0], "Zmax_lay": [20.0, 20.0],
    "eps0": 0.05, "cn": 0.02, "cnx": 0.02, "cny": 0.02, "csumg": 0.02, "corrmin": 33.0,
}


@pytest.fixture(autouse=True)
def _restore_limit():
    yield
    set_candidate_limit(200)


def test_the_yaml_key_is_validated():
    assert CriteriaParams().candidate_limit == 200
    assert CriteriaParams(candidate_limit=None).candidate_limit is None
    with pytest.raises(ValueError, match="candidate_limit"):
        CriteriaParams(candidate_limit=1)


def test_reading_the_criteria_applies_the_limit():
    from openptv2.pipeline.ptv import _populate_vpar

    _populate_vpar({**CRITERIA, "candidate_limit": 50})
    assert get_candidate_limit() == 50
    _populate_vpar({**CRITERIA, "candidate_limit": None})
    assert get_candidate_limit() is None
    set_candidate_limit(7)  # what a script did earlier in the process
    _populate_vpar(CRITERIA)  # a YAML without the key: the default, not the leftover
    assert get_candidate_limit() == 200


def test_a_batch_run_uses_its_yamls_limit(tmp_path):
    from openptv2.batch.pyptv_batch import run_batch

    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    y = work / "parameters_Run1.yaml"
    data = yaml.safe_load((CAVITY / "parameters_Run1.yaml").read_text())
    data["criteria"]["candidate_limit"] = None
    y.write_text(yaml.safe_dump(data, sort_keys=False))

    set_candidate_limit(7)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        run_batch(y, 10000, 10001, mode="sequence")
    assert get_candidate_limit() is None
