"""One source for a camera's calibration file: ``cal_ori.img_ori``, which the calibration GUI writes.

Processing used to read ``ptv.img_cal`` + ".ori" instead, so a YAML whose two keys name different files ran with
another calibration than the one it names in ``cal_ori`` (and than the GUI had just saved), without a word.
"""

from __future__ import annotations

import contextlib
import io
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from openptv2.algorithms.calibration import Calibration
from openptv2.config.parameter_manager import ParameterManager
from openptv2.pipeline.calibration import calibration_files
from openptv2.pipeline.ptv import py_start_proc_c

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity"
MOVE = np.array([25.0, 0.0, 0.0])


@pytest.fixture
def two_calibrations(tmp_path: Path) -> Path:
    """test_cavity with a second calibration folder ``new/`` (every camera moved by MOVE) named by cal_ori.img_ori,
    while ptv.img_cal still names ``cal/``."""
    shutil.copytree(CAVITY / "cal", tmp_path / "cal")
    (tmp_path / "new").mkdir()
    for n in range(1, 5):
        c = Calibration()
        c.from_file(str(tmp_path / "cal" / f"cam{n}.tif.ori"), str(tmp_path / "cal" / f"cam{n}.tif.addpar"))
        c.set_pos(np.asarray(c.get_pos(), float) + MOVE)
        c.write(str(tmp_path / "new" / f"cam{n}.tif.ori"), str(tmp_path / "new" / f"cam{n}.tif.addpar"))
    params = yaml.safe_load((CAVITY / "parameters_Run1.yaml").read_text())
    params["cal_ori"]["img_ori"] = [f"new/cam{n}.tif.ori" for n in range(1, 5)]
    assert params["ptv"]["img_cal"][0] == "cal/cam1.tif"
    (tmp_path / "parameters_Run1.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    return tmp_path


def _start(folder: Path):
    pm = ParameterManager()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pm.from_yaml(folder / "parameters_Run1.yaml")
        cals = py_start_proc_c(pm)[5]
    return pm, cals, out.getvalue()


def test_processing_reads_the_file_cal_ori_names(two_calibrations: Path) -> None:
    _pm, cals, _out = _start(two_calibrations)
    old = Calibration()
    old.from_file(str(two_calibrations / "cal" / "cam1.tif.ori"), str(two_calibrations / "cal" / "cam1.tif.addpar"))
    np.testing.assert_allclose(cals[0].get_pos(), np.asarray(old.get_pos()) + MOVE)


def test_a_different_file_in_ptv_img_cal_is_reported(two_calibrations: Path) -> None:
    _pm, _cals, out = _start(two_calibrations)
    assert "new/cam1.tif.ori" in out and "cal/cam1.tif.ori" in out and "ignored" in out


def test_no_report_when_both_keys_agree(tmp_path: Path) -> None:
    shutil.copytree(CAVITY / "cal", tmp_path / "cal")
    shutil.copy(CAVITY / "parameters_Run1.yaml", tmp_path / "parameters_Run1.yaml")
    _pm, _cals, out = _start(tmp_path)
    assert "ignored" not in out


def test_ptv_img_cal_is_used_when_cal_ori_names_no_file() -> None:
    params = {"ptv": {"img_cal": ["cal/cam1.tif", "cal/cam2.tif"]}, "cal_ori": {"img_ori": ["", None]}}
    assert calibration_files(params, 2) == [("cal/cam1.tif.ori", "cal/cam1.tif.addpar"),
                                            ("cal/cam2.tif.ori", "cal/cam2.tif.addpar")]


def test_cal_ori_names_the_files() -> None:
    params = {"ptv": {"img_cal": ["cal/cam1.tif"]}, "cal_ori": {"img_ori": ["new/cam1.tif.ori"]}}
    assert calibration_files(params, 1) == [("new/cam1.tif.ori", "new/cam1.tif.addpar")]


def test_run_log_records_the_files_processing_reads(two_calibrations: Path) -> None:
    from openptv2.pipeline.run_log import _calibration_files

    params = yaml.safe_load((two_calibrations / "parameters_Run1.yaml").read_text())
    files = _calibration_files(params, two_calibrations)
    assert two_calibrations / "new" / "cam1.tif.ori" in files
    assert two_calibrations / "cal" / "cam1.tif.ori" not in files
