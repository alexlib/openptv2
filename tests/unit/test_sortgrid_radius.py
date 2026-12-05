"""sortgrid.radius: the calibration target's search radius, one default, and the check Sortgrid prints.

Calibration only; the particle images have their own radii (corrective pass, tracer self-cal).
docs/gui-parameters-guide.md, "Calibration parameters".
"""

import os
from pathlib import Path

import numpy as np
import pytest

from openptv2.calibration_diagnostics import check_sortgrid
from openptv2.config.parameter_defaults import (
    DEFAULT_SORTGRID,
    DEFAULT_SORTGRID_RADIUS,
    sortgrid_radius,
)
from openptv2.config.parameter_models import SortGridParams

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]


def test_one_default_everywhere():
    assert SortGridParams().radius == DEFAULT_SORTGRID["radius"] == DEFAULT_SORTGRID_RADIUS == 10
    assert sortgrid_radius({}) == 10
    assert sortgrid_radius({"sortgrid": None}) == 10
    assert sortgrid_radius({"sortgrid": {"radius": 0}}) == 10
    assert sortgrid_radius({"sortgrid": {"radius": 20}}) == 20


def test_the_calibration_dialog_shows_the_yaml_value_or_the_default():
    pytest.importorskip("traitsui")
    from openptv2.gui.parameter_gui import Calib_Params

    assert Calib_Params.class_traits()["sortgrid_radius"].default == DEFAULT_SORTGRID_RADIUS


def _grid(spacing=30.0, n=6):
    g = np.arange(n) * spacing
    return np.array([(x, y) for x in g for y in g])


def test_check_reports_spacing_and_dots_used_twice():
    dots = _grid()
    ok = check_sortgrid(dots, dots[:10], radius=10)
    assert ok.spacing == pytest.approx(30.0) and ok.reused == 0 and not ok.too_large
    assert ok.text(1) == "cam1: 10 points, dots 30 px apart"
    bad = check_sortgrid(dots, np.vstack([dots[:10], dots[:2]]), radius=20)
    assert bad.reused == 2 and bad.too_large
    assert bad.text(2).endswith("2 dot(s) used twice - lower the radius")
    assert check_sortgrid(dots[:1], dots[:1], radius=5).spacing is None


def _splitter_checks(radius):
    """Detection and sortgrid on test_splitter's calibration image with its converged cameras."""
    from skimage.io import imread
    from skimage.util import img_as_ubyte

    from openptv2.algorithms.sortgrid import read_calblock, sortgrid
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline import ptv

    base = ROOT / "test_data" / "test_splitter"
    if not base.exists():
        pytest.skip("test_splitter not found")
    cwd = os.getcwd()
    os.chdir(base)
    try:
        pm = ParameterManager()
        pm.from_yaml(base / "parameters_Run1.yaml")
        cpar, _spar, _vpar, _track, _tpar, cals, _epar = ptv.py_start_proc_c(pm)
        p = pm.parameters
        image = imread(p["cal_ori"]["img_cal_name"][0])
        views = [img_as_ubyte(v) for v in ptv.image_split(image, order=p["ptv"].get("splitter_order"))]
        if cpar.get_hp_flag():
            views = [ptv.preprocess_image(v.copy(), 1, cpar, 25) for v in views]
        dets, _ = ptv.py_detection_proc_c(pm.num_cams, views, p["ptv"], {"detect_plate": p["detect_plate"]})
        fix, nfix = read_calblock(p["cal_ori"]["fixp_name"])
        checks = []
        for c in range(pm.num_cams):
            pix = list(dets[c])
            got = [t for t in sortgrid(cals[c], cpar, nfix, fix, len(pix), radius, pix) if t.pnr != -999]
            checks.append(check_sortgrid(np.array([t.pos() for t in pix]), np.array([(t.x, t.y) for t in got]),
                                         radius))
        return checks
    finally:
        os.chdir(cwd)


def test_on_the_splitter_target_20_px_uses_dots_twice_and_10_does_not():
    # dots 33-38 px apart: 10 px is below half the spacing, 20 px above it
    tight, loose = _splitter_checks(10), _splitter_checks(20)
    assert all(c.reused == 0 and not c.too_large for c in tight)
    assert sum(c.reused for c in loose) > 0 and all(c.too_large for c in loose)
