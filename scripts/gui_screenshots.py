"""Render the parameter dialogs off-screen into docs/images/gui/, for docs/gui-parameters-guide.md.

    uv run python scripts/gui_screenshots.py [out_dir]

Works without a display (Qt offscreen). Uses a scratch copy of test_data/test_cavity_small
with its sequence step run, so "Suggest from my data" has something to measure. Rerun it
after changing a dialog or a plugin's declared options.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ETS_TOOLKIT", "qt")

ROOT = Path(__file__).resolve().parents[1]
CAVITY = ROOT / "test_data" / "test_cavity_small"


def _scratch() -> Path:
    work = Path(tempfile.mkdtemp(prefix="gui_shots_")) / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    from openptv2.batch.pyptv_batch import run_batch

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        run_batch(work / "parameters_Run1.yaml", 10000, 10004, mode="sequence")
    return work / "parameters_Run1.yaml"


def main(out: Path) -> None:
    from pyface.qt import QtGui

    from openptv2.config.experiment import Experiment
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.gui.parameter_gui import Calib_Params, Main_Params, Tracking_Params

    out.mkdir(parents=True, exist_ok=True)
    y = _scratch()
    os.chdir(y.parent)
    pm = ParameterManager()
    pm.from_yaml(y)
    exp = Experiment(pm=pm)
    app = QtGui.QApplication.instance() or QtGui.QApplication([])

    def settle(ui):
        for _ in range(6):
            app.processEvents()
        ui.control.adjustSize()
        for _ in range(6):
            app.processEvents()

    def shot(ui, name):
        settle(ui)
        ui.control.grab().save(str(out / name))
        print("wrote", out / name)

    def tabs(ui):
        return ui.control.findChildren(QtGui.QTabWidget)

    def select(ui, text):
        for t in tabs(ui):
            for i in range(t.count()):
                if t.tabText(i) == text:
                    t.setCurrentIndex(i)
                    return
        raise ValueError(f"no tab {text!r}")

    # Tracking parameters: each tracker, each options tab
    tp = Tracking_Params(exp)
    ui = tp.edit_traits(kind="live")
    shot(ui, "tracking_two_phase.png")
    select(ui, "Overlapping particles")
    shot(ui, "tracking_two_phase_overlapping.png")
    select(ui, "Spatial consensus")
    shot(ui, "tracking_two_phase_consensus.png")
    select(ui, "Ghost points and confirmation")
    shot(ui, "tracking_two_phase_ghosts.png")
    tp.tracker = "fast_3d"
    shot(ui, "tracking_fast_3d.png")
    select(ui, "Corrective pass")
    shot(ui, "tracking_fast_3d_corrective.png")
    tp.tracker = "trackcorr"
    shot(ui, "tracking_trackcorr.png")
    tp.suggest = True  # fires the button
    shot(ui, "tracking_suggest.png")
    ui.dispose()

    # Main parameters: the tabs
    mp = Main_Params(exp)
    ui = mp.edit_traits(kind="live")
    for tab, name in (("General", "main_general.png"), ("Particle recognition", "main_particle_recognition.png"),
                      ("Sequence", "main_sequence_standard.png"), ("Observation Volume", "main_volume.png"),
                      ("Criteria for correspondences", "main_criteria.png")):
        select(ui, tab)
        shot(ui, name)
    select(ui, "Sequence")
    mp.sequence_method = "bubble_sequence"
    shot(ui, "main_sequence_bubble.png")
    ui.dispose()

    # Calibration parameters: the tabs
    cp = Calib_Params(exp)
    ui = cp.edit_traits(view="Calib_Params_View", kind="live")
    for tab, name in (("Images Data", "cal_images.png"), ("Calibration Data Detection", "cal_detection.png"),
                      ("Manual pre-orientation", "cal_manual.png"),
                      ("Calibration Orientation Param.", "cal_orientation.png"),
                      ("Dumbbell calibration parameters", "cal_dumbbell.png"),
                      ("Shaking calibration parameters", "cal_shaking.png")):
        select(ui, tab)
        shot(ui, name)
    ui.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "images" / "gui")
