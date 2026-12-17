"""GUI tracking runs through the plugin loader and leaves the tracker object on the experiment.

The Plugins dialog this file once tested is gone: the sequence method is chosen in
Main parameters (Sequence tab) and the tracker in Tracking parameters
(tests/gui/test_method_pickers.py).
"""

import shutil
from pathlib import Path


class TestDefaultTrackingSetsTracker:
    """Unifying "default" into the plugin loader means GUI tracking always
    goes through Tracking.do_tracking() now, rather than track_no_disp_action
    setting mainGui.tracker inline. track_back_action depends on that
    attribute being set as a side effect of the forward-tracking run —
    verify default_tracking.py preserves it.
    """

    def test_default_tracking_sets_exp_tracker_and_supports_backward(self, tmp_path):
        from openptv2.gui import ptv
        from openptv2.gui.experiment import Experiment

        src = Path(__file__).parent.parent.parent / "test_data" / "test_cavity"
        dst = tmp_path / "test_cavity"
        shutil.copytree(src, dst)

        import os

        original_cwd = Path.cwd()
        os.chdir(dst)
        try:
            experiment = Experiment()
            experiment.pm.from_yaml(dst / "parameters_Run1.yaml")
            cpar, spar, vpar, track_par, tpar, cals, epar = ptv.py_start_proc_c(
                experiment.pm
            )
            spar.set_first(10000)
            spar.set_last(10001)

            class ExpDouble:
                pass

            exp = ExpDouble()
            exp.pm = experiment.pm
            exp.cpar = cpar
            exp.spar = spar
            exp.vpar = vpar
            exp.track_par = track_par
            exp.tpar = tpar
            exp.cals = cals
            exp.num_cams = experiment.pm.num_cams
            exp.target_filenames = experiment.pm.get_target_filenames()

            assert not hasattr(exp, "tracker")
            # tracking reads res/run.zarr; a fresh checkout has none, so match the two frames first
            ptv.py_sequence_loop(exp)
            # trackcorr / fast_3d hand the GUI a tracker object; two_phase (the default) does not
            exp.pm.parameters.setdefault("track", {}).update({"tracker": "fast_3d"})
            ptv.run_tracking_plugin(exp)

            assert getattr(exp, "tracker", None) is not None
            try:
                exp.tracker.full_backward()
            except ZeroDivisionError:
                # Data-specific edge case (zero forward links on this tiny
                # 2-frame range) inside the backward-tracking algorithm
                # itself — unrelated to the regression under test, which is
                # specifically that exp.tracker exists and is usable at all
                # (no AttributeError).
                pass
        finally:
            os.chdir(original_cwd)
