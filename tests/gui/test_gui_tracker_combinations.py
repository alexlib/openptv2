"""Every combination of the Tracking Parameters dialog works, in any order, on data with and without a trajectory ROI.

Three layers, all driving the real dialog model (``Tracking_Params``) and its real OK handler (``TrackHandler``):

A. the dialog (fast): all combinations of tracker, direction, postprocess, align_4cam, holistic rounds, shared correction, fast_3d
   switches, spatial consensus and corrective-pass settings (each set where the chosen tracker has it) are saved, the saved YAML resolves to what was chosen, re-opening the dialog
   shows it again, and no velocity limit is clobbered by switching (the combinations are applied one after the other on ONE experiment,
   in a scrambled order, as a user clicking around would).
B. the run (seconds): the YAML the dialog wrote drives a real tracking run on test_cavity (with the trajectory ROI that broke the legacy
   tracker): every tracker, in every order (A then B on the same store), links particles and does not eat the stored points.
C. (slow) every option combination that is meaningful for a tracker, run for real.
"""

import itertools
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

pytest.importorskip("traitsui")

from openptv2.gui.experiment import Experiment  # noqa: E402
from openptv2.gui.parameter_gui import TrackHandler, Tracking_Params  # noqa: E402
from openptv2.storage import RunStore, find_existing_store  # noqa: E402
from openptv2.tracking_setup import DIRECTIONS, TRACKERS, resolve_tracking_setup  # noqa: E402
from tests._support import find_test_data_root  # noqa: E402

CAVITY = find_test_data_root() / "test_cavity"
FIRST, LAST = 10001, 10003
#: keeps about half of the volume of test_cavity (x in mm); the polygon that used to break the legacy tracker
ROI = '{"point_rule": "all_points_inside", "combine_rule": "and", "xy_polygon": [[-80, 80], [0, 80], [0, -80], [-80, -80]]}'


#: the choices on the dialog itself; every other choice is an option of the chosen tracker (its generated form)
TOP = ("tracker", "direction", "align_4cam")


def _press_ok(exp, **choices):
    """Open the dialog on the experiment, choose the tracker, set the other traits on the dialog or on the
    chosen tracker's options form (a choice the tracker has no option for is not on screen and is skipped),
    press OK (the real handler writes the experiment)."""
    dialog = Tracking_Params(exp)
    if "tracker" in choices:
        dialog.tracker = choices["tracker"]
    for name, value in choices.items():
        if name in TOP:
            setattr(dialog, name, value)
        elif name in dialog.options.values():
            setattr(dialog.options, name, value)
    TrackHandler().closed(SimpleNamespace(object=dialog), is_ok=True)
    return dialog


def _shown(dialog, name):
    """What the dialog shows for a choice: on the dialog, or in the chosen tracker's options (None: not shown)."""
    return getattr(dialog, name) if name in TOP else dialog.options.values().get(name)


def _experiment(work: Path) -> Experiment:
    exp = Experiment()
    exp.populate_runs(work, active_yaml=work / "parameters_Run1.yaml")
    return exp


def _prepare(tmp_path: Path, roi: bool) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity not found")
    work = tmp_path / "cavity"
    work.mkdir()
    shutil.copytree(CAVITY / "img", work / "img")
    shutil.copytree(CAVITY / "cal", work / "cal")
    y = yaml.safe_load((CAVITY / "parameters_Run1.yaml").read_text())
    y.setdefault("pft_version", {})["Existing_Target"] = 0
    (work / "parameters_Run1.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    if roi:
        (work / "trajectory_roi.json").write_text(ROI)
    return work


# --------------------------------------------------------------------------------------------------------------------
# A. the dialog
# --------------------------------------------------------------------------------------------------------------------

DIALOG_SPACE = {
    "tracker": TRACKERS,
    "direction": DIRECTIONS,
    "postprocess": (True, False),
    "align_4cam": (False, True),
    "holistic_rounds": (0, 2),
    "shared_correction": (False, True),
    "epi_weight": (0.0, 0.5),
    "accel_gate": (False, True),
    "vfc_mode": ("off", "pre", "post", "both"),
    "corrective_passes": (0, 1, 2),
}


@pytest.mark.ci
def test_every_dialog_combination_is_saved_and_read_back(tmp_path):
    work = _prepare(tmp_path, roi=False)
    exp = _experiment(work)
    limits = {k: exp.pm.parameters["track"][k] for k in ("dvxmin", "dvxmax", "dvymin", "dvymax", "dvzmin", "dvzmax", "dacc", "angle")}
    combos = [dict(zip(DIALOG_SPACE, values)) for values in itertools.product(*DIALOG_SPACE.values())]
    random.Random(7).shuffle(combos)            # switch around, not in an orderly sweep: state must not leak from one save to the next
    failures = []
    for choice in combos:
        _press_ok(exp, **choice)
        track, plugins = exp.pm.parameters["track"], exp.pm.parameters["plugins"]
        seen = resolve_tracking_setup(track, plugins)
        saved = {
            "tracker": seen.tracker, "direction": seen.direction, "postprocess": seen.postprocess, "align_4cam": seen.align_4cam,
            "holistic_rounds": seen.holistic_rounds, "shared_correction": seen.shared_correction,
        }
        wanted = {k: choice[k] for k in saved}
        if choice["tracker"] != "two_phase":        # documented: the merged-blob loop and the shared correction run with two_phase only
            wanted["holistic_rounds"], wanted["shared_correction"] = 0, False
        else:                                       # two_phase has no postprocess switch: the YAML keeps what it had
            del wanted["postprocess"], saved["postprocess"]
        if saved != wanted:
            failures.append(f"saved {saved} != chosen {wanted}")
        if plugins.get("selected_tracking") != choice["tracker"]:
            failures.append(f"{choice['tracker']}: plugins.selected_tracking is {plugins.get('selected_tracking')!r}")
        if {k: track[k] for k in limits} != limits:
            failures.append(f"{choice}: the velocity limits changed: { {k: track[k] for k in limits} }")
        if choice["tracker"] == "two_phase" and track.get("vfc_mode", "off") != choice["vfc_mode"]:
            failures.append(f"{choice}: vfc_mode not saved")
        if choice["tracker"] != "two_phase" and track.get("corrective_passes", 0) != choice["corrective_passes"]:
            failures.append(f"{choice}: corrective_passes not saved")
        if choice["tracker"] == "fast_3d" and (track.get("epi_weight") != choice["epi_weight"] or track.get("accel_gate") != choice["accel_gate"]):
            failures.append(f"{choice}: the fast_3d switches were not saved")
        reopened = Tracking_Params(exp)         # what the user sees the next time
        shown = {k: _shown(reopened, k) for k in wanted if k in TOP or k in reopened.options.values()}
        if shown != {k: wanted[k] for k in shown}:
            failures.append(f"reopened dialog shows {shown}, chosen {wanted}")
        yaml.safe_dump(exp.pm.parameters)       # plain types only (no numpy scalars, no traits objects)
    assert not failures, f"{len(failures)} of {len(combos)} combinations failed, e.g.:\n" + "\n".join(failures[:8])


@pytest.mark.ci
def test_the_saved_yaml_of_every_tracker_reloads_into_the_same_choice(tmp_path):
    """The file on disk (not just the in-memory dict) carries the choice, so the batch run and the next GUI session see it."""
    work = _prepare(tmp_path, roi=False)
    exp = _experiment(work)
    for tracker, direction in itertools.product(TRACKERS, DIRECTIONS):
        _press_ok(exp, tracker=tracker, direction=direction, postprocess=False, align_4cam=True)
        y = yaml.safe_load((work / "parameters_Run1.yaml").read_text())
        seen = resolve_tracking_setup(y["track"], y["plugins"])
        assert (seen.tracker, seen.direction, seen.align_4cam) == (tracker, direction, True)
        if tracker != "two_phase":  # two_phase has no postprocess switch
            assert seen.postprocess is False


# --------------------------------------------------------------------------------------------------------------------
# B. the run
# --------------------------------------------------------------------------------------------------------------------


def _run(work: Path, mode: str, monkeypatch, **kw):
    from openptv2.batch.pyptv_batch import run_batch

    monkeypatch.chdir(work)
    run_batch(work / "parameters_Run1.yaml", FIRST, LAST, mode=mode, **kw)


def _rows(work: Path) -> int:
    """Particles of the first frame in the store (before any tracking there is no linkage yet)."""
    return len(RunStore(find_existing_store(work), mode="r").read_correspondences(FIRST)[0])


def _numbers(work: Path) -> tuple[int, int]:
    """(particles of the first frame in the store, particles of it with a successor)."""
    st = RunStore(find_existing_store(work), mode="r")
    rows = len(st.read_correspondences(FIRST)[0])
    _prev, nxt, _pos = st.read_linkage(FIRST, "ptv_is")
    return rows, int((np.asarray(nxt) >= 0).sum())


@pytest.fixture(scope="module", params=[True, False], ids=["with_roi", "no_roi"])
def sequenced(request, tmp_path_factory):
    """test_cavity with its sequence step done once (detection + matching); the tests copy it."""
    from openptv2.batch.pyptv_batch import run_batch

    work = _prepare(tmp_path_factory.mktemp("seq"), roi=request.param)
    import os

    old = os.getcwd()
    os.chdir(work)
    try:
        run_batch(work / "parameters_Run1.yaml", FIRST, LAST, mode="sequence")
    finally:
        os.chdir(old)
    return work, request.param


def _copy(work: Path, tmp_path: Path) -> Path:
    dest = tmp_path / "run"
    shutil.copytree(work, dest)
    return dest


#: at least this share of the particles of the first frame must find a successor (measured: 10 to 25 % on three frames)
MIN_LINKED = 0.03


@pytest.mark.ci
def test_a_chain_of_tracker_switches_through_the_dialog_keeps_linking(sequenced, tmp_path, monkeypatch):
    """The GUI sequence that failed: run one tracker, switch to another in the dialog, run again, ... on one store."""
    base, with_roi = sequenced
    work = _copy(base, tmp_path)
    exp = _experiment(work)
    rows0 = _rows(work)
    for tracker in ("two_phase", "trackcorr", "fast_3d", "trackcorr", "two_phase", "fast_3d"):
        _press_ok(exp, tracker=tracker)
        _run(work, "tracking", monkeypatch)                      # driven by the YAML the dialog wrote
        rows, linked = _numbers(work)
        assert rows >= 0.9 * rows0, f"after {tracker}: the store holds {rows} of {rows0} particles (the tracker ate them)"
        assert linked > MIN_LINKED * rows, f"{tracker} (roi={with_roi}): {linked} of {rows} particles linked"


@pytest.mark.parametrize("first,second", list(itertools.product(TRACKERS, TRACKERS)), ids=lambda t: t)
def test_every_ordered_pair_of_trackers_on_one_store(sequenced, tmp_path, monkeypatch, first, second):
    base, with_roi = sequenced
    work = _copy(base, tmp_path)
    rows0 = _rows(work)
    for tracker in (first, second):
        _run(work, "tracking", monkeypatch, tracking_plugin=tracker)
        rows, linked = _numbers(work)
        assert rows >= 0.9 * rows0
        assert linked > MIN_LINKED * rows, f"{first} then {second} (roi={with_roi}): {tracker} linked {linked} of {rows}"


# --------------------------------------------------------------------------------------------------------------------
# C. every option combination that means something for the tracker (slow)
# --------------------------------------------------------------------------------------------------------------------

RUN_SPACE = {
    "two_phase": {"direction": DIRECTIONS, "align_4cam": (False, True), "shared_correction": (False, True), "holistic_rounds": (0, 1)},
    "trackcorr": {"direction": DIRECTIONS, "postprocess": (True, False), "align_4cam": (False, True)},
    "fast_3d": {"direction": DIRECTIONS, "postprocess": (True, False), "align_4cam": (False, True), "epi_weight": (0.0, 0.5), "accel_gate": (False, True)},
}
RUN_CASES = [
    (tracker, dict(zip(space, values)))
    for tracker, space in RUN_SPACE.items()
    for values in itertools.product(*space.values())
]


@pytest.mark.slow
@pytest.mark.parametrize("tracker,options", RUN_CASES, ids=lambda v: v if isinstance(v, str) else "-".join(f"{k}={v[k]}" for k in v))
def test_every_meaningful_option_combination_runs_and_links(sequenced, tmp_path, monkeypatch, tracker, options):
    base, with_roi = sequenced
    work = _copy(base, tmp_path)
    exp = _experiment(work)
    rows0 = _rows(work)
    _press_ok(exp, tracker=tracker, **options)
    _run(work, "tracking", monkeypatch)
    rows, linked = _numbers(work)
    assert rows >= 0.9 * rows0
    assert linked > MIN_LINKED * rows, f"{tracker} {options} (roi={with_roi}): {linked} of {rows} linked"
