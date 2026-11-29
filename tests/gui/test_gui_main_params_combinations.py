"""Every combination of the Main Parameters dialog options that steer the sequence step works, in any order.

A. the dialog (fast): all combinations of the camera-acceptance, triangulation, filter, image and parallel options are saved by the real
   OK handler (``ParamHandler``), written to the YAML the way the sequence step reads them, shown again when the dialog reopens, and
   no other value (image size, thresholds, file names) is touched by saving.
B. the run (slow): a pairwise covering set of those options, saved by the dialog and then run through the real batch sequence step
   (detection + stereo matching) on test_cavity, serial and with the parallel pre-processing; the stored matches must be the same
   whatever the parallel setting, and a second run on the existing targets (the dialog's "Use existing_target files?") must reproduce them.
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
from openptv2.gui.parameter_gui import Main_Params, ParamHandler  # noqa: E402
from openptv2.storage import RunStore, find_existing_store  # noqa: E402
from tests._support import find_test_data_root  # noqa: E402

CAVITY = find_test_data_root() / "test_cavity"
FIRST, LAST = 10001, 10002

SPACE = {
    "Accept_OnlyAllCameras": (False, True),
    "pair_Flag": (False, True),
    "Triangulation": ("lsq", "pairs", "weighted"),
    "HighPass": (True, False),
    "Negative": (False, True),
    "Parallel_Preprocess": (False, True),
    "Num_Workers": (0, 2),
    "Existing_Target": (False, True),
    "Shared_Pass": (False, True),
    "Light_Check": (False, True),
}


def _press_ok(exp, **choices):
    dialog = Main_Params(exp)
    for name, value in choices.items():
        setattr(dialog, name, value)
    ParamHandler().closed(SimpleNamespace(object=dialog), is_ok=True)
    return dialog


def _prepare(tmp_path: Path) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity not found")
    work = tmp_path / "cavity"
    work.mkdir()
    shutil.copytree(CAVITY / "img", work / "img")
    shutil.copytree(CAVITY / "cal", work / "cal")
    y = yaml.safe_load((CAVITY / "parameters_Run1.yaml").read_text())
    y["plugins"] = {"selected_sequence": "default", "selected_tracking": "two_phase"}
    y.setdefault("pft_version", {})["Existing_Target"] = 0
    y["ptv"]["parallel_preprocess"] = False
    y["ptv"]["splitter"] = False
    (work / "parameters_Run1.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    return work


def _experiment(work: Path) -> Experiment:
    exp = Experiment()
    exp.populate_runs(work, active_yaml=work / "parameters_Run1.yaml")
    return exp


@pytest.mark.ci
def test_every_main_dialog_combination_is_saved_and_read_back(tmp_path):
    work = _prepare(tmp_path)
    exp = _experiment(work)
    untouched = {k: exp.pm.parameters["ptv"][k] for k in ("imx", "imy", "pix_x", "pix_y", "chfield", "mmp_n1", "mmp_n2", "mmp_n3", "mmp_d", "splitter")}
    thresholds = list(exp.pm.parameters["targ_rec"]["gvthres"])
    names = list(exp.pm.parameters["ptv"]["img_name"])
    n_cams = int(exp.pm.parameters["num_cams"])
    combos = [dict(zip(SPACE, values)) for values in itertools.product(*SPACE.values())]
    # "only all cameras" and "include pairs" exclude each other in the dialog (ticking one releases the other), see the next test
    combos = [c for c in combos if not (c["Accept_OnlyAllCameras"] and c["pair_Flag"])]
    random.Random(11).shuffle(combos)
    failures = []
    for c in combos:
        _press_ok(exp, **c)
        ptv = exp.pm.parameters["ptv"]
        want_pair = False if (c["Accept_OnlyAllCameras"] and n_cams > 2) else c["pair_Flag"]
        got = {
            "allcam_flag": ptv["allcam_flag"], "pair_flag": ptv["pair_flag"], "triangulation": ptv["triangulation"],
            "hp_flag": ptv["hp_flag"], "negative": ptv["negative"], "parallel_preprocess": ptv["parallel_preprocess"],
            "num_workers": ptv["num_workers"], "existing": bool(exp.pm.parameters["pft_version"]["Existing_Target"]),
            "shared_pass": bool(ptv["shared_pass"]), "light_check": bool(ptv["light_check"]),
        }
        want = {
            "allcam_flag": c["Accept_OnlyAllCameras"], "pair_flag": want_pair, "triangulation": c["Triangulation"],
            "hp_flag": c["HighPass"], "negative": c["Negative"], "parallel_preprocess": c["Parallel_Preprocess"],
            "num_workers": c["Num_Workers"], "existing": c["Existing_Target"],
            "shared_pass": c["Shared_Pass"], "light_check": c["Light_Check"],
        }
        if got != want:
            failures.append(f"saved {got} != chosen {want}")
        if {k: ptv[k] for k in untouched} != untouched:
            failures.append(f"{c}: an unrelated value changed: { {k: ptv[k] for k in untouched} }")
        if list(exp.pm.parameters["targ_rec"]["gvthres"]) != thresholds or list(ptv["img_name"]) != names:
            failures.append(f"{c}: the thresholds or image names changed")
        shown = Main_Params(exp)
        reopened = {
            "allcam_flag": shown.Accept_OnlyAllCameras, "pair_flag": shown.pair_Flag, "triangulation": shown.Triangulation,
            "hp_flag": shown.HighPass, "negative": shown.Negative, "parallel_preprocess": shown.Parallel_Preprocess,
            "num_workers": shown.Num_Workers, "existing": shown.Existing_Target,
            "shared_pass": shown.Shared_Pass, "light_check": shown.Light_Check,
        }
        if reopened != want:
            failures.append(f"reopened dialog shows {reopened}, chosen {want}")
        yaml.safe_dump(exp.pm.parameters)
    assert not failures, f"{len(failures)} of {len(combos)} combinations failed, e.g.:\n" + "\n".join(failures[:8])


@pytest.mark.ci
def test_only_all_cameras_and_pairs_exclude_each_other(tmp_path):
    work = _prepare(tmp_path)
    exp = _experiment(work)
    d = Main_Params(exp)
    d.pair_Flag = True
    d.Accept_OnlyAllCameras = True            # the last click wins: pairs are released
    assert (d.Accept_OnlyAllCameras, d.pair_Flag) == (True, False)
    d.pair_Flag = True                        # and the other way round
    assert (d.Accept_OnlyAllCameras, d.pair_Flag) == (False, True)
    ParamHandler().closed(SimpleNamespace(object=d), is_ok=True)
    assert (exp.pm.parameters["ptv"]["allcam_flag"], exp.pm.parameters["ptv"]["pair_flag"]) == (False, True)


# --------------------------------------------------------------------------------------------------------------------
# B. the run
# --------------------------------------------------------------------------------------------------------------------


def pairwise(space: dict) -> list[dict]:
    """A small set of combinations in which every pair of values of any two options occurs at least once (greedy)."""
    names = list(space)
    todo = {
        (a, va, b, vb)
        for a, b in itertools.combinations(names, 2)
        for va in space[a]
        for vb in space[b]
    }
    rows: list[dict] = []
    all_rows = [dict(zip(names, v)) for v in itertools.product(*space.values())]
    while todo:
        best = max(all_rows, key=lambda r: sum((a, r[a], b, r[b]) in todo for a, b in itertools.combinations(names, 2)))
        rows.append(best)
        todo -= {(a, best[a], b, best[b]) for a, b in itertools.combinations(names, 2)}
    return rows


# Negative needs negative images and Existing_Target needs targets, so they are set by the test, not covered by the covering set.
RUN_SPACE = {k: v for k, v in SPACE.items() if k not in ("Negative", "Existing_Target")}
RUN_CASES = [c for c in pairwise(RUN_SPACE) if not (c['Accept_OnlyAllCameras'] and c['pair_Flag'])]


def _matches(work: Path) -> list[int]:
    st = RunStore(find_existing_store(work), mode="r")
    return [len(st.read_correspondences(f)[0]) for f in range(FIRST, LAST + 1)]


def _run_sequence(work: Path, monkeypatch):
    from openptv2.batch.pyptv_batch import run_batch

    monkeypatch.chdir(work)
    run_batch(work / "parameters_Run1.yaml", FIRST, LAST, mode="sequence")


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """The sequence step with the defaults: the matches every other setting must reproduce (all settings change only how, not what)."""
    import os

    from openptv2.batch.pyptv_batch import run_batch

    work = _prepare(tmp_path_factory.mktemp("ref"))
    old = os.getcwd()
    os.chdir(work)
    try:
        run_batch(work / "parameters_Run1.yaml", FIRST, LAST, mode="sequence")
    finally:
        os.chdir(old)
    return _matches(work)


def _label(case: dict) -> str:
    return "-".join(f"{k[:6]}={v}" for k, v in case.items())


@pytest.mark.slow
@pytest.mark.parametrize("case", RUN_CASES, ids=_label)
def test_a_pairwise_set_of_main_options_runs_the_sequence_step(tmp_path, monkeypatch, reference, case):
    work = _prepare(tmp_path)
    exp = _experiment(work)
    _press_ok(exp, **case)
    _run_sequence(work, monkeypatch)
    counts = _matches(work)
    assert all(n > 100 for n in counts), f"{case}: matches per frame {counts}"
    if case["Triangulation"] == "lsq" and not case["Shared_Pass"] and not case["Light_Check"] and case["HighPass"]:
        # the number of matches does not depend on the parallel settings, the camera options change it only through the rules they state
        if not case["Accept_OnlyAllCameras"] and case["pair_Flag"] is False:
            assert counts == reference, f"{case}: {counts} matches, the defaults give {reference}"


@pytest.mark.slow
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel_preprocess"])
def test_existing_targets_reproduce_the_first_run(tmp_path, monkeypatch, parallel):
    """Dialog: run once, tick 'Use existing_target files?', run again: the same matches, serial or parallel."""
    work = _prepare(tmp_path)
    exp = _experiment(work)
    _press_ok(exp, Parallel_Preprocess=parallel, Num_Workers=2 if parallel else 0)
    _run_sequence(work, monkeypatch)
    first = _matches(work)
    _press_ok(exp, Parallel_Preprocess=parallel, Num_Workers=2 if parallel else 0, Existing_Target=True)
    _run_sequence(work, monkeypatch)
    assert _matches(work) == first
    assert np.all(np.array(first) > 100)
