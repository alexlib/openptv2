"""A stage run removes the later stages' outputs it makes stale, and logs it.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decision 13: a sequence run
clears all linkage, the aligned positions and the trajectory cache (a sequence
rerun used to leave the old linkage, whose rows then pointed into the new
correspondences); a tracker clears its own linkage before writing (two_phase
wrote only the frames of its run, so a shorter rerun kept the old links of
the frames after it).
"""

import contextlib
import io
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.pipeline.run_log import read_run_log
from openptv2.storage import RunStore

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


def _cavity(tmp_path: Path) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    return work


def _batch(y: Path, first: int, last: int, **kwargs) -> None:
    from openptv2.batch.pyptv_batch import run_batch

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        run_batch(y, first, last, **kwargs)


def _cleared(work: Path) -> list[dict]:
    return [s for ln in read_run_log(work) if ln["event"] != "started"
            for s in ln.get("stages", []) if s["stage"] == "clear_stale"]


def test_a_sequence_run_clears_the_tracking_results(tmp_path):
    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    _batch(y, 10000, 10003, mode="both", tracking_plugin="trackcorr")
    store = RunStore(work / "res" / "run.zarr", mode="a")
    store.write_aligned_positions(10001, store.read_correspondences(10001, raw=True)[0])
    store.write_linkage(10001, np.array([-1]), np.array([-2]), np.zeros((1, 3)), name="other_tracker")
    assert store.has_linkage(10000) and store.linkage_names() == ["other_tracker", "ptv_is"]
    assert list(store.root["trajectories"].keys()) and list(store.root["traj"].keys())  # batch sealed
    del store

    _batch(y, 10000, 10003, mode="sequence")
    store = RunStore(work / "res" / "run.zarr", mode="r")
    assert store.linkage_names() == []
    assert not store.has_aligned_positions()
    assert not store.has_unified_table() and not list(store.root["trajectories"].keys())
    cleared = {name for entry in _cleared(work) for name in entry["cleared"]}
    # tracking results, and the matching of the frames whose particles are detected again
    assert {"linkage/ptv_is", "linkage/other_tracker", "correspondences_aligned", "correspondences"} <= cleared


def test_a_tracking_run_clears_its_own_linkage_only(tmp_path):
    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    _batch(y, 10000, 10003, mode="both", tracking_plugin="two_phase")
    store = RunStore(work / "res" / "run.zarr", mode="a")
    assert store.has_linkage(10003)
    store.write_linkage(10001, np.array([-1]), np.array([-2]), np.zeros((1, 3)), name="other_tracker")
    del store

    # a shorter run: the links of 10003 from the longer one must go
    _batch(y, 10000, 10002, mode="tracking", tracking_plugin="two_phase")
    store = RunStore(work / "res" / "run.zarr", mode="r")
    assert store.linkage_frames() == [10000, 10001, 10002]
    assert "other_tracker" in store.linkage_names()  # another tracker's linkage stays
    assert _cleared(work)[-1]["cleared"] == ["linkage/ptv_is"]


def test_a_fresh_store_logs_nothing_cleared(tmp_path):
    work = _cavity(tmp_path)
    _batch(work / "parameters_Run1.yaml", 10000, 10001, mode="both", tracking_plugin="trackcorr")
    assert _cleared(work) == []


def test_parallel_workers_do_not_clear_what_the_others_wrote(tmp_path):
    from openptv2.batch import pyptv_batch_parallel

    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    _batch(y, 10000, 10003, mode="both", tracking_plugin="trackcorr")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pyptv_batch_parallel.main(y, 10000, 10003, n_processes=2, mode="sequence")
    store = RunStore(work / "res" / "run.zarr", mode="r")
    assert store.linkage_names() == []
    assert all(store.has_correspondences(f) for f in range(10000, 10004))
    assert len(_cleared(work)) == 1  # once, by the parent
