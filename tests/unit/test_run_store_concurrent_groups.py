"""Worker processes that write the first array of a group at the same moment must not collide on creating the group.

``pyptv_batch_parallel`` runs frame chunks in processes; with 16 of them one chunk failed with "A group exists in store"
when writing ``rcm`` (the group was created by two processes at once).
"""

import multiprocessing as mp

import numpy as np
import pytest

from openptv2.storage import RunStore

pytestmark = pytest.mark.unit

PER_FRAME_GROUPS = ("rcm", "quality", "obs", "psigma")


def _write(args):
    path, frames = args
    st = RunStore(path, mode="a")
    for f in frames:
        st.write_rcm(f, np.full(5, f, dtype=np.float32))
        st.write_point_quality(f, np.full(5, 0.5, dtype=np.float32))
        st.write_observations(f, np.zeros((5, 2, 4), dtype=np.float32))
        st.write_point_sigma(f, np.ones(5, dtype=np.float32))


def test_concurrent_first_writes_of_the_per_frame_groups(tmp_path):
    path = tmp_path / "run.zarr"
    RunStore(path, mode="w")
    n_proc, per = 12, 6
    jobs = [(path, list(range(1 + k * per, 1 + (k + 1) * per))) for k in range(n_proc)]
    with mp.get_context("spawn").Pool(n_proc) as pool:
        pool.map(_write, jobs)
    st = RunStore(path, mode="r")
    for f in range(1, 1 + n_proc * per):
        assert np.array_equal(st.read_rcm(f), np.full(5, f, dtype=np.float32))


def _record(args):
    path, k = args
    RunStore(path, mode="a").record_plugin_run({"plugin": f"worker{k}", "stage": "sequence"})


def test_workers_recording_a_plugin_run_at_the_same_moment_do_not_fail(tmp_path):
    """Every parallel worker records its plugin run in ``meta/zarr.json``; on Windows two of them replacing it at
    once raised PermissionError and failed the whole chunk."""
    path = tmp_path / "run.zarr"
    RunStore(path, mode="w")
    with mp.get_context("spawn").Pool(6) as pool:
        pool.map(_record, [(path, k) for k in range(12)])
    assert RunStore(path, mode="r").read_plugin_runs()  # at least one survived; none raised


@pytest.mark.parametrize("how", ["record_plugin_run", "clear_matching", "clear_tracking_results"])
def test_the_meta_writes_survive_a_transient_permission_error(tmp_path, monkeypatch, how):
    """The Windows race, forced: the first two writes of the meta attributes fail with PermissionError."""
    import time

    store = RunStore(tmp_path / "run.zarr", mode="w")
    store.write_correspondences(1, np.zeros((1, 3)), np.zeros((1, 4), np.int32))
    if how == "clear_tracking_results":
        store.write_linkage(1, np.array([-1]), np.array([-1]), np.zeros((1, 3)))
    attrs_type = type(store.root["meta"].attrs)
    real_setitem, real_update = attrs_type.__setitem__, attrs_type.update
    failures = {"left": 2}

    def flaky(real):
        def wrapper(self, *a, **kw):
            if failures["left"] > 0:
                failures["left"] -= 1
                raise PermissionError(13, "Permission denied", "meta\\zarr.json")
            return real(self, *a, **kw)
        return wrapper

    monkeypatch.setattr(attrs_type, "__setitem__", flaky(real_setitem))
    monkeypatch.setattr(attrs_type, "update", flaky(real_update))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    if how == "record_plugin_run":
        store.record_plugin_run({"plugin": "x"})
        assert store.read_plugin_runs() == [{"plugin": "x"}]
    elif how == "clear_matching":
        assert store.clear_matching([1])
    else:
        assert store.clear_tracking_results()
    assert failures["left"] == 0  # both failures were hit and retried
