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
