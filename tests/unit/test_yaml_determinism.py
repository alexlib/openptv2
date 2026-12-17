"""Identical YAMLs give identical stores: twice in a row, and serial vs parallel.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decision 14: apart from the run
records and timestamps, a store is a function of its YAML (and the images and
calibration it names). A difference is a bug. Checked on test_cavity_small,
the sequence step and the three kept trackers.

Stores are compared through what they hold per frame (targets,
correspondences, ray-convergence miss, linkage, ghost probabilities) and the
trajectory cache, not file by file: the linkage block files carry a
generation number that a rerun increments.
"""

import contextlib
import io
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.storage import RunStore

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"
FIRST, LAST = 10000, 10003
TRACKERS = ("two_phase", "trackcorr", "fast_3d")


def _cavity(tmp_path: Path, name: str) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / name
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    return work


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _serial(work: Path, tracker: str) -> None:
    from openptv2.batch.pyptv_batch import run_batch

    _quiet(run_batch, work / "parameters_Run1.yaml", FIRST, LAST, mode="both", tracking_plugin=tracker)


def _parallel(work: Path, tracker: str) -> None:
    from openptv2.batch import pyptv_batch_parallel

    _quiet(pyptv_batch_parallel.main, work / "parameters_Run1.yaml", FIRST, LAST,
           n_processes=2, mode="both", tracking_plugin=tracker)


def _content(work: Path) -> dict[str, np.ndarray]:
    store = RunStore(work / "res" / "run.zarr", mode="r")
    out: dict[str, np.ndarray] = {}
    frames = range(FIRST, LAST + 1)
    for cam in store.target_cameras():
        for f in frames:
            out[f"targets/{cam}/{f}"] = np.asarray(store.root[f"targets/cam_{cam}/frame_{f:06d}"])
    for f in frames:
        pos, ids = store.read_correspondences(f, raw=True)
        out[f"corr/{f}"] = np.hstack([pos, ids])
        for name, value in (("rcm", store.read_rcm(f)), ("quality", store.read_point_quality(f))):
            if value is not None:
                out[f"{name}/{f}"] = np.asarray(value)
        for link in store.linkage_names():
            out[f"linkage/{link}/{f}"] = np.hstack([np.c_[a] if a.ndim == 1 else a
                                                    for a in store.read_linkage(f, link)])
    if store.sealed:
        for key, value in store.trajectories().items():
            out[f"trajectories/{key}"] = np.asarray(value)
    return out


def _assert_same(a: dict, b: dict) -> None:
    assert sorted(a) == sorted(b)
    different = [k for k in a if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k], equal_nan=True)]
    assert different == []


@pytest.mark.parametrize("tracker", TRACKERS)
def test_the_same_run_twice_gives_the_same_store(tmp_path, tracker):
    work = _cavity(tmp_path, "cavity")
    _serial(work, tracker)
    first = _content(work)
    assert any(k.startswith("linkage/ptv_is/") for k in first)
    _serial(work, tracker)
    _assert_same(first, _content(work))


@pytest.mark.parametrize("tracker", TRACKERS)
def test_serial_and_parallel_give_the_same_store(tmp_path, tracker):
    serial, parallel = _cavity(tmp_path, "serial"), _cavity(tmp_path, "parallel")
    _serial(serial, tracker)
    _parallel(parallel, tracker)
    _assert_same(_content(serial), _content(parallel))
