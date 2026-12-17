"""Detection and correspondence as separate stages
(docs/plans/archive/2026-12-05-split-detection-correspondence.md)."""

import contextlib
import io
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from openptv2.storage import RunStore
from openptv2.storage.run_store import find_existing_store

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


def _cavity(tmp_path: Path, **sections) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    data = yaml.safe_load((CAVITY / "parameters_Run1.yaml").read_text())
    for name, values in sections.items():
        data.setdefault(name, {}).update(values)
    (work / "parameters_Run1.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return work / "parameters_Run1.yaml"


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _run(y: Path, **kw):
    from openptv2.batch.pyptv_batch import run_batch

    _quiet(run_batch, y, 10000, 10001, mode="sequence", **kw)
    return RunStore(find_existing_store(str(y)), mode="r")


def _check_rows(store, frame, n_cams=4):
    """Every per-point array is row-aligned, and every target points at a point that uses it."""
    pos, ids = store.read_correspondences(frame)
    assert len(store.read_rcm(frame)) == len(pos) == len(ids) > 0
    for cam in range(n_cams):
        tnr = np.asarray(store.root[f"targets/cam_{cam}/frame_{frame:06d}"])[:, 7].astype(int)
        used = np.asarray(ids)[:, cam]
        pointing = np.flatnonzero(tnr >= 0)
        assert all(used[tnr[row]] == row for row in pointing)
        assert set(pointing) == set(used[used >= 0])


@pytest.mark.parametrize("ptv", [{}, {"shared_pass": True, "light_check": True}], ids=["standard", "extras"])
def test_the_stored_arrays_are_aligned_after_every_option(tmp_path, ptv):
    store = _run(_cavity(tmp_path, ptv=ptv))
    for frame in (10000, 10001):
        _check_rows(store, frame)


def test_matching_stored_targets_gives_the_same_result_and_keeps_the_ray_miss(tmp_path):
    y = _cavity(tmp_path)
    first = _run(y)
    pos, ids = first.read_correspondences(10000)
    rcm = first.read_rcm(10000)
    pos, ids, rcm = np.array(pos), np.array(ids), np.array(rcm)
    data = yaml.safe_load(y.read_text())
    data.setdefault("pft_version", {})["Existing_Target"] = 1
    y.write_text(yaml.safe_dump(data, sort_keys=False))
    again = _run(y)
    assert np.array_equal(again.read_correspondences(10000)[0], pos)
    assert np.array_equal(again.read_correspondences(10000)[1], ids)
    assert np.array_equal(again.read_rcm(10000), rcm)


def test_matching_without_targets_names_the_missing_frames(tmp_path):
    from openptv2.pipeline.ptv import require_targets

    store = RunStore(tmp_path / "empty.zarr", mode="a")
    with pytest.raises(FileNotFoundError, match="run the detection stage first"):
        require_targets(store, [1, 2], 4)
