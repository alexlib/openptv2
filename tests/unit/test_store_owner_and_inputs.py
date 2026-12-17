"""A run warns before writing over another YAML's store; tracking needs correspondences.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 4 and 6:

- Two YAMLs may name one store; a run whose store was last written by another
  YAML warns, naming it, and logs it (the YAML is identified by its path seen
  from the store, so moving the experiment folder changes nothing).
- A tracking run whose store lacks the correspondences of its frames stops,
  naming the frames, instead of tracking nothing.
- ``input.store``: a YAML's tracking starts from another store's sequence
  results, copied into its own store first; the input store is never written,
  and the YAML's own sequence step is refused.
"""

import contextlib
import io
import shutil
import warnings
from pathlib import Path

import pytest
import yaml

from openptv2.pipeline.run_log import StoreOverwriteWarning, read_run_log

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


def _second_yaml(work: Path, name: str = "parameters_Run2.yaml", **sections) -> Path:
    data = yaml.safe_load((work / "parameters_Run1.yaml").read_text())
    for key, value in sections.items():
        data.setdefault(key, {}).update(value)
    y = work / name
    y.write_text(yaml.safe_dump(data, sort_keys=False))
    return y


def _batch(y: Path, first: int, last: int, **kwargs) -> list[str]:
    """Run batch quietly; the StoreOverwriteWarnings it gave."""
    from openptv2.batch.pyptv_batch import run_batch

    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        run_batch(y, first, last, **kwargs)
    return [str(w.message) for w in caught if issubclass(w.category, StoreOverwriteWarning)]


def _batch_error(y: Path, first: int, last: int, **kwargs) -> str:
    from openptv2.batch.pyptv_batch import ProcessingError

    with pytest.raises(ProcessingError) as err, contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _batch(y, first, last, **kwargs)
    return str(err.value)


# -- decision 4: writing over another YAML's store ---------------------------------


def test_a_run_over_another_yamls_store_warns_and_logs_it(tmp_path):
    work = _cavity(tmp_path)
    run1 = work / "parameters_Run1.yaml"
    run2 = _second_yaml(work)  # no output.store: the same res/run.zarr
    assert _batch(run1, 10000, 10001, mode="sequence") == []

    (warning,) = _batch(run2, 10000, 10001, mode="sequence")
    assert "parameters_Run1.yaml" in warning and "parameters_Run2.yaml" in warning
    started = [ln for ln in read_run_log(work) if ln["event"] == "started"]
    assert started[0]["store_written_by"] is None
    assert Path(started[1]["store_written_by"]["yaml"]).name == "parameters_Run1.yaml"
    assert started[1]["store_written_by"]["run_id"] == started[0]["run_id"]

    # the store is now Run2's: running it again is quiet
    assert _batch(run2, 10000, 10001, mode="sequence") == []


def test_moving_the_experiment_folder_is_not_another_yaml(tmp_path):
    work = _cavity(tmp_path)
    _batch(work / "parameters_Run1.yaml", 10000, 10001, mode="sequence")
    moved = tmp_path / "synced_elsewhere"
    shutil.copytree(work, moved)
    assert _batch(moved / "parameters_Run1.yaml", 10000, 10001, mode="sequence") == []


def test_yamls_with_their_own_stores_never_warn(tmp_path):
    work = _cavity(tmp_path)
    run2 = _second_yaml(work, output={"store": "res/run2.zarr"})
    assert _batch(work / "parameters_Run1.yaml", 10000, 10001, mode="sequence") == []
    assert _batch(run2, 10000, 10001, mode="sequence") == []


# -- decision 6: tracking needs correspondences -------------------------------------


def test_tracking_a_store_without_correspondences_stops(tmp_path):
    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    message = _batch_error(y, 10000, 10002, mode="tracking", output="new.zarr")
    assert "new.zarr does not exist" in message and "sequence step" in message
    started, failed = read_run_log(work)
    assert failed["event"] == "failed" and "MissingCorrespondencesError" in failed["error"]


def test_the_missing_frames_are_named(tmp_path):
    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    _batch(y, 10000, 10001, mode="sequence")
    message = _batch_error(y, 10000, 10003, mode="tracking")
    assert "no correspondences for frames 10002-10003" in message
    assert "parameters_Run1.yaml" in message
    from openptv2.storage import RunStore

    assert RunStore(work / "res" / "run.zarr", mode="r").linkage_names() == []  # nothing tracked


# -- input.store ----------------------------------------------------------------------


def _store_files(store: Path) -> dict[str, bytes]:
    return {p.relative_to(store).as_posix(): p.read_bytes() for p in sorted(store.rglob("*")) if p.is_file()}


def test_input_store_tracks_another_stores_sequence_results(tmp_path):
    from openptv2.storage import RunStore

    work = _cavity(tmp_path)
    run1 = work / "parameters_Run1.yaml"
    _batch(run1, 10000, 10003, mode="both", tracking_plugin="trackcorr")
    shared = work / "res" / "run.zarr"
    before = _store_files(shared)

    run2 = _second_yaml(work, output={"store": "res/run2.zarr"}, input={"store": "res/run.zarr"})
    assert _batch(run2, 10000, 10003, mode="tracking", tracking_plugin="fast_3d") == []

    assert _store_files(shared) == before  # the input store is only read
    own = RunStore(work / "res" / "run2.zarr", mode="r")
    src = RunStore(shared, mode="r")
    for f in range(10000, 10004):
        pos, ids = own.read_correspondences(f, raw=True)
        pos0, ids0 = src.read_correspondences(f, raw=True)
        assert (pos == pos0).all() and (ids == ids0).all()
        assert own.has_linkage(f)
    runs = own.read_plugin_runs()
    assert [(r["stage"], bool(r.get("from_input_store"))) for r in runs] == [
        ("detection", True), ("correspondence", True), ("tracking", True), ("tracking", False)]
    assert runs[-1]["plugin"] == "fast_3d" and runs[-1]["input_store"] == str(shared)
    started = read_run_log(work)[-2]
    assert started["input_store"] == "res/run.zarr" and started["store"] == "res/run2.zarr"

    # again: the copy is made afresh, no warning, the same links
    links = {f: own.read_linkage(f) for f in range(10000, 10004)}
    assert _batch(run2, 10000, 10003, mode="tracking", tracking_plugin="fast_3d") == []
    again = RunStore(work / "res" / "run2.zarr", mode="r")
    for f, (prev, nxt, *_rest) in links.items():
        p2, n2, *_ = again.read_linkage(f)
        assert (prev == p2).all() and (nxt == n2).all()


def test_a_yaml_with_input_store_runs_no_sequence_step(tmp_path):
    work = _cavity(tmp_path)
    run2 = _second_yaml(work, output={"store": "res/run2.zarr"}, input={"store": "res/run.zarr"})
    message = _batch_error(run2, 10000, 10001, mode="both")
    assert "input.store" in message and "--mode tracking" in message
    assert not (work / "res" / "run2.zarr").exists()


def test_an_input_store_that_lacks_the_frames_stops(tmp_path):
    work = _cavity(tmp_path)
    _batch(work / "parameters_Run1.yaml", 10000, 10001, mode="sequence")
    run2 = _second_yaml(work, output={"store": "res/run2.zarr"}, input={"store": "res/run.zarr"})
    message = _batch_error(run2, 10000, 10003, mode="tracking")
    assert "10002-10003" in message and "run.zarr" in message
    assert not (work / "res" / "run2.zarr").exists()


def test_input_store_naming_the_output_store_is_no_input_store(tmp_path):
    from openptv2.storage.run_store import input_store

    y = tmp_path / "parameters_Run1.yaml"
    y.write_text(yaml.safe_dump({"output": {"store": "res/a.zarr"}, "input": {"store": "res/a.zarr"}}))
    assert input_store(y) is None
    y.write_text(yaml.safe_dump({"output": {"store": "res/a.zarr"}, "input": {"store": "res/b.zarr"}}))
    assert input_store(y) == tmp_path / "res" / "b.zarr"
    y.write_text(yaml.safe_dump({"input": {"store": "res/b"}}))
    with pytest.raises(ValueError, match="input.store"):
        input_store(y)


def test_a_failed_copy_leaves_the_store_as_it_was(tmp_path, monkeypatch):
    import numpy as np

    from openptv2.storage import RunStore
    from openptv2.storage import run_store as rs

    src = RunStore(tmp_path / "src.zarr", mode="w")
    src.write_correspondences(1, np.ones((2, 3)), np.zeros((2, 2), int))
    dst = RunStore(tmp_path / "dst.zarr", mode="w")
    dst.write_correspondences(1, np.zeros((5, 3)), np.zeros((5, 2), int))
    before = _store_files(tmp_path / "dst.zarr")

    real = Path.rename

    def failing(self, target):
        if self.name == ".dst.zarr.seeding":  # the copy can't be swapped in
            raise OSError("disk full")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(OSError, match="disk full"):
        rs.seed_store(tmp_path / "src.zarr", tmp_path / "dst.zarr")
    monkeypatch.undo()
    assert _store_files(tmp_path / "dst.zarr") == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dst.zarr", "src.zarr"]

    seeded = rs.seed_store(tmp_path / "src.zarr", tmp_path / "dst.zarr")
    assert seeded["store"] == str(tmp_path / "src.zarr")
    assert RunStore(tmp_path / "dst.zarr", mode="r").read_correspondences(1, raw=True)[0].shape == (2, 3)
