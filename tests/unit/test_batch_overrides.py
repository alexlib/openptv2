"""Batch writes its command-line overrides into the YAML before the run.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 5-7: values that
differ from the YAML are written into it first (once, by the parent process),
so the file describes the results it last produced; the run log keeps each
changed key's old and new value and the file's previous text. ``--output``
names ``output.store`` (no copy any more); ``--track3d`` means
``--tracker fast_3d``.
"""

import contextlib
import hashlib
import io
import os
import shutil
import sys
import warnings
from pathlib import Path

import pytest
import yaml

from openptv2.config.overrides import (
    YamlNotWritableError,
    output_store_value,
    write_overrides,
)
from openptv2.pipeline.run_log import read_run_log

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


def _yaml(folder: Path, **extra) -> Path:
    data = {
        "num_cams": 2,
        "plugins": {"selected_tracking": "default", "selected_detection": "default",
                    "selected_correspondence": "default"},
        "sequence": {"base_name": ["img/cam1.%d", "img/cam2.%d"], "first": 1, "last": 9},
        "track": {"dvxmin": -1.0, "dvxmax": 1.0},
        **extra,
    }
    y = folder / "parameters_Run1.yaml"
    y.write_text(yaml.safe_dump(data, sort_keys=False))
    return y


def test_values_equal_to_the_yaml_leave_it_untouched(tmp_path):
    y = _yaml(tmp_path, output={"store": "res/run.zarr"})
    before = y.read_bytes()
    ov = write_overrides(y, first=1, last=9, detection_plugin="default", tracker="default")
    assert not ov.changed and ov.previous_text is None
    assert ov.sha256_before == hashlib.sha256(before).hexdigest()
    assert y.read_bytes() == before


def test_the_hash_before_is_of_the_file_bytes_whatever_its_line_ends(tmp_path):
    y = _yaml(tmp_path, output={"store": "res/run.zarr"})
    y.write_bytes(y.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert write_overrides(y).sha256_before == hashlib.sha256(y.read_bytes()).hexdigest()


def test_changed_values_are_written_with_old_and_new(tmp_path):
    y = _yaml(tmp_path)
    original = y.read_text()
    ov = write_overrides(y, first=3, last=5, detection_plugin="bubble", output="run_b.zarr")
    data = yaml.safe_load(y.read_text())
    assert data["sequence"]["first"] == 3 and data["sequence"]["last"] == 5
    assert data["plugins"]["selected_detection"] == "bubble"
    assert data["output"] == {"store": "res/run_b.zarr"}  # a bare name goes under res/
    assert ov.changes["sequence.first"] == {"old": 1, "new": 3}
    assert ov.changes["sequence.last"] == {"old": 9, "new": 5}
    assert ov.changes["plugins.selected_detection"] == {"old": "default", "new": "bubble"}
    assert ov.changes["output.store"] == {"old": None, "new": "res/run_b.zarr"}
    assert ov.previous_text == original
    # the rest of the file is kept, in its order
    assert list(data) == ["num_cams", "plugins", "sequence", "track", "output"]
    assert data["track"] == {"dvxmin": -1.0, "dvxmax": 1.0}


def test_writing_the_yaml_names_its_store(tmp_path):
    y = _yaml(tmp_path)
    ov = write_overrides(y, last=4)
    assert yaml.safe_load(y.read_text())["output"] == {"store": "res/run.zarr"}
    assert ov.changes["output.store"] == {"old": None, "new": "res/run.zarr"}


def test_output_names_a_zarr_store():
    assert output_store_value("run_b.zarr") == "res/run_b.zarr"
    assert output_store_value("results/run_b.zarr") == "results/run_b.zarr"
    assert output_store_value("/scratch/run_b.zarr") == "/scratch/run_b.zarr"
    with pytest.raises(ValueError, match=r"\.zarr"):
        output_store_value("run_b")


def test_a_tracker_is_written_as_the_tracking_dialog_writes_it(tmp_path):
    y = _yaml(tmp_path)
    ov = write_overrides(y, tracker="fast_3d")
    track = yaml.safe_load(y.read_text())["track"]
    plugins = yaml.safe_load(y.read_text())["plugins"]
    assert track["tracker"] == "fast_3d" and plugins["selected_tracking"] == "fast_3d"
    assert "track_mode" not in track and "flagNewParticles" not in track  # no values derived from the tracker
    assert track["dvxmin"] == -1.0
    assert ov.changes["track.tracker"] == {"old": None, "new": "fast_3d"}
    # the same tracker again changes nothing
    assert not write_overrides(y, tracker="fast_3d").changed


def test_track_flags_are_written(tmp_path):
    y = _yaml(tmp_path, track={"tracker": "two_phase"})
    write_overrides(y, track={"direction": "forward", "holistic_rounds": 2})
    track = yaml.safe_load(y.read_text())["track"]
    assert track["direction"] == "forward" and track["holistic_rounds"] == 2


def test_an_old_tracker_name_is_written_as_the_kept_one(tmp_path):
    y = _yaml(tmp_path)
    ov = write_overrides(y, tracker="four_be")
    assert yaml.safe_load(y.read_text())["track"]["tracker"] in ("two_phase", "trackcorr", "fast_3d")
    assert ov.notes and "four_be" in ov.notes[0]


def test_a_custom_tracker_is_written_by_name(tmp_path):
    y = _yaml(tmp_path)
    write_overrides(y, tracker="my_lab_tracker")
    data = yaml.safe_load(y.read_text())
    assert data["track"]["tracker"] == "my_lab_tracker"
    assert data["plugins"]["selected_tracking"] == "my_lab_tracker"


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="file modes")
def test_a_yaml_that_cannot_be_written_stops_the_run(tmp_path):
    y = _yaml(tmp_path)
    before = y.read_bytes()
    y.chmod(0o444)
    try:
        with pytest.raises(YamlNotWritableError, match="sequence.last"):
            write_overrides(y, last=4)
        assert not write_overrides(y, last=9).changed  # nothing to write: fine
    finally:
        y.chmod(0o644)
    assert y.read_bytes() == before


def _cavity(tmp_path: Path) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    return work


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def test_a_batch_run_writes_its_overrides_and_logs_them(tmp_path):
    from openptv2.batch.pyptv_batch import run_batch
    from openptv2.storage import RunStore

    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    original, original_bytes = y.read_text(), y.read_bytes()
    _quiet(run_batch, y, 10000, 10002, mode="both", tracking_plugin="trackcorr", output="run_b.zarr")

    data = yaml.safe_load(y.read_text())
    assert data["track"]["tracker"] == "trackcorr"
    assert data["sequence"]["last"] == 10002 and data["output"]["store"] == "res/run_b.zarr"

    # --output names the store the run writes to; nothing else is written or copied
    assert not (work / "res" / "run.zarr").exists()
    records = RunStore(work / "res" / "run_b.zarr", mode="r").read_plugin_runs()
    assert [r["plugin"] for r in records] == ["default", "default", "trackcorr"]

    started, finished = read_run_log(work)
    assert started["overrides"]["track.tracker"]["new"] == "trackcorr"
    assert started["overrides"]["sequence.last"] == {"old": 10004, "new": 10002}
    assert started["previous_yaml"] == original
    assert started["yaml_sha256_before"] == hashlib.sha256(original_bytes).hexdigest()
    assert started["yaml_sha256"] == hashlib.sha256(y.read_bytes()).hexdigest()
    assert finished["event"] == "finished"

    # the same command again: the YAML already says so
    _quiet(run_batch, y, 10000, 10002, mode="both", tracking_plugin="trackcorr", output="run_b.zarr")
    again = read_run_log(work)[2]
    assert again["overrides"] == {} and again["previous_yaml"] is None
    assert again["yaml_sha256_before"] == again["yaml_sha256"]


def test_track3d_means_the_fast_3d_tracker(tmp_path):
    from openptv2.batch.pyptv_batch import ProcessingError, run_batch

    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    _quiet(run_batch, y, 10001, 10002, mode="sequence", track3d=True)
    assert yaml.safe_load(y.read_text())["track"]["tracker"] == "fast_3d"
    with pytest.raises(ProcessingError, match="track3d"):
        _quiet(run_batch, y, 10001, 10002, mode="sequence", track3d=True, tracking_plugin="trackcorr")


def test_a_parallel_run_writes_the_overrides_once_from_the_parent(tmp_path, monkeypatch):
    from openptv2.batch import pyptv_batch_parallel
    from openptv2.config import overrides as overrides_mod

    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    writes = tmp_path / "writes.txt"  # a file: a forked worker's writes must show too
    real = overrides_mod._replace

    def counted(path, text):
        with writes.open("a") as f:
            f.write(f"{os.getpid()}\n")
        real(path, text)

    monkeypatch.setattr(overrides_mod, "_replace", counted)
    _quiet(pyptv_batch_parallel.main, y, 10000, 10003, n_processes=2, mode="both",
           tracking_plugin="trackcorr", track_overrides={"direction": "forward"})
    assert writes.read_text().split() == [str(os.getpid())]
    track = yaml.safe_load(y.read_text())["track"]
    assert track["tracker"] == "trackcorr" and track["direction"] == "forward"
    log = read_run_log(work)
    assert [ln["event"] for ln in log] == ["started", "finished"]
    assert log[0]["overrides"]["track.direction"]["new"] == "forward"


def test_the_openptv_track_command_writes_the_tracker_flags(tmp_path, monkeypatch):
    from openptv2 import cli

    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    monkeypatch.setattr(sys, "argv", ["openptv", "track", str(y), "10001", "10001", "--mode", "sequence",
                                      "--direction", "forward"])
    _quiet(cli.main)
    assert yaml.safe_load(y.read_text())["track"]["direction"] == "forward"
