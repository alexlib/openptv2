"""``ptv.parallel_preprocess`` (detection in worker processes) must read images the way the serial loop does.

It used to read one image per camera and crashed on splitter data (one multiplexed image per frame). The serial and the parallel-detection
runs must then store the same targets and the same correspondences.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from openptv2.storage import RunStore, resolve_store_path

FIXTURE = Path(__file__).parent.parent.parent / "test_data" / "test_splitter"
FIRST, LAST = 1000001, 1000003


def _prepare(tmp_path: Path, name: str, parallel_preprocess: bool) -> Path:
    exp_path = tmp_path / name
    shutil.copytree(FIXTURE, exp_path)
    if (exp_path / "res").exists():
        shutil.rmtree(exp_path / "res")
    yaml_file = exp_path / "parameters_Run1.yaml"
    data = yaml.safe_load(yaml_file.read_text())
    data["ptv"]["parallel_preprocess"] = parallel_preprocess
    yaml_file.write_text(yaml.safe_dump(data, sort_keys=False))
    return yaml_file


@pytest.mark.integration
def test_parallel_detection_on_splitter_images_matches_the_serial_loop(tmp_path, monkeypatch):
    from openptv2.batch.pyptv_batch import run_batch

    monkeypatch.setenv("OPENPTV_NUM_WORKERS", "2")
    serial = _prepare(tmp_path, "serial", False)
    parallel = _prepare(tmp_path, "parallel", True)
    run_batch(serial, FIRST, LAST, mode="sequence")
    run_batch(parallel, FIRST, LAST, mode="sequence")

    s = RunStore(resolve_store_path(serial.parent / "res"), mode="r")
    p = RunStore(resolve_store_path(parallel.parent / "res"), mode="r")
    found = 0
    for frame in range(FIRST, LAST + 1):
        pos_s, ids_s = s.read_correspondences(frame)
        pos_p, ids_p = p.read_correspondences(frame)
        found += len(pos_s)
        assert np.array_equal(pos_s, pos_p), f"positions differ in frame {frame}"
        assert np.array_equal(ids_s, ids_p), f"target ids differ in frame {frame}"
    assert found > 0
