"""A trajectory ROI removes rows of the correspondences; the stored targets must still point at their (renumbered) rows.

The sequence loop wrote the targets with the row numbers of the UNFILTERED point list and then dropped the points outside the
ROI, so ``target.tnr`` pointed at the wrong rows for nearly every point (2078 of 2094 references on test_cavity). The legacy
tracker (``trackcorr``) follows those pointers and found 1 link in 660 particles; the trackers that work from 3D positions
(``two_phase``, ``fast_3d``) still linked, so only switching the tracker in the GUI showed the failure.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from openptv2.storage import RunStore, find_existing_store

FIXTURE = Path(__file__).parent.parent.parent / "test_data" / "test_cavity"
FIRST, LAST = 10001, 10002

#: keeps roughly the left half of the volume of test_cavity (x in mm)
ROI = {
    "point_rule": "all_points_inside",
    "combine_rule": "and",
    "xy_polygon": [[-80, 80], [0, 80], [0, -80], [-80, -80]],
}


def _prepare(tmp_path: Path, existing_target: bool = False) -> Path:
    if not FIXTURE.exists():
        pytest.skip("test_cavity not found")
    d = tmp_path / "cavity"
    d.mkdir()
    shutil.copytree(FIXTURE / "img", d / "img")
    shutil.copytree(FIXTURE / "cal", d / "cal")
    y = yaml.safe_load((FIXTURE / "parameters_Run1.yaml").read_text())
    y["plugins"] = {"selected_sequence": "default", "selected_tracking": "trackcorr"}
    y.setdefault("pft_version", {})["Existing_Target"] = int(existing_target)
    (d / "parameters_Run1.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    (d / "trajectory_roi.json").write_text(json.dumps(ROI))
    return d


def _wrong_pointers(root: Path, frame: int) -> tuple[int, int, int]:
    st = RunStore(find_existing_store(root), mode="r")
    pos, ids = st.read_correspondences(frame)
    bad = tot = 0
    for cam in range(ids.shape[1]):
        col = ids[:, cam]
        rows = np.flatnonzero(col >= 0)
        if not len(rows):
            continue
        targets = st.read_targets(cam, frame)
        tnr = np.array([targets[int(i)].tnr() for i in col[rows]])
        bad += int((tnr != rows).sum())
        tot += len(rows)
    return len(pos), bad, tot


@pytest.mark.integration
def test_serial_sequence_with_a_roi_keeps_the_target_pointers_right(tmp_path, monkeypatch):
    from openptv2.batch.pyptv_batch import run_batch

    d = _prepare(tmp_path)
    monkeypatch.chdir(d)
    run_batch(d / "parameters_Run1.yaml", FIRST, LAST, mode="sequence")
    rows, bad, tot = _wrong_pointers(d, FIRST)
    assert rows > 100 and tot > 0
    assert bad == 0, f"{bad} of {tot} target pointers point at the wrong correspondence row"


@pytest.mark.integration
def test_the_batch_path_applies_the_same_roi_and_keeps_the_pointers_right(tmp_path, monkeypatch):
    """With existing targets the sequence loop re-matches through match_correspondences_batch_parallel."""
    from openptv2.batch.pyptv_batch import run_batch

    d = _prepare(tmp_path)
    monkeypatch.chdir(d)
    run_batch(d / "parameters_Run1.yaml", FIRST, LAST, mode="sequence")          # detection + serial matching
    serial_rows, _, _ = _wrong_pointers(d, FIRST)
    y = yaml.safe_load((d / "parameters_Run1.yaml").read_text())
    y["pft_version"]["Existing_Target"] = 1
    (d / "parameters_Run1.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    run_batch(d / "parameters_Run1.yaml", FIRST, LAST, mode="sequence")          # re-matching from the stored targets
    rows, bad, tot = _wrong_pointers(d, FIRST)
    assert rows == serial_rows, "the batch path must apply the ROI like the serial loop does"
    assert bad == 0, f"{bad} of {tot} target pointers are wrong after the batch re-matching"


@pytest.mark.integration
def test_the_legacy_tracker_still_links_inside_a_roi(tmp_path, monkeypatch):
    from openptv2.batch.pyptv_batch import run_batch

    d = _prepare(tmp_path)
    monkeypatch.chdir(d)
    run_batch(d / "parameters_Run1.yaml", FIRST, FIRST + 2, mode="both")        # trackcorr needs a window of 3 frames
    st = RunStore(find_existing_store(d), mode="r")
    linked = rows = 0
    for frame in (FIRST, FIRST + 1):
        _prev, nxt, _pos = st.read_linkage(frame, "ptv_is")
        linked += int((np.asarray(nxt) >= 0).sum())
        rows += len(nxt)
    assert linked > 0.05 * rows, f"trackcorr linked {linked} of {rows} particles inside the ROI"
