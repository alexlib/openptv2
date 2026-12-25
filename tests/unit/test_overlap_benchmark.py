import cv2
import numpy as np

from scripts.overlap_recovery.benchmark import (
    assess,
    connected,
    episodes,
    labels,
    stock,
)
from scripts.overlap_recovery.support import path_evidence


def test_stock_preserves_input_and_reports_only_new_links():
    x = {t: np.array([[float(t), 0, 0]]) for t in range(1, 7)}
    edges = {(1, 0, 2, 0), (5, 0, 6, 0)}
    assert stock(x, edges, 0.8, False) == [(2, 0, 5, 0)]
    assert len(edges) == 2


def test_mutual_and_unknown():
    x = {1: np.array([[0, 0, 0], [0.1, 0, 0], [3, 0, 0]])}
    truth = dict(
        frame=np.array([1, 1]),
        pos_mm=np.array([[0, 0, 0], [2, 0, 0]]),
        particle_id=np.array([1, 2]),
    )
    assert list(labels(x, truth, 0.5)[1]) == [1, -1, -1]


def test_switch_and_return_is_not_recovery():
    ids = {1: [0], 2: [1], 3: [0], 4: [-1]}
    m = np.array([[0], [0], [1], [0], [0]], bool)
    events = episodes(ids, m, np.array([[0], [3], [1], [4], [0]]))
    assert connected(events, ids, {(1, 0): (2, 0), (2, 0): (3, 0)})["events"] == 0
    assert connected(events, ids, {(1, 0): (3, 0)})["events"] == 1
    assert assess([(1, 0, 3, 0), (1, 0, 2, 0), (2, 0, 4, 0)], ids, m) == dict(
        total=3, correct=1, switch=1, unknown=1, shared=1
    )


def test_path_support_uses_missing_frame_and_camera_order(tmp_path):
    (tmp_path / "parameters_Run1.yaml").write_text(
        "sequence: {base_name: ['f%d.tif']}\nptv: {splitter_order: [0,1,3,2]}\n"
    )
    raw = np.zeros((32, 32), np.uint8)
    raw[24, 24] = 160
    cv2.imwrite(str(tmp_path / "f2.tif"), raw)
    p = np.full((2, 4, 2), np.nan)
    p[0, 2] = [8.5, 8.5]
    p[1, 3] = [8.5, 8.5]
    cost = path_evidence(tmp_path, {1: p, 3: p})
    assert cost(1, 0, 3, 0) == 0
    assert cost(1, 1, 3, 1) == 1
    assert np.isnan(cost(1, 0, 3, 1))
