import json

import numpy as np
import pytest

from scripts.holistic.metrics import evaluate


def fixture():
    truth = dict(
        frame=np.repeat([1, 2, 3], 2),
        particle_id=np.tile([10, 11], 3),
        pos_mm=np.array(
            [[0.0, 0, 0], [10, 0, 0], [1, 0, 0], [11, 0, 0], [4, 0, 0], [12, 0, 0]]
        ),
        vel_m_s=np.tile([[10.0, 0, 0], [5, 0, 0]], (3, 1)),
        acc_m_s2=np.tile([[50000.0, 0, 0], [0.0, 0, 0]], (3, 1)),
    )
    frames = {
        t: (np.array([1, 2]), truth["pos_mm"][truth["frame"] == t]) for t in (1, 2, 3)
    }
    return frames, truth


def test_units_and_lost_tail():
    frames, truth = fixture()
    out = evaluate(frames, truth)
    assert out["correct_links"] == 4 and out["correct_triples"] == 2
    assert out["acceleration_error_m_s2"]["rmse"] == 0
    assert out["velocity_error_m_s"]["p95"] == 0
    assert out["acceleration_tail"]["tail_recall"] == 1
    frames[2] = (np.array([2]), frames[2][1][1:])
    out = evaluate(frames, truth)
    assert out["acceleration_tail"]["tail_recall"] == 0
    assert out["missing_endpoint_links"] == 2 and out["fragmentations"] == 1
    assert out["triple_recall"] == 0.5
    json.dumps(out, allow_nan=False)


def test_switches_and_untracked():
    frames, truth = fixture()
    frames[2] = (np.array([2, 1]), frames[2][1])
    out = evaluate(frames, truth)
    assert out["switches"] == 4 and out["broken_links"] == 4
    assert out["fragmentations"] == 4 and out["link_precision"] == 0
    frames[2] = (np.array([-1, -1]), frames[2][1])
    assert evaluate(frames, truth)["pred_links"] == 0
    del frames[2]
    assert evaluate(frames, truth)["missed_points"] == 2


def test_global_assignment_duplicate_and_position_only():
    # Greedy closest matching would leave row 1 without a partner.
    truth = dict(
        frame=np.array([1, 1]),
        particle_id=np.array([0, 1]),
        pos_mm=np.array([[0.0, 0, 0], [0.6, 0, 0]]),
    )
    frames = {1: (np.arange(3), np.array([[0.2, 0, 0], [-0.4, 0, 0], [-0.45, 0, 0]]))}
    out = evaluate(frames, truth)
    assert out["point_recall"] == 1 and out["point_precision"] == 2 / 3
    assert out["position_error_mm"]["median"] == pytest.approx(0.4)
    assert out["unmatched_points"] == 1 and out["link_precision"] is None
    json.dumps(out, allow_nan=False)


def test_no_candidate():
    frames, truth = fixture()
    frames = {t: (k, x + 10) for t, (k, x) in frames.items()}
    out = evaluate(frames, truth)
    assert out["unknown_links"] == 4 and out["missed_points"] == 6
