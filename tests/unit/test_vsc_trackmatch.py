"""Twist 1: 2D tracks over missed detections and the support of their combinations."""

import numpy as np
import pytest

from openptv2.vsc.disparity import Candidates
from openptv2.vsc.trackmatch import (
    gap_tracks,
    partial_support,
    track_scores,
    unique_greedy,
)

pytestmark = pytest.mark.unit


def test_track_survives_a_missed_detection():
    path = np.array([[10.0 + 1.5 * f, 20.0] for f in range(5)])
    frames = [path[f : f + 1] if f != 2 else np.zeros((0, 2)) for f in range(5)]
    labels = gap_tracks(frames, radius_px=3.0, max_gap=2)
    assert {int(lab[0]) for lab in labels if len(lab)} == {0}


def test_without_gap_closing_the_track_breaks():
    path = np.array([[10.0 + 1.5 * f, 20.0] for f in range(5)])
    frames = [path[f : f + 1] if f != 2 else np.zeros((0, 2)) for f in range(5)]
    labels = gap_tracks(frames, radius_px=3.0, max_gap=0)
    assert len({int(lab[0]) for lab in labels if len(lab)}) == 2


def _one(targets):
    t = np.array(targets, int)
    return Candidates(t, np.zeros((len(t), 3)), np.zeros((len(t), 4, 2)))


def test_support_counts_the_frames_with_the_same_tracks():
    found = [_one([[0, 0, 0, 0], [1, 1, 1, 1]]), _one([[0, 0, 0, 0]]), _one([[0, 0, 0, 0]])]
    labels = [[np.array([0, 1])] * 3 for _ in range(4)]
    support, drift = track_scores(found, labels)
    assert support[0].tolist() == [3, 1] and drift[0][0] == 0.0 and np.isinf(drift[0][1])
    assert partial_support(found, labels)[0].tolist() == [2, 0]


def test_each_blob_is_used_once():
    cand = _one([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1]])
    assert unique_greedy(cand, np.array([0.2, 0.1, 0.3])).tolist() == [False, True, False]
