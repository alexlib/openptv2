import numpy as np
import pandas as pd

from scripts.holistic import role_test as rt
from scripts.holistic.role_truth import labels, veto


def test_vote_requires_three_frames_and_span_in_either_direction():
    t = np.array([37, 38, 39, 40, 41])
    for reverse in (False, True):
        k = 44 - t if reverse else t
        for hit, expected in [
            ([0, 0, 1, 1, 1], False),
            ([1, 1, 0, 0, 1], True),
            ([1, 0, 0, 0, 1], False),
        ]:
            assert rt.votes(k, np.zeros(5, int), np.array(hit, bool), 1)[0] == expected


def test_camera_isolation_and_weak_confirmation(monkeypatch):
    monkeypatch.setattr(rt, "project_pixels", lambda xyz, cam, cp: xyz[:, :2])
    chain = [(t, (), [100, 100, 0]) for t in range(5)]
    empty = np.empty((0, 2))
    point = np.array([[100.0, 100.0]])
    strong = [[point if k in (0, 4) else empty, point] for k in range(5)]
    weak = [[point if k == 2 else empty, empty] for k in range(5)]

    def run():
        return rt.evidence([chain], strong, weak, None, None, 0, False).iloc[0]

    assert run().real and not run().strong and not run()["shift"]
    weak[2][0] = empty
    assert not run().real and run().any_hit


def test_veto_only_for_two_visible_views():
    df = pd.DataFrame(
        dict(fixed=[True, True, True, False], visible=[1, 2, 2, 2], votes=[0, 0, 1, 0])
    )
    assert veto(df).tolist() == [False, True, False, False]


def test_identity_switch_distinct_from_missing():
    gt = dict(
        frame=np.arange(1, 5),
        particle_id=np.array([1, 1, 2, 2]),
        pos_mm=np.zeros((4, 3)),
    )
    chain = [(t, (), [0, 0, float(t == 3)]) for t in range(4)]
    assert labels(gt, 0, [np.empty((0, 3))] * 4, [chain]).iloc[0].tolist() == [1, 1, 1]
