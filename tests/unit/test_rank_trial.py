import numpy as np

from scripts.holistic.rank_trial import filter_pool, protect, rivals


def fixture():
    ids = np.zeros((2, 5, 3), int)
    ids[:, :, 2] = -1
    ids[1, :, 1] = 1
    return dict(
        start=np.zeros(2, int),
        ids=ids,
        strong=np.zeros_like(ids, bool),
        faint=np.zeros_like(ids, bool),
        interior=np.ones_like(ids, bool),
    )


def test_weak_evidence_and_border():
    d = fixture()
    d["faint"][0, 2, 2] = True
    d["interior"][1, 1, 2] = False
    assert filter_pool(d, "absence").tolist() == [True, True]
    assert filter_pool(d, "absence_strong").tolist() == [False, True]
    d["interior"][:] = True
    assert filter_pool(d, "absence").tolist() == [True, False]
    d["faint"][0, [0, 4], 2] = True
    assert filter_pool(d, "combined").tolist() == [True, False]
    assert filter_pool(d, "strong").all()


def test_agreeing_windows_and_competing_winners():
    d = fixture()
    ids = d["ids"][[0, 1, 0]]
    assert rivals(np.zeros(3, int), ids, np.array([True, False, False])).tolist() == [
        False,
        True,
        False,
    ]
    for order in [[0, 1, 2], [1, 0, 2]]:
        assert rivals(
            np.zeros(3, int), ids[order], np.array([True, True, False])
        ).tolist() == [False, False, True]


def test_protected_window():
    d = fixture()
    pool = [(0, ids, None) for ids in d["ids"]]
    assert protect(pool, np.zeros(2, bool), {(4, (0, 1, -1))}).tolist() == [False, True]
