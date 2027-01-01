import numpy as np
import pytest

from scripts.holistic import gap_measure
from scripts.holistic.crossing_fit import pair_scores
from scripts.holistic.crossing_trial import scene
from scripts.holistic.sparse_identity import histories


def test_no_fake_samples_and_reversal():
    graph = [(t, 0, t + 1, 0) for t in [0, 1, 4, 5, 8, 9]]
    jumps = [((2, 0), (4, 0)), ((6, 0), (8, 0))]
    runs = list(histories(graph, jumps))
    assert len(runs) == 1
    assert [[t for t, i in g] for g in runs[0]] == [[0, 1, 2], [4, 5, 6], [8, 9, 10]]
    assert list(histories(graph[::-1], jumps[::-1])) == runs
    assert sum(len(g) - 2 for g in runs[0]) == 3
    assert len(list(histories(graph, []))) == 3


@pytest.mark.parametrize("a,b", [(1, 4), (2, 5), (6, 4), (2, 3)])
def test_invalid_gap(a, b):
    graph = [(t, 0, t + 1, 0) for t in [0, 1, 4, 5, 8, 9]]
    with pytest.raises(ValueError):
        list(histories(graph, [((a, 0), (b, 0))]))


def test_pair_cost_symmetry():
    x, _ = scene(2, 0.005, 0.002, pairs=12)
    score = pair_scores(x)
    np.testing.assert_allclose(score, pair_scores(x[::-1]), atol=1e-12)
    x[-3:] = [v[np.arange(len(v)) ^ 1] for v in x[-3:]]
    np.testing.assert_allclose(score, -pair_scores(x), atol=1e-12)


def test_claimed_observation_logged_without_mutation(monkeypatch):
    monkeypatch.setattr(gap_measure, "project", lambda x, *_: np.zeros((1, 2, 2)))
    x = [np.array([[v, 0.0, 0.0]]) for v in [0.0, 10.0, 0.0]]
    uv = [[np.zeros((1, 2)) for _ in range(2)] for _ in x]
    own = [np.array([[0, -1]]) for _ in x]
    audit = {}
    edge = ((0, 0), (2, 0))
    _, graph, done, _ = gap_measure.measured(
        x, [], uv, own, None, None, 0.4, {edge}, audit=audit
    )
    assert audit[edge, 1] == ("claimed", 2, 1)
    assert not graph and not done
    assert own[1][0, 0] == 0
