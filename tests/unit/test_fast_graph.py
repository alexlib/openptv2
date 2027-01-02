import numpy as np

from scripts.holistic.anchorless import paths
from scripts.holistic.fast_graph import Graph
from scripts.holistic.rank_trial import edges


def test_random_overlaps_and_branches():
    rng = np.random.default_rng(31)
    for _ in range(30):
        t = rng.integers(0, 6, 20)
        ids = np.repeat(rng.integers(0, 12, (20, 1, 1)), 15, axis=1).reshape(20, 5, 3)
        ids[:, 2, 1] = rng.integers(0, 25, 20)
        ids[:, 3, 2] = -1
        p = np.zeros((20, 5, 3))
        graph = Graph(t, ids, p)
        for k in [np.ones(20, bool), rng.random(20) < 0.45, np.zeros(20, bool)]:
            expected = list(paths(list(zip(t[k], ids[k], p[k], strict=True)), 0))
            assert edges(graph.chains(graph.assemble(k)[1])) == edges(expected)


def test_border_protection_and_radius():
    t = np.array([0])
    g = Graph(t, np.tile([1, 2, -1], (1, 5, 1)), np.zeros((1, 5, 3)))
    px = np.full((1, 5, 3, 2), 100.0)
    uv = [[np.empty((0, 2)) for _ in range(3)] for _ in range(5)]
    used, _ = g.assemble()
    assert g.select(used, px, uv, uv, True)[0]
    used[:] = False
    assert not g.select(used, px, uv, uv, True)[0]
    uv[2][2] = np.array([[101.5, 100]])
    assert g.select(used, px, uv, uv, True)[0]
    uv[2][2][0, 0] += 0.001
    assert not g.select(used, px, uv, uv, True)[0]
    px[0, 0, 2] = 5
    assert g.select(used, px, uv, uv, True)[0]


def test_empty_windows():
    graph = Graph(np.empty(0, int), np.empty((0, 5, 4), int), np.empty((0, 5, 3)))
    used, runs = graph.assemble()
    assert not runs and not len(used)
    assert not len(graph.select(used, np.empty((0, 5, 4, 2)), [], [], True))
