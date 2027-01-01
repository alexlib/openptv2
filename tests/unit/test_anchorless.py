import numpy as np
import pytest

from scripts.holistic import anchorless as al


def test_joint_fit_reverses_velocity():
    center = np.array([1.0, 2.0, 3.0])
    velocity = np.array([0.02, 0.03, -0.04])
    p = center + np.arange(-1, 2)[:, None] * velocity
    origin = np.broadcast_to([[0.0, 0.0, -10.0], [15.0, 0.0, 0.0]], (1, 3, 2, 3))
    rays = p[None, :, None, :] - origin
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    for s in (-1, 1):
        a, b = al.fit(origin[:, ::s], rays[:, ::s])
        np.testing.assert_allclose(a[0], center)
        np.testing.assert_allclose(b[0], s * velocity)
        for prune in (False, True):
            assert (
                len(
                    list(
                        al.hypotheses(
                            (origin[:, :, 0], rays[:, :, 0]),
                            (origin[:, :, 1], rays[:, :, 1]),
                            0.4,
                            prune,
                        )
                    )
                )
                == 1
            )


def test_overlap_merge_and_conflicts():
    ids = np.zeros((5, 2), int)
    pos = np.zeros((5, 3))
    windows = [(0, ids, pos), (1, ids, pos)]
    chains = list(al.paths(windows, 0))
    assert list(map(len, chains)) == [6]
    assert not list(al.paths(windows, 1))
    rival = ids.copy()
    rival[2, 1] = 1
    assert not list(al.paths(windows + [(0, rival, pos)], 0))
    x = [np.empty((0, 3)) for _ in range(6)]
    y, g = al.add(x, [], chains)
    assert len(g) == 5 and all(len(p) == 1 for p in y)
    assert not any(map(len, x))


@pytest.mark.parametrize("claimed", [False, True])
def test_stationary_free_triples(claimed):
    uv = [[np.array([[0.0, 0.0]])] for _ in range(3)]
    own = [np.array([[0 if claimed else -1]]) for _ in range(3)]
    trees = al.available(uv, own)
    assert len(al.triples([a[0] for a in trees])) == int(not claimed)


def test_depth_and_reprojection(monkeypatch):
    monkeypatch.setattr(al, "project", lambda p, cs, cp: p[:, None, :2])
    uv = [[np.zeros((1, 2))] for _ in range(5)]
    pos = np.zeros((5, 3))
    proposals = [(0, np.zeros((5, 1), int), pos)]

    def run():
        return al.screen(proposals, uv, [0], None, -1, 1)

    assert len(run()) == 1
    pos[1, 2] = 2
    assert not run()
    pos[1] = [0.5, 0.0, 0.0]
    assert not run()
