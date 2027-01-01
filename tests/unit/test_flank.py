import numpy as np

from scripts.holistic.flank_score import screens
from scripts.holistic.flank_trial import diagnostics


def example(values):
    x = [np.array([[v, 0.0, 0.0]]) for v in values]
    keys = {(t, 0, 0, ()) for t in range(0, len(x) - 2, 2)}
    centers = {(t, 0, 0): ((), x[t + 1][0]) for t, _, _, _ in keys}
    return diagnostics(x, keys, centers)


def test_curved_path():
    df = example(np.arange(7) ** 2)
    assert list(df.sides) == [1, 2, 1]
    assert screens(df)["flank"].all()
    assert not screens(df)["center"].any()
    np.testing.assert_allclose(df.center, 0)


def test_inconsistent_center():
    x = np.arange(7) ** 2
    x[3] += 1
    assert list(screens(example(x))["center"]) == [False, True, False]


def test_reversal():
    x = [0.0, 0.3, 0.5, 0.8, 1.0, 1.05, 1.1, 1.4, 1.9]
    cols = ["sides", "low", "high", "center", "alt"]
    np.testing.assert_allclose(
        example(x)[cols], example(x[::-1])[cols].iloc[::-1], atol=1e-12
    )


def test_two_particle_capacity():
    from scripts.holistic.flank_oracle import feasible

    split = ({0}, {1})
    merged = ({0}, {0})
    assert feasible([split, split, merged, merged])
    assert not feasible([split, merged, merged, merged])
    assert not feasible([split, split, ({0, 1}, set()), ({0, 1}, set())])
