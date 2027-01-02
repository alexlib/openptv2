import numpy as np
import pytest

from scripts.holistic import bridge_local
from scripts.holistic.direct_bridge import connect, verify


def test_repair_from_compact_targets_only(monkeypatch):
    t = np.arange(11)
    raw = np.column_stack([(t > 5).astype(int), t, t, t * 0, t * 0])[t != 5]
    orig = raw.copy()
    monkeypatch.setattr(
        bridge_local, "project", lambda x, *args: np.repeat(x[:, None, :2], 2, axis=1)
    )
    uv = [[np.array([[i, 0.0]])] * 2 for i in t]
    weak = [[np.empty((0, 2))] * 2 for i in t]
    uv[5], weak[5] = weak[5], uv[5]
    out, n = connect(raw, None, [0, 1], uv, weak, 0, 0.75)
    assert n == 1
    np.testing.assert_array_equal(raw, orig)
    np.testing.assert_array_equal(out[:, 5], t == 5)
    assert verify(raw, out) == 0
    weak[5] = uv[5]
    assert connect(raw, None, [0, 1], uv, weak, 0, 0.75)[1] == 0


def test_empty_and_invalid_radius():
    a = np.empty((0, 5))
    assert connect(a, None, [], [], [], 0, 1)[0].shape == (0, 6)
    with pytest.raises(ValueError):
        connect(a, None, [], [], [], 0, np.nan)
