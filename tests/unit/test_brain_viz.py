"""tracking-brain-viz/brain_viz.py (marimo): run every cell headless against a small
synthetic run store and check what the viewer shows.

The store mimics a real run where it matters: links are stored in blocks, the row of a
particle changes from frame to frame, and the target list of a camera is in another order
than the 3D particles. A viewer that reads ``linkage/<name>/frame_*`` directly, or takes a
linkage row for a row of the camera's target list, fails these tests."""

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("marimo")
pytest.importorskip("plotly")
pytest.importorskip("scipy")
iio = pytest.importorskip("imageio.v2")

from openptv2.storage import RunStore  # noqa: E402

pytestmark = pytest.mark.unit

NOTEBOOK = Path(__file__).resolve().parents[2] / "tracking-brain-viz" / "brain_viz.py"
FRAMES = list(range(10000, 10006))
N_PART, N_CAM = 8, 4
ENDING = 7  # particle 7 is not linked after frame 10003


def _xyz(p, f):
    return np.array([5.0 * p + 0.3 * (f - 10000), 2.0 * p, 10.0])


def _pix(p, f, c):
    return 100.0 + 30 * p + 2 * (f - 10000) + 5 * c, 200.0 + 20 * c + 3 * (f - 10000)


def _build_store(root: Path, with_images: bool = True):
    """Returns ``rows``: rows[f][r] = particle sitting at 3D row r of frame f."""
    rng = np.random.default_rng(7)
    rows = {f: rng.permutation(N_PART) for f in FRAMES}
    st = RunStore(root / "run.zarr", mode="w")
    for f in FRAMES:
        pos = np.array([_xyz(p, f) for p in rows[f]])
        ids = np.tile(rows[f][:, None], (1, N_CAM)).astype(int)  # target id == particle
        st.write_correspondences(f, pos, ids)
        for c in range(N_CAM):
            order = rng.permutation(N_PART)  # target list in another order
            tg = [[p, *_pix(p, f, c), 10, 3, 3, 500, p] for p in order]
            st.write_targets(c, f, np.array(tg, float))
    links, poss = [], []
    for i, f in enumerate(FRAMES):
        prev = np.full(N_PART, -1)
        nxt = np.full(N_PART, -1)
        for r, p in enumerate(rows[f]):
            if i + 1 < len(FRAMES) and not (p == ENDING and f >= 10003):
                nxt[r] = int(np.flatnonzero(rows[FRAMES[i + 1]] == p)[0])
            if i > 0 and not (p == ENDING and f > 10003):
                prev[r] = int(np.flatnonzero(rows[FRAMES[i - 1]] == p)[0])
        links.append((prev, nxt))
        poss.append(np.array([_xyz(p, f) for p in rows[f]]))
    st.write_linkage_many(FRAMES, links, poss)  # blocks, as every tracker writes them
    if with_images:
        (root / "img").mkdir()
        tmp = root / "img" / "tmp.tif"
        for c in range(N_CAM):
            for f in FRAMES:
                iio.imwrite(tmp, (np.arange(360 * 480).reshape(360, 480) % 255).astype(np.uint8))
                tmp.rename(root / "img" / f"cam{c + 1}.{f}")
    return rows


def _notebook(tmp_path, root, **defaults):
    """Run the notebook with its input defaults pointing at ``root``; ``defaults`` replace
    the defaults of other inputs, e.g. ``start_frame=10002``."""
    src = NOTEBOOK.read_text()
    swaps = {"test_data/test_cavity/run.zarr": str(root / "run.zarr"),
             "test_data/test_cavity/img": str(root / "img")}
    for old, new in swaps.items():
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    for name, val in defaults.items():
        pat = re.compile(rf"({name} = mo\.ui\.\w+\((?:[^()]*?)value=)([^,)]+)")
        assert pat.search(src), name
        src = pat.sub(lambda m: m.group(1) + repr(val), src, count=1)
    path = tmp_path / f"nb_{len(defaults)}_{abs(hash(tuple(defaults.items()))) % 10**6}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod.app.run()


def _plain(out):
    t = getattr(out, "text", "")
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)) if isinstance(t, str) else ""


def _pick_note(outs):
    notes = [_plain(o) for o in outs if "Pick:" in _plain(o)]
    assert len(notes) == 1, notes
    return notes[0]


def _path_figure_points(outs):
    for o in outs:
        fig = getattr(o, "figure", o)
        for tr in getattr(fig, "data", ()):
            if getattr(tr, "name", None) == "tracked path":
                return np.column_stack([tr.x, tr.y, tr.z])
    raise AssertionError("no tracked-path trace")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("brain")
    return root, _build_store(root)


def test_every_cell_runs_and_the_images_load(tmp_path, store):
    root, _ = store
    outs, defs = _notebook(tmp_path, root)
    assert len(outs) >= 12
    # no cell may print its working state: a bare tuple or dict as the last expression of a
    # cell is shown in the page (it was, above the figures, until a stray line was removed)
    assert not [o for o in outs if isinstance(o, (tuple, list, dict))]
    img = defs["load_image"](1, 10000)
    # grey camera images become colour arrays: plotly draws only those (a 2D array is an empty panel)
    assert img is not None and img.shape == (360, 480, 3) and img.dtype == np.uint8
    assert img[..., 0].max() > 100  # the bright spots are still there
    assert defs["load_image"](1, 9) is None  # no such image: no crash, no picture
    # the timeline inputs must be bound to global names: marimo drops a UI element that only a
    # local variable refers to, and its buttons then do nothing (seen in the browser)
    for name in ("timeline_prev", "timeline_next", "timeline_slider"):
        assert name in defs, name


def test_links_come_through_the_block_store_and_stay_on_one_particle(tmp_path, store):
    root, rows = store
    _, defs = _notebook(tmp_path, root)
    nxt, prv = defs["load_next"], defs["load_prev"]
    for f in FRAMES[:-1]:
        _, ids0 = defs["load_corr"](f)
        _, ids1 = defs["load_corr"](f + 1)
        n = nxt(f)
        assert n is not None and len(n) == N_PART
        linked = np.flatnonzero(n >= 0)
        expected = N_PART - 1 if f >= 10003 else N_PART
        assert len(linked) == expected
        # the row changes between frames, but the particle does not
        assert all(ids0[i, 0] == ids1[n[i], 0] for i in linked)
        assert (prv(f + 1)[n[linked]] == linked).all()
    assert any(nxt(f)[r] != r for f in FRAMES[:-1] for r in range(N_PART))  # rows did move


def test_the_replay_follows_the_links_through_changing_rows(tmp_path, store):
    root, rows = store
    row0 = 0
    p = int(rows[10000][row0])
    outs, _ = _notebook(tmp_path, root)
    note = _pick_note(outs)
    path = " → ".join(f"{f}:r{int(np.flatnonzero(rows[f] == p)[0])}" for f in FRAMES[:4])
    assert f"Path: {path}" in note
    pts = _path_figure_points(outs)
    np.testing.assert_allclose(pts, [_xyz(p, f) for f in FRAMES[:4]], atol=1e-9)


def test_a_particle_that_ends_gives_a_short_path(tmp_path, store):
    root, rows = store
    row = int(np.flatnonzero(rows[10002] == ENDING)[0])
    outs, _ = _notebook(tmp_path, root, start_frame=10002, prow=row)
    pts = _path_figure_points(outs)
    assert len(pts) == 2  # 10002 and 10003, then the link ends
    np.testing.assert_allclose(pts, [_xyz(ENDING, 10002), _xyz(ENDING, 10003)], atol=1e-9)


def test_snap_picks_the_nearest_detection_of_the_anchor_camera(tmp_path, store):
    root, rows = store
    x, y = _pix(3, 10000, 0)
    outs, _ = _notebook(tmp_path, root, snap_on=True, snap_x=x + 1, snap_y=y + 1, snap_tol=15)
    note = _pick_note(outs)
    assert "tid 3" in note
    assert f"row {int(np.flatnonzero(rows[10000] == 3)[0])}" in note
    far, _ = _notebook(tmp_path, root, snap_on=True, snap_x=x + 400, snap_y=y + 400, snap_tol=15)
    assert "tid 3" not in _pick_note(far)  # nothing near the click: no pick


def test_aligned_positions_are_shown_and_the_measured_ones_are_kept(tmp_path):
    root = tmp_path / "aligned"
    root.mkdir()
    rows = _build_store(root)
    st = RunStore(root / "run.zarr", mode="a")
    measured, _ = st.read_correspondences(10000)
    st.write_aligned_positions(10000, measured + [1.0, 0.0, 0.0])
    _, defs = _notebook(tmp_path, root)
    pos, _ = defs["load_corr"](10000)
    np.testing.assert_allclose(pos, measured + [1.0, 0.0, 0.0])
    raw, _ = RunStore(root / "run.zarr", mode="r").read_correspondences(10000, raw=True)
    np.testing.assert_allclose(raw, measured)
    assert len(rows) == len(FRAMES)


def test_the_viewer_runs_without_images(tmp_path):
    root = tmp_path / "noimg"
    root.mkdir()
    _build_store(root, with_images=False)
    outs, defs = _notebook(tmp_path, root)
    assert defs["load_image"](1, 10000) is None
    assert "Path:" in _pick_note(outs)


def test_sixteen_bit_images_are_scaled_to_eight_bit(tmp_path):
    root = tmp_path / "sixteen"
    root.mkdir()
    _build_store(root, with_images=False)
    (root / "img").mkdir()
    tmp = root / "img" / "tmp.tif"
    iio.imwrite(tmp, np.linspace(0, 4000, 100 * 120).reshape(100, 120).astype(np.uint16))
    tmp.rename(root / "img" / "cam1.10000")
    _, defs = _notebook(tmp_path, root)
    img = defs["load_image"](1, 10000)
    assert img.shape == (100, 120, 3) and img.dtype == np.uint8
    assert img.max() == 255 and img.min() == 0


def _decision_figure(outs):
    for o in outs:
        fig = getattr(o, "figure", o)
        if any("candidates" in (a.text or "") for a in getattr(getattr(fig, "layout", None), "annotations", ())):
            return fig
    raise AssertionError("no decision figure")


def test_the_decision_panels_are_centred_on_the_particle(tmp_path, store):
    """The panel after the link shows the candidates around our particle: the winner (the
    same particle one frame later) must lie inside the panel's axes."""
    root, rows = store
    outs, _ = _notebook(tmp_path, root)
    fig = _decision_figure(outs)
    winner = [t for t in fig.data if getattr(t, "name", None) == "WINNER"]
    assert len(winner) == 1
    p = int(rows[10000][0])
    x, y = _pix(p, 10001, 0)
    np.testing.assert_allclose([winner[0].x[0], winner[0].y[0]], [x, y])
    x0, x1 = fig.layout.xaxis2.range
    y1, y0 = fig.layout.yaxis2.range  # image axes run downwards
    assert x0 <= x <= x1 and y0 <= y <= y1
