import json

import numpy as np

from scripts.holistic import comparison as cmp


def test_scope_and_world(monkeypatch, tmp_path):
    monkeypatch.setattr(cmp, "CASE", tmp_path)
    world = dict(Q=[[0, 1, 0], [1, 0, 0], [0, 0, 1]], M=np.diag([-1, 1, 1]).tolist())
    (tmp_path / "world.json").write_text(json.dumps(world))
    for name in (
        "ExitTrack",
        "LongTrackActive",
        "LongTrackInactive",
        "ShortTrackActive",
    ):
        (tmp_path / f"{name}_99.csv").write_text(
            "TrackID,FrameID,WorldX,WorldY,WorldZ\n0,50,1,2,3\n"
        )
    frames = cmp.lpt(tmp_path)
    assert len(frames) == 100 and frames[0][1].shape == (0, 3)
    assert len(set(frames[50][0])) == 4
    np.testing.assert_array_equal(frames[50][1], np.tile([2, -1, 3], (4, 1)))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("runtime_frame_0based,track_id,x,y,z\n50,2,1,2,3\n")
    monkeypatch.setattr(cmp, "MANIFEST", manifest)
    truth = cmp.truth()
    assert truth["frame"].tolist() == [51]
    assert truth["pos_mm"].tolist() == [[2, -1, 3]]


def test_five_frames_before_cropping():
    frames = {f: (np.empty(0, int), np.empty((0, 3))) for f in range(100)}
    for f in range(46, 51):
        ids = np.array([0, 1] if f > 46 else [0])
        frames[f] = (ids, np.zeros((len(ids), 3)))
    truth = dict(
        frame=np.array([51]),
        particle_id=np.array([20]),
        pos_mm=np.array([[0.05, 0.0, 0.0]]),
    )
    result = cmp.score(frames, truth)
    assert result["0.03"]["pred_points"] == 1
    assert result["0.03"]["matched_points"] == 0
    assert result["0.10"]["matched_points"] == 1
