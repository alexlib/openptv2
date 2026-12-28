"""Common test_STB comparison. Use python -m scripts.holistic.comparison FOLDER.

FOLDER is the fresh OpenLPT ConvergeTrack directory. Both inputs use zero-based
frames. Track length is measured across the complete run before scoring the
final 50 frames, so eligibility can use later frames. The manifest lacks SI
derivative truth. All manifest rows are eligible regardless of visibility.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from openptv2.storage.linkage_blocks import BlockSet

from .metrics import evaluate

BASE = Path.home() / "Documents/Github"
CASE = BASE / "openptv_test_STB"
MANIFEST = BASE / "pyOpenLPT/test/inputs/test_STB/manifest.csv"


def _world(xyz):
    world = json.loads((CASE / "world.json").read_text())
    return xyz @ (np.asarray(world["Q"]) @ np.asarray(world["M"])).T


def truth():
    """OpenPTV mm coordinates and one-based frames for evaluate."""
    t = pd.read_csv(
        MANIFEST, usecols=["runtime_frame_0based", "track_id", "x", "y", "z"]
    )
    return dict(
        frame=t.runtime_frame_0based.to_numpy() + 1,
        particle_id=t.track_id.to_numpy(),
        pos_mm=_world(t[["x", "y", "z"]].to_numpy()),
    )


def lpt(folder):
    """All four final snapshots. TrackID is scoped to one file."""
    parts = []
    offset = 0
    for name in (
        "ExitTrack",
        "LongTrackActive",
        "LongTrackInactive",
        "ShortTrackActive",
    ):
        t = pd.read_csv(Path(folder) / f"{name}_99.csv", usecols=range(5))
        if t.empty:
            continue
        groups, unique = pd.factorize(t.TrackID)
        if (groups < 0).any():
            raise ValueError("Missing OpenLPT track ID")
        t["TrackID"] = groups + offset
        offset += len(unique)
        parts.append(t)
    data = pd.concat(parts, ignore_index=True)
    if (
        not data.FrameID.isin(range(100)).all()
        or data.duplicated(["FrameID", "TrackID"]).any()
    ):
        raise ValueError("Unexpected frame or duplicate OpenLPT observation")
    coords = _world(data[["WorldX", "WorldY", "WorldZ"]].to_numpy())
    ids = data.TrackID.to_numpy()
    rows = data.groupby("FrameID").indices
    empty = np.empty(0, dtype=int)
    return {
        f: (ids[rows.get(f, empty)], coords[rows.get(f, empty)]) for f in range(100)
    }


def stored(path):
    """All raw linked observations in the stored OpenPTV2 run."""
    store = zarr.open_group(str(path), mode="r")
    blocks = BlockSet(store["linkage/ptv_is"])
    frames = {}
    for f in range(100):
        rec = blocks.read(f)
        frames[f] = (rec["trajid"], rec["pos"])
    return frames


def _window(frames):
    if set(frames) != set(range(100)):
        raise ValueError("Expected frames 0..99")
    for ids, _ in frames.values():
        if len(np.unique(ids[ids >= 0])) != np.count_nonzero(ids >= 0):
            raise ValueError("Duplicate track sample")
    ids = np.concatenate([k for k, p in frames.values()])
    unique, counts = np.unique(ids[ids >= 0], return_counts=True)
    keep = unique[counts >= 5]
    result = {}
    for f in range(50, 100):
        ids, p = frames[f]
        mask = np.isin(ids, keep)
        result[f + 1] = (ids[mask], p[mask])
    return result


def score(frames, truth):
    """Same five-frame filter and two distance thresholds for each reconstruction."""
    window = _window(frames)
    return {f"{tol:.2f}": evaluate(window, truth, tol) for tol in (0.03, 0.10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    ref = truth()
    out = {"OpenLPT": score(lpt(args.folder), ref)}
    for name in ("run_1px", "run_band", "run_band_holistic"):
        out[name] = score(stored(CASE / "res" / f"{name}.zarr"), ref)
    print(json.dumps(out, indent=2, allow_nan=False))
