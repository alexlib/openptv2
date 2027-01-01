"""Controlled record-level stress test with real test_STB trajectories and artificial clutter."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.plugins.two_phase_tracking import TwoPhaseTracker, TwoPhaseTrackerConfig
from openptv2.recorrespond import load_parameters

from .comparison import CASE, MANIFEST, _world
from .metrics import _match
from .stream_motion import seeds, windows
from .stream_peaks import TARGET
from .stream_replay import segments
from .stream_stereo import stereo


def trial(src, rng, clutter, noise_rng):
    records = []
    for c in range(1, 5):
        prefix = f"cam{c}_"
        g = src[src[prefix + "rendered"] == 1]
        uv = (
            g[[prefix + "u", prefix + "v"]].values
            + 0.5
            + rng.normal(0, 0.08, (len(g), 2))
        )
        # Persistent particle intensity, with independent camera and frame fluctuations.
        amp = 60 + ((g.track_id.values * 37) % 65) + rng.normal(0, 4, len(g))
        noise = noise_rng.uniform(4, 1020, (clutter, 2))
        data = np.zeros(len(g) + clutter, dtype=TARGET)
        data["u"], data["v"] = np.rint(np.vstack([uv, noise]).clip(0, 1024) * 256).T
        data["peak"] = np.r_[amp.clip(55, 140), noise_rng.integers(55, 90, clutter)]
        data["flags"] = (data["peak"] >= 90) * 4
        data["area"] = 4
        records.append(data)
    return records


def run(root):
    cp, vp, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    raw = pd.read_csv(MANIFEST).query("78<=runtime_frame_0based<=90 and track_id%5==0")
    groups = [g for t, g in raw.groupby("runtime_frame_0based")]
    rows = []
    for clutter in (0, 1500):
        rng = np.random.default_rng(932)
        noise_rng = np.random.default_rng(655)
        stream = [trial(g, rng, clutter, noise_rng) for g in groups]
        for mode in ["strong", "motion", "bright", "all", "stable", "top", "band"]:
            xyz = []
            n = []
            for win in windows(stream):
                rec = seeds(win, mode, radius=8, error=0.8, centroid=False)
                n.append(sum(np.count_nonzero(a["flags"] & 4) for a in rec) / 4)
                x, _ = stereo(rec, cs, cp, vp, False, False)
                xyz.append(x)
            tracker = TwoPhaseTracker(
                TwoPhaseTrackerConfig(v_max=0.2, bidirectional=True)
            )
            chains = segments(tracker.track_frames(xyz))
            possible = 0
            prev = set()
            labels = []
            for x, g in zip(xyz, groups):
                idx = _match(x, _world(g[["x", "y", "z"]].values), 0.03)
                labels.append(np.where(idx >= 0, g.track_id.values[idx], -1))
                now = set(g.track_id)
                possible += len(prev & now)
                prev = now
            correct = wrong = ghost = 0
            for chain in chains:
                ids = np.array([labels[t][i] for t, i in chain])
                missing = (ids[:-1] < 0) | (ids[1:] < 0)
                ghost += int(missing.sum())
                wrong += int(((ids[:-1] != ids[1:]) & ~missing).sum())
                correct += int(((ids[:-1] == ids[1:]) & ~missing).sum())
            row = dict(
                mode=mode,
                clutter=clutter,
                seeds=np.mean(n),
                possible=possible,
                correct=correct,
                unmatched=ghost,
                switches=wrong,
                recall=correct / possible,
                precision=correct / (correct + ghost + wrong),
            )
            rows.append(row)
            print(row, flush=True)
            pd.DataFrame(rows).to_csv(root / "stress.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
