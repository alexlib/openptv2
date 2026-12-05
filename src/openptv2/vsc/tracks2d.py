"""Blob tracks in each camera's images, made without any calibration.

A particle moves little between frames compared with the distance between blobs, so its blob is the
nearest one, in the next image, to where its last two positions predict it. A link is made only
when it is unambiguous both ways (mutual nearest neighbours within a radius), so two tracks never
exchange their particles where blobs come close; such a track simply ends there.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def track_blobs(frames: list, radius_px: float) -> list:
    """``frames``: per frame, the blob centres (n_f, 2) [px] of one camera. Returns, per frame, the
    track number of every blob (track numbers are unique over the sequence)."""
    labels = []
    prev_xy: np.ndarray | None = None
    prev_vel: np.ndarray = np.zeros((0, 2))
    prev_lab: np.ndarray = np.zeros(0, int)
    next_label = 0
    for xy in frames:
        xy = np.asarray(xy, float).reshape(-1, 2)
        lab = np.full(len(xy), -1, int)
        vel = np.zeros_like(xy)
        if prev_xy is not None and len(prev_xy) and len(xy):
            predicted = prev_xy + prev_vel
            forward_d, forward = cKDTree(xy).query(predicted, distance_upper_bound=radius_px)
            backward_d, backward = cKDTree(predicted).query(xy, distance_upper_bound=radius_px)
            ok = np.isfinite(forward_d)
            src = np.flatnonzero(ok)
            dst = forward[ok]
            mutual = backward[dst] == src
            src, dst = src[mutual], dst[mutual]
            lab[dst] = prev_lab[src]
            vel[dst] = xy[dst] - prev_xy[src]
        new = lab < 0
        lab[new] = np.arange(next_label, next_label + int(new.sum()))
        next_label += int(new.sum())
        labels.append(lab)
        prev_xy, prev_vel, prev_lab = xy, vel, lab
    return labels
