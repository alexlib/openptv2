"""Soap-bubble detection: one target per bubble, from the glints the standard detector finds.

A helium-filled soap bubble, once the static background is subtracted (``masking.median_background``),
shows as two or three small glints a few pixels apart: the light reflected at the front and the back of
the soap film. The standard detector counts each glint as a particle. This plugin runs the standard
detector (threshold and size limits under Particle recognition), then joins glints closer than
``group_radius`` into one bubble and gives it one position. docs/plans/2026-12-12-soap-bubble-detector.md.

    plugins:
      selected_detection: soap_bubble
    soap_bubble:
      group_radius: 5      # glints closer than this [px] are one bubble; 0 = no grouping
      centre: midpoint     # midpoint | weighted | brightest | box
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from pydantic.json_schema import JsonDict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from openptv2.algorithms.tracking_frame_buf import Target, TargetArray

_GROUP: JsonDict = {"group": "Soap bubbles"}

Centre = Literal["midpoint", "weighted", "brightest", "box"]


class SoapBubbleParams(BaseModel):
    """The ``soap_bubble:`` section."""

    group_radius: float = Field(5.0, ge=0, title="Glint group radius [px] (0 = off)", json_schema_extra=_GROUP,
                                description="Glints closer than this are the reflections of one bubble and "
                                            "become one target. 0 keeps every glint (the standard detector).")
    centre: Centre = Field(
        "midpoint", title="Bubble position",
        json_schema_extra={**_GROUP, "choices": {
            "midpoint": "Mean of the glint centres", "weighted": "Brightness-weighted centre",
            "brightest": "Brightest glint", "box": "Middle of the group's box"}},
        description="Where a group of glints puts its bubble. The mean of the glint centres is the bubble's "
                    "centre for two glints and is the same point in every camera.")


def group_glints(x: np.ndarray, y: np.ndarray, radius: float) -> np.ndarray:
    """Label each glint with its group: glints closer than ``radius`` (directly or through a chain of
    glints) share a label. Labels are 0..n_groups-1."""
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if radius <= 0 or n == 1:
        return np.arange(n, dtype=np.int64)
    pairs = cKDTree(np.column_stack([x, y])).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def bubble_centres(x: np.ndarray, y: np.ndarray, sumg: np.ndarray, labels: np.ndarray,
                   centre: str) -> tuple[np.ndarray, np.ndarray]:
    """The position of every group (in label order) by the chosen ``centre`` rule."""
    k = int(labels.max()) + 1 if len(labels) else 0
    count = np.bincount(labels, minlength=k).astype(float)
    if centre == "midpoint":
        return np.bincount(labels, x, k) / count, np.bincount(labels, y, k) / count
    if centre == "weighted":
        w = np.maximum(sumg.astype(float), 1e-9)
        tot = np.bincount(labels, w, k)
        return np.bincount(labels, w * x, k) / tot, np.bincount(labels, w * y, k) / tot
    if centre == "brightest":
        order = np.lexsort((-sumg, labels))          # by label, brightest first
        first = order[np.r_[True, labels[order][1:] != labels[order][:-1]]]
        return x[first], y[first]
    if centre == "box":
        xmin, xmax, ymin, ymax = (np.full(k, v) for v in (np.inf, -np.inf, np.inf, -np.inf))
        np.minimum.at(xmin, labels, x)
        np.maximum.at(xmax, labels, x)
        np.minimum.at(ymin, labels, y)
        np.maximum.at(ymax, labels, y)
        return (xmin + xmax) / 2, (ymin + ymax) / 2
    raise ValueError(f"unknown centre {centre!r}: midpoint, weighted, brightest or box")


def group_targets(targs: Any, radius: float, centre: str) -> TargetArray:
    """One target per group of glints: the position by ``centre``; pixel counts and grey sums added up."""
    t = list(targs)
    if radius <= 0 or len(t) < 2:
        return targs
    x = np.array([g.x for g in t], float)
    y = np.array([g.y for g in t], float)
    n = np.array([g.n for g in t])
    nx = np.array([g.nx for g in t])
    ny = np.array([g.ny for g in t])
    sumg = np.array([g.sumg for g in t])
    labels = group_glints(x, y, radius)
    cx, cy = bubble_centres(x, y, sumg, labels, centre)
    k = len(cx)
    n_sum, g_sum = np.bincount(labels, n, k), np.bincount(labels, sumg, k)
    nx_max, ny_max = np.zeros(k), np.zeros(k)
    np.maximum.at(nx_max, labels, nx)
    np.maximum.at(ny_max, labels, ny)
    out = TargetArray(k)
    for i in range(k):
        out[i] = Target(pnr=i, x=float(cx[i]), y=float(cy[i]), n=int(n_sum[i]), nx=int(nx_max[i]),
                        ny=int(ny_max[i]), sumg=int(g_sum[i]), tnr=-1)
    return out


class Detection:
    """Connection to the ptv module is given via ``self.ptv`` and connection to the active experiment via
    ``self.exp``, both injected by the loader."""

    label = "Soap bubbles: standard detection, glints joined"
    description = ("For helium-filled soap bubbles after the background is subtracted: the standard detector "
                   "finds the glints, and glints closer than the group radius become one bubble.")
    params_section = "soap_bubble"
    Params = SoapBubbleParams

    def __init__(self, ptv: Any = None, exp: Any = None) -> None:
        self.ptv = ptv
        self.exp = exp

    def do_detection(self) -> None:
        if self.exp is None or self.ptv is None:
            raise ValueError("No experiment or ptv module provided")
        pm = self.ptv._resolve_experiment_params(self.exp)[0]
        opts = SoapBubbleParams(**(pm.parameters.get("soap_bubble") or {}))
        print(f"SoapBubbleDetection: group_radius={opts.group_radius:g} px, centre={opts.centre}")

        def find(stage: Any, _frame: int, images: list) -> list:
            return [group_targets(t, opts.group_radius, opts.centre)
                    for t in self.ptv.find_particles(stage, images)]

        self.ptv.detect_frames(self.exp, find)
