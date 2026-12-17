"""What a rig and its images do to image-based reconstruction (shaking, residual re-detection), measured without truth
on one frame of any openptv2 case (docs/plans/2026-12-11-stb-insights.md):

A  depth: how many pixels the images move per mm along the sharpest and the weakest direction at the matched points
   (median over points; the ratio says how much worse depth is seen), and the angles between the cameras' sight lines;
B  spot widths: per camera, the Gaussian width of isolated blobs (quantiles; resolved fits only);
C  leftover light: openptv2's matched points shaken into place against the images and their model spots subtracted;
   blobs the detector finds in what is left *within 2 px of a subtracted particle* (light the model did not explain,
   as opposed to particles that were never matched), per 100 subtracted particles; for the pipeline's images (high-pass
   when ``ptv.hp_flag``) and for the raw images minus a per-pixel median background of ``--bg-frames`` frames;
D  camera consistency: per camera, the median and the 50th/90th percentile size of (projection of the matched point - its blob centre), px, for
   openptv2's triangulated point and for the point shaken against the images.
C also with the detection threshold raised by 0.3 x the subtracted light (``_alpha0.3``), and B reports each camera's
typical peak brightness over its detection threshold.

usage: uv run python bench/rig_survey.py <parameters.yaml> <frame> [--bg-frames 21] [--first F --last L]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("frame", type=int)
    ap.add_argument("--bg-frames", type=int, default=21)
    ap.add_argument("--first", type=int)
    ap.add_argument("--last", type=int)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.correspondences import match_frame_correspondences
    from openptv2.pipeline.ptv import (
        DEFAULT_HIGHPASS_FILTER_SIZE,
        py_start_proc_c,
        read_frame_images,
        simple_highpass,
    )
    from openptv2.stb import image_model as im
    from openptv2.stb.image_model import project
    from openptv2.stb.ipr import detect, rendering
    from openptv2.stb.shake import search_directions, shake, visible

    yp = Path(a.yaml).expanduser().resolve()
    pm = ParameterManager()
    pm.from_yaml(yp)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, _, vpar, _, tpar, cals, _ = py_start_proc_c(pm)
    cals = list(cals)
    n_cams = len(cals)
    seq = pm.parameters["sequence"]
    bases = [b if b == "---" else str(yp.parent / b) for b in seq["base_name"]]
    ptv = pm.parameters.get("ptv", {})

    def raw(f: int) -> list:
        return [np.asarray(x, float) for x in read_frame_images(pm, bases, n_cams, f)]

    def pipeline(images: list) -> list:
        if not ptv.get("hp_flag", False):
            return images
        size = ptv.get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)
        return [np.asarray(simple_highpass(np.clip(x, 0, 255).astype(np.uint8), cpar, size), float) for x in images]

    first, last = a.first or int(seq["first"]), a.last or int(seq["last"])
    shape = (cpar.imy, cpar.imx)
    out: dict = {"case": str(yp), "frame": a.frame, "cameras": n_cams}
    imgs_raw = raw(a.frame)
    hp = pipeline(imgs_raw)
    blobs = detect(hp, tpar, cpar, "blobs")
    out["blobs_per_camera"] = [len(b) for b in blobs]
    out["ppp"] = round(float(np.mean([len(b) for b in blobs])) / (shape[0] * shape[1]), 4)
    with contextlib.redirect_stdout(io.StringIO()):
        pos, ids = match_frame_correspondences(blobs, cpar, cals, vpar)
    pos = np.asarray(pos, float).reshape(-1, 3)
    ids = np.asarray(ids)[:, :n_cams] if len(pos) else np.zeros((0, n_cams), int)
    ok = np.isfinite(pos).all(axis=1)
    pos, ids = pos[ok], ids[ok]
    out["matched_points"] = len(pos)
    out["matched_by_cameras"] = np.bincount((ids >= 0).sum(1), minlength=n_cams + 1).tolist()

    # A: depth
    q = project(pos, cals, cpar)
    seen = visible(q, shape, 3)
    _, rate = search_directions(pos, cals, cpar, seen)
    out["A_px_per_mm_weakest_middle_sharpest"] = np.round(np.median(rate, axis=0), 2).tolist()
    out["A_depth_seen_worse_by"] = round(float(np.median(rate[:, 2] / rate[:, 0])), 1)
    centre = np.median(pos, axis=0)
    sight = [centre - np.asarray(c.get_pos(), float) for c in cals]
    sight = [s / np.linalg.norm(s) for s in sight]
    out["A_angles_between_cameras_deg"] = {f"{i + 1}-{j + 1}": round(float(np.degrees(np.arccos(np.clip(
        sight[i] @ sight[j], -1, 1)))), 1) for i in range(n_cams) for j in range(i + 1, n_cams)}

    # D: camera consistency (projection - blob centre) over the points matched in all cameras
    full = (ids >= 0).all(axis=1)
    d_stats = []
    for c in range(n_cams):
        xy = np.array([[t.x, t.y] for t in blobs[c]])
        dd = q[full, c] - xy[ids[full, c]]
        d_stats.append({"median": np.round(np.median(dd, axis=0), 3).tolist(),
                        "abs_p50_p90": np.round(np.percentile(np.linalg.norm(dd, axis=1), [50, 90]), 3).tolist()})
    out["D_projection_minus_blob_px"] = d_stats

    # B + C, for the pipeline's images and for background-subtracted raw images
    frames_bg = np.unique(np.linspace(first, last, a.bg_frames).astype(int))
    stack = [raw(int(f)) for f in frames_bg]
    bg = [np.median(np.stack([s[c] for s in stack]), axis=0) for c in range(n_cams)]
    bgsub = [np.clip(imgs_raw[c] - bg[c], 0, None) for c in range(n_cams)]
    for name, ims in (("pipeline", hp), ("background_subtracted", bgsub)):
        bl = detect(ims, tpar, cpar, "blobs") if name != "pipeline" else blobs
        widths, sig, peak = [], [], []
        for c in range(n_cams):
            xy = np.array([[t.x, t.y] for t in bl[c]])
            s_, p_, m_ = im.fit_width(ims[c], xy, details=True)
            r_ = s_ > 1.05 * im.SIGMA_MIN
            widths.append(np.round(np.percentile(s_[r_], [10, 50, 90]), 2).tolist())
            s1, p1 = im.fit_width(ims[c], xy)
            sig.append(s1)
            peak.append(p1)
        model = im.ParticleImage(np.array(sig), np.array(peak), radius=max(2, int(np.ceil(3 * max(sig)))))
        sh = shake(ims, pos, model, cals, cpar, rounds=4)
        fixed = rendering(shape, sh.points, sh.amp, model, cals, cpar)
        qs = project(sh.points, cals, cpar)
        for alpha in (0.0, 0.3):  # alpha: the detection threshold raised by that share of the subtracted light
            left = detect([np.clip(ims[c] - (1.0 + alpha) * fixed[c], 0, None) for c in range(n_cams)], tpar, cpar,
                          "blobs")
            near = []
            for c in range(n_cams):
                lxy = np.array([[t.x, t.y] for t in left[c]]).reshape(-1, 2)
                okc = visible(qs[:, c:c + 1], shape, 3)[:, 0]
                if not len(lxy) or not okc.any():
                    near.append(0.0)
                    continue
                d, _ = cKDTree(qs[okc, c]).query(lxy)
                near.append(round(100.0 * float((d < 2.0).sum()) / okc.sum(), 1))
            out[f"C_leftover_blobs_next_to_subtracted_per_100_{name}" + ("" if alpha == 0 else f"_alpha{alpha}")] = near
        out[f"B_widths_p10_p50_p90_{name}"] = widths
        out[f"B_peak_over_threshold_{name}"] = [round(float(peak[c]) / float(tpar.gvthres[c]), 1) for c in range(n_cams)]
        if name == "pipeline":  # D again at the shaken points (the best fit to the images)
            d_sh = []
            for c in range(n_cams):
                xy = np.array([[t.x, t.y] for t in blobs[c]])
                dd = qs[full, c] - xy[ids[full, c]]
                d_sh.append({"median": np.round(np.median(dd, axis=0), 3).tolist(),
                             "abs_p50_p90": np.round(np.percentile(np.linalg.norm(dd, axis=1), [50, 90]), 3).tolist()})
            out["D_shaken_projection_minus_blob_px"] = d_sh
        out[f"C_model_width_{name}"] = np.round(sig, 2).tolist()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
