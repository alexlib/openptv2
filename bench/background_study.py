"""Background subtraction study on one openptv2 case (docs/plans/2026-12-11-stb-insights.md, section 9): how the
static background behaves over the run, and what removing it in different ways does to detection and matching.

Per camera, from ``--samples`` frames spread over first..last (read at the file's own bit depth):
  time   the frame's median grey level (flicker), and how the background drifts (median of the first half of the
         samples against the second half);
  ways   hp8       8-bit image, openptv2's high-pass (today's pipeline when hp_flag)
         med8      8-bit image minus the 8-bit per-pixel median (what openptv2's mask subtraction would do with a median)
         med16     file-depth image minus its median, then to 8-bit (same grey scale as med8)
         med16x4   the same, kept 4x finer (16-bit / 64); thresholds and sumg_min x4
  per way, on ``--test`` frames: blobs per camera, blob pixel counts (median, share > 50 px), spot widths (resolved
  fits, p50 / p90), points matched with the YAML's band and with a tight band (``--tight-px``), and how far a matched
  point projects from its blobs (median, p90).
Crops of camera 1 (raw, background, each way) are written to ``--out`` as PNG.

usage: uv run python bench/background_study.py <parameters.yaml> --first F --last L [--samples 50]
                                               [--test 1950 2150 2350] [--out DIR]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import warnings
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--test", type=int, nargs="+")
    ap.add_argument("--tight-px", type=float, default=2.0)
    ap.add_argument("--out", default="background_study")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from skimage.io import imread
    from skimage.util import img_as_ubyte

    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.correspondences import match_frame_correspondences
    from openptv2.pipeline.ptv import (
        DEFAULT_HIGHPASS_FILTER_SIZE,
        _frame_image_name,
        py_start_proc_c,
        simple_highpass,
    )
    from openptv2.stb import image_model as im
    from openptv2.stb.image_model import project
    from openptv2.stb.ipr import detect

    yp = Path(a.yaml).expanduser().resolve()
    pm = ParameterManager()
    pm.from_yaml(yp)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, _, vpar, _, tpar, cals, _ = py_start_proc_c(pm)
    cals = list(cals)
    n_cams = len(cals)
    bases = [str(yp.parent / b) for b in pm.parameters["sequence"]["base_name"][:n_cams]]
    ptv = pm.parameters.get("ptv", {})
    hp_size = ptv.get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def read(c: int, f: int) -> np.ndarray:
        img = imread(_frame_image_name(bases[c], f))
        return img[..., 0] if img.ndim == 3 else img

    samples = np.unique(np.linspace(a.first, a.last, a.samples).astype(int))
    tests = a.test or [int(samples[len(samples) // 4]), int(samples[len(samples) // 2]), int(samples[3 * len(samples) // 4])]
    res: dict = {"case": str(yp), "samples": len(samples), "tests": tests}
    med16, med8, timing = [], [], []
    for c in range(n_cams):
        stack = np.stack([read(c, int(f)) for f in samples])
        depth = stack.dtype
        res["file_dtype"] = str(depth)
        level = np.median(stack.reshape(len(stack), -1), axis=1).astype(float)
        half = len(stack) // 2
        m_all = np.median(stack, axis=0).astype(float)
        drift = np.median(stack[:half], axis=0).astype(float) - np.median(stack[half:], axis=0).astype(float)
        scale = 256.0 if depth == np.uint16 else 1.0
        timing.append({"frame_level_8bit_median": round(float(np.median(level)) / scale, 1),
                       "frame_level_flicker_pct": round(100 * float(np.std(level) / np.mean(level)), 2),
                       "background_drift_first_vs_second_half_8bit_p50_p99": np.round(
                           np.percentile(np.abs(drift), [50, 99]) / scale, 2).tolist(),
                       "background_structure_8bit_p1_p50_p99": np.round(np.percentile(m_all, [1, 50, 99]) / scale, 1).tolist()})
        med16.append(m_all)
        med8.append(np.median(np.stack([img_as_ubyte(s) if depth != np.uint8 else s for s in stack]), axis=0).astype(float))
        del stack
    res["time"] = timing

    tpar4 = copy.deepcopy(tpar)
    tpar4.gvthres = [4 * g for g in tpar.gvthres]
    tpar4.sumg_min = 4 * tpar.sumg_min
    tight = copy.deepcopy(vpar)
    tight.eps0 = a.tight_px * float(cpar.pix_x)

    def ways(f: int) -> dict:
        raw = [read(c, f) for c in range(n_cams)]
        r8 = [img_as_ubyte(x).astype(float) if x.dtype != np.uint8 else x.astype(float) for x in raw]
        scale = 256.0 if raw[0].dtype == np.uint16 else 1.0
        return {
            "hp8": ([np.asarray(simple_highpass(x.astype(np.uint8), cpar, hp_size), float) for x in r8], tpar),
            "med8": ([np.clip(r8[c] - med8[c], 0, None) for c in range(n_cams)], tpar),
            "med16": ([np.clip(np.round((raw[c] - med16[c]) / scale), 0, None) for c in range(n_cams)], tpar),
            "med16x4": ([np.clip(np.round((raw[c] - med16[c]) / (scale / 4)), 0, None) for c in range(n_cams)], tpar4),
        }, r8

    stats: dict = {}
    for f in tests:
        variants, r8 = ways(f)
        for name, (imgs, tp) in variants.items():
            blobs = detect(imgs, tp, cpar, "blobs")
            s = stats.setdefault(name, {"blobs": [], "npix_median": [], "big_share": [], "width_p50": [],
                                        "width_p90": [], "matched": [], "matched_4": [], "tight_matched": [],
                                        "tight_matched_4": [], "agree_p50": [], "agree_p90": [],
                                        "tight_agree_p50": [], "tight_agree_p90": []})
            s["blobs"].append([len(b) for b in blobs])
            npx = [np.array([t.n for t in b]) for b in blobs]
            s["npix_median"].append([float(np.median(n)) if len(n) else 0.0 for n in npx])
            s["big_share"].append([float(np.mean(n > 50)) if len(n) else 0.0 for n in npx])
            w50, w90 = [], []
            for c in range(n_cams):
                xy = np.array([[t.x, t.y] for t in blobs[c]])
                try:
                    sg, _, _ = im.fit_width(imgs[c], xy, details=True)
                    sg = sg[sg > 1.05 * im.SIGMA_MIN]
                    w50.append(float(np.median(sg)))
                    w90.append(float(np.percentile(sg, 90)))
                except ValueError:
                    w50.append(float("nan"))
                    w90.append(float("nan"))
            s["width_p50"].append(w50)
            s["width_p90"].append(w90)
            for key, vp in (("", vpar), ("tight_", tight)):
                with contextlib.redirect_stdout(io.StringIO()):
                    pos, ids = match_frame_correspondences(blobs, cpar, cals, vp)
                pos = np.asarray(pos, float).reshape(-1, 3)
                ids = np.asarray(ids)[:, :n_cams] if len(pos) else np.zeros((0, n_cams), int)
                ok = np.isfinite(pos).all(axis=1)
                pos, ids = pos[ok], ids[ok]
                s[key + "matched"].append(len(pos))
                full = (ids >= 0).all(axis=1)
                s[key + "matched_4"].append(int(full.sum()))
                q = project(pos[full], cals, cpar)
                dd = []
                for c in range(n_cams):
                    xy = np.array([[t.x, t.y] for t in blobs[c]])
                    dd.append(np.linalg.norm(q[:, c] - xy[ids[full, c]], axis=1))
                d = np.concatenate(dd) if dd else np.zeros(0)
                s[key + "agree_p50"].append(float(np.median(d)) if len(d) else float("nan"))
                s[key + "agree_p90"].append(float(np.percentile(d, 90)) if len(d) else float("nan"))
        if f == tests[0]:
            save_crops(out_dir, r8[0], med8[0], {k: v[0][0] for k, v in variants.items()})
    res["ways"] = {k: {kk: (np.round(np.mean(np.array(vv, float), axis=0), 3).tolist()
                            if np.ndim(vv[0]) else round(float(np.mean(vv)), 3)) for kk, vv in v.items()}
                   for k, v in stats.items()}
    print(json.dumps(res))


def save_crops(out_dir: Path, raw8: np.ndarray, bg8: np.ndarray, ways: dict) -> None:
    """Camera 1: a 300 x 300 crop where the background has the most structure, and one at the centre."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter

    h, w = raw8.shape
    k = 300
    local = uniform_filter(bg8, 51) if bg8.size else bg8
    var = uniform_filter((bg8 - local) ** 2, 151)
    var[: k // 2] = var[-k // 2:] = 0
    var[:, : k // 2] = var[:, -k // 2:] = 0
    cy, cx = np.unravel_index(np.argmax(var), var.shape)
    for tag, (y, x) in (("structure", (cy, cx)), ("centre", (h // 2, w // 2))):
        sl = (slice(y - k // 2, y + k // 2), slice(x - k // 2, x + k // 2))
        panels = {"raw (8-bit)": raw8, "median background": bg8, **ways}
        fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
        for ax, (name, img) in zip(axs, panels.items(), strict=True):
            crop = img[sl]
            hi = np.percentile(crop, 99.8)
            ax.imshow(crop, cmap="gray", vmin=0 if name not in ("raw (8-bit)", "median background") else np.percentile(crop, 1),
                      vmax=max(hi, 1))
            ax.set_title(name, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"camera 1, {tag} crop at x={x}, y={y}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"crop_{tag}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
