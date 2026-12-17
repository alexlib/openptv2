"""Phase 0 of docs/plans/archive/2026-12-11-background-creator.md: which background, measured on one openptv2 case.

Per camera, from up to ``--samples`` frames spread over first..last (read like the sequence step reads them, splitter
and negative included, no background):
  backgrounds  med20 / med50 / med100: per-pixel median of 20 / 50 / 100 of those frames; p20: their 20th percentile;
  noise        1.4826 x median absolute deviation from med100, smoothed over 15 px;
  coverage     share of the sampled frames in which a pixel is above the detection threshold after subtracting med100
               (particles pull the median up where it is high).
On ``--test`` frames (not among the samples), each way of preparing the images is detected and matched as the sequence
step does (``target_recognition``, ``match_frame_correspondences`` with the YAML's band):
  today        high-pass (the sequence step applies it whatever ``ptv.hp_flag`` says)
  bg           image - med100            bg+hp   the same, then the high-pass
  bg20, bg50   image - med20 / med50     p20     image - 20th percentile
  k3, k4, k5   image - med100 - max(0, k x noise - threshold): a detection threshold raised where the noise is high
Reported per way: blobs per camera, share of blobs larger than 50 px, matched points, points matched in every camera,
how far a fully matched point projects from its blobs (p50, p90, px), and for k3-k5 how far blob centres move against
``bg`` (median, px). With ``--truth`` (an openptv-analysis twin's truth.npz): ghosts and found particles.

usage: uv run python bench/background_phase0.py <parameters.yaml> [--first F --last L] [--samples 100]
                                                [--test F1 F2 F3] [--truth truth.npz] [--json out.json]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree


def chunked(stack: np.ndarray, fn, rows: int = 128) -> np.ndarray:
    """``fn(stack[:, r0:r1])`` over strips of rows (median and percentile copy the stack to float)."""
    return np.concatenate([fn(stack[:, r:r + rows]) for r in range(0, stack.shape[1], rows)], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("--first", type=int)
    ap.add_argument("--last", type=int)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--test", type=int, nargs="+")
    ap.add_argument("--truth")
    ap.add_argument("--json")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.correspondences import match_frame_correspondences
    from openptv2.loco import project_pixels
    from openptv2.pipeline.ptv import (
        DEFAULT_HIGHPASS_FILTER_SIZE,
        _ParamView,
        py_start_proc_c,
        read_frame_images,
        simple_highpass,
    )
    from openptv2.segmentation import target_recognition

    yp = Path(a.yaml).expanduser().resolve()
    pm = ParameterManager()
    pm.from_yaml(yp)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, spar, vpar, _, tpar, cals, _ = py_start_proc_c(pm)
    cals = list(cals)
    n_cams = len(cals)
    seq = pm.parameters["sequence"]
    bases = [b if b == "---" else str(yp.parent / b) for b in seq["base_name"]]
    ptv_par = pm.parameters.get("ptv", {})
    hp_size = ptv_par.get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)
    view = _ParamView(ptv=ptv_par, masking={})
    first = a.first if a.first is not None else spar.get_first()
    last = a.last if a.last is not None else spar.get_last()
    thr = [float(t) for t in tpar.get_grey_thresholds()][:n_cams]

    def read(f: int) -> list:
        with contextlib.redirect_stdout(io.StringIO()):
            return [np.asarray(x, np.uint8) for x in read_frame_images(view, bases, n_cams, f)]

    samples = np.unique(np.linspace(first, last, min(a.samples, last - first + 1)).astype(int))
    if a.test:
        tests = a.test
    else:
        free = [f for f in range(first, last + 1) if f not in set(samples.tolist())] or list(range(first, last + 1))
        tests = [free[len(free) // 4], free[len(free) // 2], free[3 * len(free) // 4]]
    frames = [read(int(f)) for f in samples]
    out: dict = {"case": str(yp), "frames": [first, last], "samples": len(samples), "tests": tests}

    sub = {n: np.unique(np.linspace(0, len(samples) - 1, min(n, len(samples))).astype(int)) for n in (20, 50)}
    bgs: dict[str, list] = {k: [] for k in ("med100", "med50", "med20", "p20")}
    noise, cover = [], []
    for c in range(n_cams):
        stack = np.stack([fr[c] for fr in frames])
        med = chunked(stack, lambda s: np.median(s, axis=0))
        bgs["med100"].append(med)
        bgs["med50"].append(chunked(stack[sub[50]], lambda s: np.median(s, axis=0)))
        bgs["med20"].append(chunked(stack[sub[20]], lambda s: np.median(s, axis=0)))
        bgs["p20"].append(chunked(stack, lambda s: np.percentile(s, 20, axis=0)))
        dev = np.empty_like(med)
        for r in range(0, stack.shape[1], 128):
            dev[r:r + 128] = np.median(np.abs(stack[:, r:r + 128].astype(np.float32) - med[r:r + 128]), axis=0)
        noise.append(uniform_filter(1.4826 * dev, 15))
        above = np.zeros(med.shape, np.float32)
        for s in stack:
            above += (s.astype(np.float32) - med) > thr[c]
        cover.append(above / len(stack))
        del stack
    del frames
    out["coverage_mean_p99_pct"] = [np.round(100 * np.array([cv.mean(), np.percentile(cv, 99)]), 2).tolist()
                                    for cv in cover]
    out["noise_p10_p50_p90_grey"] = [np.round(np.percentile(nz, [10, 50, 90]), 2).tolist() for nz in noise]
    out["threshold"] = thr
    out["med20_vs_med100_abs_p50_p99"] = [np.round(np.percentile(np.abs(bgs["med20"][c] - bgs["med100"][c]),
                                                                 [50, 99]), 2).tolist() for c in range(n_cams)]
    out["med50_vs_med100_abs_p50_p99"] = [np.round(np.percentile(np.abs(bgs["med50"][c] - bgs["med100"][c]),
                                                                 [50, 99]), 2).tolist() for c in range(n_cams)]

    who = None
    if a.truth:
        z = np.load(a.truth)

        def who(points: np.ndarray, f: int) -> np.ndarray:
            """True particle id of each point (-1: none): a true particle within 1.5 mm whose projections are
            within 1 px of the point's in every camera that sees both."""
            sel = z["frame"] == f
            tpos, tid = z["pos_mm"][sel], z["particle_id"][sel]
            if not len(points) or not len(tpos):
                return np.full(len(points), -1)
            tq = np.stack([project_pixels(tpos, cal, cpar) for cal in cals], 1)
            pq = np.stack([project_pixels(points, cal, cpar) for cal in cals], 1)
            _, idx = cKDTree(tpos).query(points, k=6, distance_upper_bound=1.5)
            ok = idx < len(tpos)
            idx = np.where(ok, idx, 0)
            d = np.linalg.norm(pq[:, None] - tq[idx], axis=-1)
            worst = np.where(np.isfinite(d), d, 0.0).max(-1)
            worst = np.where(ok, worst, np.inf)
            best = worst.argmin(1)
            rows = np.arange(len(points))
            return np.where(worst[rows, best] < 1.0, tid[idx[rows, best]], -1)

        out["truth_per_frame"] = {int(f): int((z["frame"] == f).sum()) for f in tests}

    def ways(raw: list) -> dict:
        def minus(bg: list, extra=None) -> list:
            return [np.clip(raw[c].astype(np.float32) - bg[c] - (0 if extra is None else extra[c]), 0, 255)
                    .astype(np.uint8) for c in range(n_cams)]

        hp = lambda ims: [np.asarray(simple_highpass(im, cpar, hp_size), np.uint8) for im in ims]  # noqa: E731
        bg = minus(bgs["med100"])
        res = {"today": hp(raw), "bg": bg, "bg+hp": hp(bg), "bg20": minus(bgs["med20"]), "bg50": minus(bgs["med50"]),
               "p20": minus(bgs["p20"])}
        for k in (3, 4, 5):
            res[f"k{k}"] = minus(bgs["med100"], [np.maximum(0.0, k * noise[c] - thr[c]) for c in range(n_cams)])
        return res

    stats: dict = {}
    for f in tests:
        raw = read(int(f))
        found_blobs = {}
        for name, ims in ways(raw).items():
            with contextlib.redirect_stdout(io.StringIO()):
                blobs = [target_recognition(ims[c], tpar, c, cpar) for c in range(n_cams)]
            found_blobs[name] = blobs
            s = stats.setdefault(name, {k: [] for k in ("blobs", "big_pct", "matched", "matched_all", "agree_p50",
                                                         "agree_p90", "ghost_pct", "found_pct", "shift_vs_bg")})
            s["blobs"].append([len(b) for b in blobs])
            s["big_pct"].append([100.0 * float(np.mean([t.n > 50 for t in b])) if len(b) else 0.0 for b in blobs])
            with contextlib.redirect_stdout(io.StringIO()):
                pos, ids = match_frame_correspondences(blobs, cpar, cals, vpar)
            pos = np.asarray(pos, float).reshape(-1, 3)
            ids = np.asarray(ids)[:, :n_cams] if len(pos) else np.zeros((0, n_cams), int)
            ok = np.isfinite(pos).all(1)
            pos, ids = pos[ok], ids[ok]
            full = (ids >= 0).all(1)
            s["matched"].append(len(pos))
            s["matched_all"].append(int(full.sum()))
            dd = []
            for c in range(n_cams):
                if not full.any():
                    break
                xy = np.array([[t.x, t.y] for t in blobs[c]])
                dd.append(np.linalg.norm(project_pixels(pos[full], cals[c], cpar) - xy[ids[full, c]], axis=1))
            d = np.concatenate(dd) if dd else np.zeros(0)
            s["agree_p50"].append(float(np.median(d)) if len(d) else np.nan)
            s["agree_p90"].append(float(np.percentile(d, 90)) if len(d) else np.nan)
            if who is not None:
                w = who(pos, int(f))
                s["ghost_pct"].append(100.0 * float(np.mean(w < 0)) if len(w) else np.nan)
                s["found_pct"].append(100.0 * len(np.unique(w[w >= 0])) / max(out["truth_per_frame"][int(f)], 1))
        for name in ("k3", "k4", "k5"):
            sh = []
            for c in range(n_cams):
                a_xy = np.array([[t.x, t.y] for t in found_blobs[name][c]]).reshape(-1, 2)
                b_xy = np.array([[t.x, t.y] for t in found_blobs["bg"][c]]).reshape(-1, 2)
                if len(a_xy) and len(b_xy):
                    dist, _ = cKDTree(b_xy).query(a_xy, distance_upper_bound=1.0)
                    sh.append(dist[np.isfinite(dist)])
            stats[name]["shift_vs_bg"].append(float(np.median(np.concatenate(sh))) if sh else np.nan)

    def mean(v: list):
        arr = np.array(v, float)
        if arr.size == 0 or np.isnan(arr).all():
            return None
        return np.round(np.nanmean(arr, axis=0), 3).tolist()

    out["ways"] = {name: {k: mean(v) for k, v in s.items() if v} for name, s in stats.items()}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "ways"}))
    head = f"{'way':8s} {'blobs/cam':>10s} {'big%':>6s} {'matched':>8s} {'all-cam':>8s} {'agree p50/p90':>14s}"
    head += f" {'ghost%':>7s} {'found%':>7s} {'shift':>6s}"
    print(head)
    for name, s in out["ways"].items():
        def g(k, fmt="{:.1f}"):
            v = s.get(k)
            return "-" if v is None else fmt.format(v)
        print(f"{name:8s} {np.mean(s['blobs']):10.0f} {np.mean(s['big_pct']):6.2f} {s['matched']:8.0f} "
              f"{s['matched_all']:8.0f} {g('agree_p50', '{:.2f}'):>6s}/{g('agree_p90', '{:.2f}'):<7s} "
              f"{g('ghost_pct'):>7s} {g('found_pct'):>7s} {g('shift_vs_bg', '{:.3f}'):>6s}")


if __name__ == "__main__":
    main()
