"""What does subtracting the median background remove? Blobs that today's high-pass detects but the background-subtracted
image does not, sorted into static ones (scene, reflections, stuck bubbles) and moving ones (particles or bubbles the
background would lose), on one openptv2 case.

For each ``--test`` frame and camera:
  today      detection after the high-pass (the sequence step's default);
  bg         detection after subtracting the median background (``openptv2.background``, the YAML's settings);
  lost       ``today`` blobs with no ``bg`` blob within ``--match-px``;
  static     a lost blob is static when a ``today`` blob sits within ``--match-px`` of it in at least half of the
             ``--persist`` frame offsets (default +-25, 50, 100, 200 frames): a moving particle is elsewhere by then.
Reported per camera: today / bg / lost blobs, the lost ones split static / moving, and for each group the median blob
size (px), peak above threshold in the high-passed image, and the background's brightness at the blob relative to its
surroundings (bright structure > 0). Crops of moving lost blobs (raw, background, high-pass, subtracted) go to
``--out``.

usage: uv run python bench/background_lost_blobs.py <parameters.yaml> --test F1 F2 [--out DIR] [--first F --last L]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("--test", type=int, nargs="+", required=True)
    ap.add_argument("--persist", type=int, nargs="+", default=[-200, -100, -50, -25, 25, 50, 100, 200])
    ap.add_argument("--match-px", type=float, default=1.5)
    ap.add_argument("--out", default="background_lost_blobs")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.background import (
        build_backgrounds,
        recording_frames,
        subtract_background,
    )
    from openptv2.config.parameter_manager import ParameterManager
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
        cpar, _, _, _, tpar, cals, _ = py_start_proc_c(pm)
    n_cams = len(cals)
    thr = [float(t) for t in tpar.get_grey_thresholds()][:n_cams]
    size = (pm.get_parameter("ptv") or {}).get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)
    bases = [b if b == "---" else str(yp.parent / b) for b in pm.get_parameter("sequence")["base_name"]]
    view = _ParamView(ptv=pm.get_parameter("ptv") or {}, masking={})
    available = set(recording_frames(pm))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        backgrounds, used = build_backgrounds(pm, allow_few_frames=True, log=lambda _m: None)
    structure = [bg.astype(np.float32) - median_filter(bg.astype(np.float32), 31) for bg in backgrounds]

    def read(f: int) -> list:
        with contextlib.redirect_stdout(io.StringIO()):
            return [np.asarray(x, np.uint8) for x in read_frame_images(view, bases, n_cams, f)]

    def detect(img: np.ndarray, c: int) -> tuple[np.ndarray, list]:
        with contextlib.redirect_stdout(io.StringIO()):
            t = target_recognition(img, tpar, c, cpar)
        return np.array([[x.x, x.y] for x in t]).reshape(-1, 2), list(t)

    hp_cache: dict[int, list] = {}

    def today_xy(f: int) -> list:
        if f not in hp_cache:
            raw = read(f)
            hp_cache[f] = [detect(np.asarray(simple_highpass(raw[c], cpar, size), np.uint8), c)[0] for c in range(n_cams)]
        return hp_cache[f]

    report: dict = {"case": str(yp), "background_frames": len(used), "tests": a.test, "cameras": []}
    rows = [[] for _ in range(n_cams)]
    crops = []
    for f in a.test:
        raw = read(f)
        others = [f + d for d in a.persist if f + d in available]
        for c in range(n_cams):
            hp = np.asarray(simple_highpass(raw[c], cpar, size), np.uint8)
            sub = subtract_background(raw[c], backgrounds[c])
            t_xy, t_tg = detect(hp, c)
            b_xy, _ = detect(sub, c)
            if not len(t_xy):
                continue
            if len(b_xy):
                d, _ = cKDTree(b_xy).query(t_xy, distance_upper_bound=a.match_px)
                lost = ~np.isfinite(d)
            else:
                lost = np.ones(len(t_xy), bool)
            seen = np.zeros(len(t_xy))
            for g in others:
                o = today_xy(g)[c]
                if len(o):
                    d, _ = cKDTree(o).query(t_xy, distance_upper_bound=a.match_px)
                    seen += np.isfinite(d)
            static = seen >= max(1, len(others)) / 2.0
            for i, t in enumerate(t_tg):
                yi = min(max(int(round(t.y)), 0), hp.shape[0] - 1)
                xi = min(max(int(round(t.x)), 0), hp.shape[1] - 1)
                y0, y1, x0, x1 = max(yi - 2, 0), yi + 3, max(xi - 2, 0), xi + 3
                rows[c].append((bool(lost[i]), bool(static[i]), int(t.n), float(hp[y0:y1, x0:x1].max()) - thr[c],
                                float(structure[c][yi, xi]), float(sub[y0:y1, x0:x1].max())))
                if lost[i] and not static[i] and len(crops) < 24:
                    crops.append((f, c, xi, yi, raw[c], backgrounds[c], hp, sub))
        hp_cache.clear()

    def summary(sel: list) -> dict:
        if not sel:
            return {"n": 0}
        arr = np.array([r[2:] for r in sel], float)
        return {"n": len(sel), "size_px_p50": float(np.median(arr[:, 0])),
                "peak_over_threshold_p50": round(float(np.median(arr[:, 1])), 1),
                "background_structure_p50": round(float(np.median(arr[:, 2])), 1),
                "subtracted_peak_p50": round(float(np.median(arr[:, 3])), 1)}

    for c in range(n_cams):
        r = rows[c]
        report["cameras"].append({
            "camera": c + 1,
            "kept": summary([x for x in r if not x[0]]),
            "lost_static": summary([x for x in r if x[0] and x[1]]),
            "lost_moving": summary([x for x in r if x[0] and not x[1]]),
            "threshold": thr[c],
        })
    (out_dir / "lost_blobs.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    save_crops(out_dir, crops)


def save_crops(out_dir: Path, crops: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not crops:
        return
    k = 20
    fig, axs = plt.subplots(len(crops), 4, figsize=(8, 2.1 * len(crops)))
    axs = np.atleast_2d(axs)
    for row, (f, c, x, y, raw, bg, hp, sub) in enumerate(crops):
        sl = (slice(max(y - k, 0), y + k), slice(max(x - k, 0), x + k))
        for col, (img, name) in enumerate(((raw, "raw"), (bg, "background"), (hp, "high-pass"), (sub, "subtracted"))):
            ax = axs[row, col]
            crop = img[sl].astype(float)
            lo, hi = (np.percentile(crop, 1), np.percentile(crop, 99.5)) if col < 2 else (0, max(crop.max(), 1))
            ax.imshow(crop, cmap="gray", vmin=lo, vmax=max(hi, lo + 1))
            ax.plot(x - sl[1].start, y - sl[0].start, "r+", ms=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(name, fontsize=9)
        axs[row, 0].set_ylabel(f"f{f} c{c + 1}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "lost_moving_blobs.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
