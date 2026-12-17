"""A 3D animation of a trajectory store as one web page (WebGL, no library).

Every trajectory of the store plays with a fading tail; drag to turn, wheel or pinch to zoom, shift-drag to pan.
Colour by speed, by vertical velocity, or by the rig a trajectory came from (a merged two-rig store's
track_info/rig). Positions are packed in 0.1 mm units inside the store's bounding box (coarser for a volume wider
than 6.5 m), first point per trajectory plus int16 steps and the frame step to each point, gzipped; the page unpacks them with the browser's DecompressionStream.

    uv run python bench/trajectory_web_viewer.py STORE OUT_DIR [--title T] [--min-len 10] [--up y] \
        [--cylinder R H --cylinder-axis y --cylinder-center X Y Z]   # the chamber, mm in the store's frame

writes OUT_DIR/index.html (page content; data beside it in tracks.dat, for a web server or a published page) and
OUT_DIR/<name>.html (a whole page with the data inside: opens from disk by double-click, can be mailed).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "trajectory_web_viewer.html"
Q = 0.1  # mm per packed step (coarser when the volume is wider than 6.5 m)


def pack(store: Path, min_len: int):
    z = zarr.open(str(store), mode="r")
    t = z["trajectories"]
    tj, tm, pos = t["trajid"][:], t["time"][:].astype(np.int64), t["pos"][:].astype(np.float64)
    if np.nanmax(np.abs(pos)) < 50:  # metres
        pos = pos * 1000.0
    order = np.lexsort((tm, tj))
    tj, tm, pos = tj[order], tm[order], pos[order]
    starts = np.r_[0, np.flatnonzero(np.diff(tj)) + 1]
    lens = np.diff(np.r_[starts, len(tj)])
    rig_of = {}
    if "track_info" in z and "rig" in z["track_info"]:
        rig_of = dict(zip(z["track_info"]["trajid"][:].tolist(), z["track_info"]["rig"][:].tolist()))
    keep = lens >= min_len
    starts, lens = starts[keep], lens[keep]
    rows = np.concatenate([np.arange(s, s + n) for s, n in zip(starts, lens)])
    tj, tm, pos = tj[rows], tm[rows], pos[rows]
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    lo = pos.min(0)
    step = max(Q, float(np.ceil(np.ptp(pos, 0).max() / 65000 * 100) / 100))
    q = np.round((pos - lo) / step).astype(np.int64)
    first = q[starts].astype(np.uint16)
    d = np.diff(q, axis=0)
    inner = np.ones(len(q), bool)
    inner[starts] = False
    steps = d[inner[1:]]
    if np.abs(steps).max() > 32767:
        raise SystemExit("a step is too long for int16")
    dframe = np.diff(tm)[inner[1:]]
    if dframe.min() < 1 or dframe.max() > 255:
        raise SystemExit("frames must increase along a trajectory, by at most 255")
    f0 = int(tm.min())
    track_frame = (tm[starts] - f0).astype(np.uint16)
    track_len = lens.astype(np.uint16)
    track_rig = np.array([rig_of.get(int(i), 0) for i in tj[starts]], np.uint8)
    blob = b"".join([track_frame.tobytes(), track_len.tobytes(), first.tobytes(), steps.astype(np.int16).tobytes(),
                     track_rig.tobytes(), dframe.astype(np.uint8).tobytes()])
    meta = dict(
        n_tracks=int(len(lens)), n_points=int(len(q)), f0=f0, n_frames=int(tm.max() - f0 + 1),
        lo=lo.round(3).tolist(), q=step, size=np.ptp(pos, 0).round(1).tolist(),
        has_rig=bool(rig_of), median_len=int(np.median(lens)), min_len=min_len,
    )
    return gzip.compress(blob, 9), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--title", default="Bubble trajectories")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--fps", type=float, default=10.0, help="recording frame rate [Hz]")
    ap.add_argument("--up", default="y", choices=["x", "y", "z"])
    ap.add_argument("--name", default="trajectories_3d")
    ap.add_argument("--b64", action="store_true", help="data beside index.html as base64 text (tracks.txt)")
    ap.add_argument("--cylinder", type=float, nargs=2, metavar=("R", "H"), help="draw a cylindrical chamber [mm]")
    ap.add_argument("--cylinder-axis", default="y", choices=["x", "y", "z"])
    ap.add_argument("--cylinder-center", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"))
    args = ap.parse_args()
    data, meta = pack(args.store, args.min_len)
    meta.update(title=args.title, subtitle=args.subtitle, fps=args.fps, up=args.up)
    lo, hi = np.array(meta["lo"]), np.array(meta["lo"]) + np.array(meta["size"])
    if args.cylinder:
        r, h = args.cylinder
        ax = "xyz".index(args.cylinder_axis)
        c = np.array(args.cylinder_center)
        ext = np.full(3, r)
        ext[ax] = h / 2
        lo, hi = np.minimum(lo, c - ext), np.maximum(hi, c + ext)
        meta["chamber"] = dict(r=r, h=h, axis=args.cylinder_axis, c=c.tolist())
    meta.update(view_lo=lo.round(3).tolist(), view_size=(hi - lo).round(3).tolist())
    page = TEMPLATE.read_text()
    page = page.replace("__TITLE__", args.title).replace("/*__META__*/null", json.dumps(meta))
    args.out.mkdir(parents=True, exist_ok=True)
    b64 = json.dumps(base64.b64encode(data).decode())
    web = page
    if args.b64:
        (args.out / "tracks.txt").write_text(json.loads(b64))
        web = page.replace(json.dumps(meta), json.dumps({**meta, "data_url": "tracks.txt"}))
    else:
        (args.out / "tracks.dat").write_bytes(data)
    (args.out / "index.html").write_text(web.replace("/*__DATA__*/null", "null"))
    whole = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
             '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
             '<style>html,body{margin:0}</style>\n</head>\n<body>\n'
             + page.replace("/*__DATA__*/null", b64) + "\n</body>\n</html>\n")
    (args.out / f"{args.name}.html").write_text(whole)
    print(f"{meta['n_tracks']} trajectories, {meta['n_points']} points, frames {meta['f0']}+{meta['n_frames']}; "
          f"data {len(data) / 1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
