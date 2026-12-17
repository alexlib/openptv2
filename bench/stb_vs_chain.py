"""Shake-The-Box against openptv2's chain (matching with the band from all candidates + two_phase tracking) on the
end-to-end bench (cavity rig, refraction, summed light, noise; vortex flow; exact cameras), scored against the truth
two ways: ``3d``, a point is right within half a pixel (sideways) of a true particle; ``image``, a point is right when
its images lie within half a pixel of one true particle's images in every camera that sees that particle. The rig sees
depth (z) about five times less sharply than sideways (0.1 mm moves the images 0.2 px in z, 1 px in x), so ``3d`` calls
a particle wrong for a depth error no camera can see; ``image`` still calls a ghost (images of different particles)
wrong.
usage: uv run python bench/stb_vs_chain.py <n_particles> [frames] [seed] [--light frame|camera|particle]

``--light``: how bright each particle is. ``frame`` (the bench's own): drawn anew for every camera and frame;
``camera``: one brightness per particle and camera, kept over time (real scattering: it differs between viewing
directions but changes slowly); ``particle``: one brightness per particle, the same in every camera and frame (test_STB).
(docs/plans/2026-12-10-shake-the-box.md, S3)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

warnings.simplefilter("ignore")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e2e", HERE / "vsc_imagecorr_e2e.py")
e2e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e)

from openptv2.recorrespond import write_store  # noqa: E402
from openptv2.stb import image_model as im  # noqa: E402
from openptv2.stb.shake import pixel_size_mm  # noqa: E402
from openptv2.stb.tracking import ShakeTheBox  # noqa: E402
from openptv2.storage import RunStore  # noqa: E402
from openptv2.vsc.autoband import band_from_candidates  # noqa: E402


def chain_tracks(store, frames):
    links = {}
    for f in frames:
        prev, nxt, pos = (np.asarray(v) for v in store.read_linkage(f))
        links[f] = (prev.astype(int), nxt.astype(int), pos)
    seen = {f: np.zeros(len(links[f][2]), bool) for f in frames}
    out = []
    for f0 in frames:
        for j in range(len(links[f0][2])):
            if seen[f0][j] or (f0 != frames[0] and links[f0][0][j] >= 0):
                continue
            pts, fs, f, k = [], [], f0, j
            while True:
                seen[f][k] = True
                pts.append(links[f][2][k])
                fs.append(f)
                nk = links[f][1][k]
                if nk < 0 or f + 1 not in links or nk >= len(links[f + 1][2]):
                    break
                f, k = f + 1, nk
            out.append((np.array(pts), np.array(fs)))
    return out, {f: links[f][2] for f in frames}


def identity_3d(truth, tol):
    trees = {f: cKDTree(truth[f]) for f in truth}

    def who(p, f):
        if not len(p):
            return np.zeros(0, int)
        d, i = trees[f].query(p)
        return np.where(d < tol[f][i], i, -1)
    return who


def identity_image(truth, rig, reach_mm=1.0, k=6, tol_px=0.5):
    """``who(points, frame)``: the true particle whose images are all within ``tol_px`` of the point's (worst camera
    among those that see the particle; the best of the ``k`` nearest in 3D), or -1."""
    trees = {f: cKDTree(truth[f]) for f in truth}
    tpx = {f: np.stack([rig.project_cam(c, truth[f]) for c in range(4)], 1) for f in truth}
    inside = {f: np.isfinite(q).all(2) & (q[..., 0] > 0) & (q[..., 0] < e2e.SHAPE[1]) & (q[..., 1] > 0)
              & (q[..., 1] < e2e.SHAPE[0]) for f, q in tpx.items()}

    def who(p, f):
        if not len(p):
            return np.zeros(0, int)
        _, i = trees[f].query(p, k=k, distance_upper_bound=reach_mm)
        n = len(truth[f])
        ok = i < n
        i = np.where(ok, i, 0)
        q = np.stack([rig.project_cam(c, p) for c in range(4)], 1)  # (N, 4, 2)
        d = np.linalg.norm(q[:, None] - tpx[f][i], axis=-1)  # (N, k, 4)
        worst = np.where(inside[f][i] & np.isfinite(d), d, 0.0).max(axis=-1)
        worst = np.where(ok & (inside[f][i].sum(-1) >= 2), worst, np.inf)
        best = worst.argmin(axis=1)
        rows = np.arange(len(p))
        return np.where(worst[rows, best] < tol_px, i[rows, best], -1)
    return who


def score(tracks, points, truth, who):
    frames = sorted(truth)

    pw = {f: who(np.asarray(points[f]).reshape(-1, 3), f) for f in frames}
    long, clean = [], []
    for p, fs in tracks:
        if len(p) < 5:
            continue
        ids = np.array([who(p[k : k + 1], int(f))[0] for k, f in enumerate(fs)])
        long.append(ids)
        if (ids >= 0).all() and (ids == ids[0]).all():
            clean.append((p, fs, ids[0]))
    vel, acc = [], []
    for p, fs, pid in clean:
        if len(p) >= 9:
            true = np.array([truth[int(f)][pid] for f in fs])
            for deriv, out in ((1, vel), (2, acc)):
                out.append(np.linalg.norm(savgol_filter(p, 9, 3, deriv=deriv, axis=0)
                                          - savgol_filter(true, 9, 3, deriv=deriv, axis=0), axis=1)[4:-4])

    def rms(xs):
        return float(np.sqrt(np.mean(np.concatenate(xs) ** 2))) if xs else float("nan")

    lengths = np.array([len(c[0]) for c in clean]) if clean else np.zeros(1)
    return dict(points=sum(len(pw[f]) for f in frames) / len(frames),
                ghosts_pct=100 * float(np.mean(np.concatenate([pw[f] < 0 for f in frames]))),
                found_pct=100 * float(np.mean([len(np.unique(pw[f][pw[f] >= 0])) / len(truth[f]) for f in frames])),
                clean_share_pct=100 * len(clean) / max(len(long), 1),
                clean_points_per_frame=float(lengths.sum()) / len(frames) if clean else 0.0,
                clean_len_median=float(np.median(lengths)), vel_um=1000 * rms(vel), acc_um=1000 * rms(acc))


def render(px, amp, rng, sigma=1.0):
    """The bench's image (``e2e.render``) with the brightness given per particle."""
    ok = np.isfinite(px[:, 0]) & (px[:, 0] > -4) & (px[:, 0] < e2e.SHAPE[1] + 4) & (px[:, 1] > -4) & (
        px[:, 1] < e2e.SHAPE[0] + 4)
    px, amp = px[ok], amp[ok]
    off = np.arange(-4, 5)
    r = np.floor(px[:, 1] - 0.5).astype(int)[:, None, None] + off[None, :, None]
    c = np.floor(px[:, 0] - 0.5).astype(int)[:, None, None] + off[None, None, :]
    r, c = np.broadcast_arrays(r, c)
    val = amp[:, None, None] * np.exp(-((c + 0.5 - px[:, 0, None, None]) ** 2 + (r + 0.5 - px[:, 1, None, None]) ** 2)
                                      / (2 * sigma**2))
    keep = (r >= 0) & (r < e2e.SHAPE[0]) & (c >= 0) & (c < e2e.SHAPE[1])
    im = np.zeros(e2e.SHAPE)
    np.add.at(im, (r[keep], c[keep]), val[keep])
    im += rng.normal(0, 2.0, e2e.SHAPE) + 5
    return np.clip(im, 0, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("frames", type=int, nargs="?", default=30)
    ap.add_argument("seed", type=int, nargs="?", default=0)
    ap.add_argument("--light", choices=("frame", "camera", "particle"), default="frame")
    a = ap.parse_args()
    n, n_frames, seed = a.n, a.frames, a.seed
    rng = np.random.default_rng(seed)
    rig = e2e.quiet(e2e.cavity_rig, imx=e2e.SHAPE[1], imy=e2e.SHAPE[0])
    cpar, vpar, cals = rig.cpar, rig.vpar, rig.cals
    frames = list(range(1, n_frames + 1))
    pos = e2e.paths(n, n_frames, rng)
    truth = dict(zip(frames, pos, strict=True))
    work = Path(os.environ.get("STB_WORK", tempfile.mkdtemp()))
    shutil.rmtree(work, ignore_errors=True)
    src = RunStore(str(work / "src.zarr"), mode="w")
    images = {}
    fixed = rng.uniform(120, 220, (n, 4)) if a.light == "camera" else np.repeat(rng.uniform(120, 220, (n, 1)), 4, 1)
    for f in frames:
        amp = rng.uniform(120, 220, (n, 4)) if a.light == "frame" else fixed
        images[f] = [render(rig.project_cam(c, truth[f]), amp[:, c], rng) for c in range(4)]
        for c in range(4):
            src.write_targets(c, f, e2e.quiet(e2e.target_recognition, images[f][c].astype(np.uint8), e2e.TPAR, c, cpar))
    tol = {f: 0.5 * pixel_size_mm(truth[f], cals, cpar) for f in frames}
    whos = {"3d": identity_3d(truth, tol), "image": identity_image(truth, rig)}
    rows = {}
    # openptv2's chain: band from all candidates, two_phase
    t0 = time.time()
    blobs = [[np.asarray(src.root[f"targets/cam_{c}/frame_{f:06d}"])[:, 1:3] for c in range(4)] for f in frames[:10]]
    band = min(band_from_candidates(blobs, cals, cpar, e2e.Z)[0], 4.0)
    results = e2e.match(src, frames, cals, cpar, vpar, band)
    dst = RunStore(str(work / "chain.zarr"), mode="w")
    write_store(src, dst, results)
    store = RunStore(str(work / "chain.zarr"))
    e2e.quiet(e2e.track_store, store, frames, dict(e2e.TRACK), cals, cpar)
    tracks, points = chain_tracks(store, frames)
    secs = round(time.time() - t0)
    for name, who in whos.items():
        rows[f"openptv2 chain, {name}"] = dict(band_px=round(band, 2), seconds=secs, **score(tracks, points, truth, who))
    # Shake-The-Box
    t0 = time.time()
    first = images[frames[0]]
    sig, peak = zip(*[im.fit_width(first[c], np.asarray(src.root[f"targets/cam_{c}/frame_{frames[0]:06d}"])[:, 1:3])
                      for c in range(4)])
    model = im.ParticleImage(sig, peak, radius=3, compose="sum")
    vp = e2e.copy.deepcopy(vpar)
    vp.eps0 = band * float(cpar.pix_x)
    stb = ShakeTheBox(model, cals, cpar, vp, e2e.TPAR, max_disp=0.6)
    for f in frames:
        stb.process(f, images[f])
    tracks = stb.tracks()
    points = {f: [] for f in frames}
    for p, fs in tracks:
        for k, f in enumerate(fs):
            points[int(f)].append(p[k])
    secs = round(time.time() - t0)
    for name, who in whos.items():
        rows[f"shake-the-box, {name}"] = dict(seconds=secs, **score(tracks, points, truth, who))
    ppp = np.mean([np.sum(np.isfinite(rig.project_cam(0, truth[f])[:, 0])) for f in frames]) / (e2e.SHAPE[0] * e2e.SHAPE[1])
    print(json.dumps(dict(n=n, seed=seed, light=a.light, frames=n_frames, ppp_cam0=round(float(ppp), 4),
                          rows={k: {kk: round(v, 2) if isinstance(v, float) else v for kk, v in r.items()}
                                for k, r in rows.items()})))
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
