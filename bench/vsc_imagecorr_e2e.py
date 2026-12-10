"""End-to-end truth test: particles moving in a vortex, seen by 4 cameras whose models are off; corrected from matched
particles or from image correlation; then matching, tracking, and scores against the truth.
usage: uv run python bench/vsc_imagecorr_e2e.py <n_particles> [frames] [seed] [band_px | auto]
(band: by default 4.7 x the median distance of matched points; a number: that band for every set but "off"; auto: the
band from all candidates, no matching, ``vsc.autoband.band_from_candidates``, for every set)
(docs/plans/2026-12-08-image-correlation-self-calibration.md, "End to end")."""
import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
from scipy.signal import savgol_filter  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from openptv2 import rectify  # noqa: E402
from openptv2.algorithms.parameters import TargetPar  # noqa: E402
from openptv2.loco import project_pixels  # noqa: E402
from openptv2.plugins.two_phase_tracking import track_store  # noqa: E402
from openptv2.recorrespond import correspond_frame, write_store  # noqa: E402
from openptv2.segmentation import target_recognition  # noqa: E402
from openptv2.storage import RunStore  # noqa: E402
from openptv2.synthetic_rig import cavity_rig  # noqa: E402
from openptv2.vsc import imagecorr as ic  # noqa: E402
from openptv2.vsc.autoband import band_from_candidates  # noqa: E402
from openptv2.vsc.correct import correct_jointly  # noqa: E402
from openptv2.vsc.frame import _project, _triangulate  # noqa: E402
from openptv2.vsc.select import CANDIDATES  # noqa: E402

SHAPE = (256, 320)
Z = (-8.0, 8.0)
BOX = np.array([[-14, 14], [-12, 12], [-8, 8]])
WORK = os.environ.get("E2E_WORK", os.path.join(tempfile.gettempdir(), "imagecorr_e2e"))
OM0, R, W = 0.12, 8.0, 0.04      # vortex: angular speed [rad/frame] at the axis, core radius [mm]; vertical wave [mm/frame]
TRACK = dict(angle=120.0, dacc=0.3, dvxmax=0.6, dvxmin=-0.6, dvymax=0.6, dvymin=-0.6, dvzmax=0.6, dvzmin=-0.6,
             flagNewParticles=True, track_mode=0, corrective_passes=1, corrective_release_ghosts=True,
             corrective_forward=True)
TPAR = TargetPar(gvthres=[30] * 4, discont=40, nnmin=3, nnmax=80, nxmin=1, nxmax=15, nymin=1, nymax=15, sumg_min=60,
                 cr_sz=2)


def velocity(p):
    x, y = p[:, 0], p[:, 1]
    om = OM0 * np.exp(-(x**2 + y**2) / R**2)
    return np.column_stack([-om * y, om * x, W * np.sin(np.pi * x / 14.0)])


def paths(n, frames, rng):
    p = rng.uniform(BOX[:, 0], BOX[:, 1], (n, 3))
    out = [p.copy()]
    for _ in range(frames - 1):
        for _ in range(4):  # RK4, 4 sub-steps per frame
            h = 0.25
            k1 = velocity(p)
            k2 = velocity(p + h / 2 * k1)
            k3 = velocity(p + h / 2 * k2)
            k4 = velocity(p + h * k3)
            p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(p.copy())
    return out


def render(px, rng, sigma=1.0):
    ok = np.isfinite(px[:, 0]) & (px[:, 0] > -4) & (px[:, 0] < SHAPE[1] + 4) & (px[:, 1] > -4) & (px[:, 1] < SHAPE[0] + 4)
    px = px[ok]
    amp = rng.uniform(120, 220, len(px))
    off = np.arange(-4, 5)
    r = np.floor(px[:, 1] - 0.5).astype(int)[:, None, None] + off[None, :, None]
    c = np.floor(px[:, 0] - 0.5).astype(int)[:, None, None] + off[None, None, :]
    r, c = np.broadcast_arrays(r, c)
    val = amp[:, None, None] * np.exp(-((c + 0.5 - px[:, 0, None, None]) ** 2 + (r + 0.5 - px[:, 1, None, None]) ** 2)
                                      / (2 * sigma**2))
    keep = (r >= 0) & (r < SHAPE[0]) & (c >= 0) & (c < SHAPE[1])
    im = np.zeros(SHAPE)
    np.add.at(im, (r[keep], c[keep]), val[keep])
    im += rng.normal(0, 2.0, SHAPE) + 5
    return np.clip(im, 0, 255)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def match(src, frames, cals, cpar, vpar, band_px):
    vp = copy.deepcopy(vpar)
    vp.eps0 = band_px * float(cpar.pix_x)
    return {f: quiet(correspond_frame, src, f, cpar, cals, vp) for f in frames}


def full_quads(src, results):
    out = []
    for f, (_, ids) in results.items():
        ids = np.asarray(ids)[:, :4]
        full = (ids >= 0).all(axis=1)
        tg = [np.asarray(src.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(4)]
        out.append(np.stack([tg[c][ids[full, c], 1:3] for c in range(4)], axis=1))
    return np.concatenate(out)


def needed_band(quads, cals, cpar, vpar):
    """The band the matched particles ask for: 4.7 x the median distance from the partners' epipolar lines, for the
    camera pair that needs most."""
    need = []
    for a in range(4):
        for b in range(4):
            if a != b:
                _, signed, _, _ = rectify.epipolar_offsets(quads[:, a], quads[:, b], cals[a], cals[b], cpar, Z)
                need.append(4.7 * np.nanmedian(np.abs(signed)))
    return float(np.clip(max(need), 0.7, 4.0))


def calibration_quality(cals, rig, cpar, vpar, pts):
    """Of true correspondences (truth projections): median reprojection miss [px] and median 3D error [um]."""
    obs = np.stack([rig.project_cam(c, pts) for c in range(4)], axis=1)
    inside = np.all((obs[..., 0] > 2) & (obs[..., 0] < SHAPE[1] - 2) & (obs[..., 1] > 2) & (obs[..., 1] < SHAPE[0] - 2),
                    axis=1)
    obs, pts = obs[inside], pts[inside]
    x = _triangulate(obs, cals, cpar, vpar)
    miss = np.linalg.norm(_project(x, cals, cpar) - obs, axis=2)
    return float(np.nanmedian(miss)), float(1000 * np.nanmedian(np.linalg.norm(x - pts, axis=1)))


def target(rig, rng):
    """A calibration target: two planes in the middle of the volume, known coordinates with small errors, seen with
    0.15 px centroid noise."""
    g = np.array([[x, y, z] for x in np.arange(-6, 6.1, 2) for y in np.arange(-6, 6.1, 2) for z in (-4.0, 4.0)])
    flawed = g + rng.normal(0, 0.02, g.shape)
    flawed[:, 2] += np.where(g[:, 2] > 0, 0.03, -0.03)  # the planes' depths a little off
    out = []
    for c in range(4):
        px = rig.project_cam(c, g) + rng.normal(0, 0.15, (len(g), 2))
        ok = np.isfinite(px[:, 0])
        out.append((flawed[ok], px[ok]))
    return out


def fix_particles(cals, src, frames, cpar, vpar, anchors, rounds=2):
    band = 3.3
    for _ in range(rounds):
        q = full_quads(src, match(src, frames, cals, cpar, vpar, band))
        fit = quiet(correct_jointly, cals, cpar, vpar, q, anchors=anchors, free=CANDIDATES["exterior"],
                    anchor_share=0.05, max_points=3000, iterations=20)
        cals = fit.cals
        band = needed_band(full_quads(src, match(src, frames, cals, cpar, vpar, 3.3)), cals, cpar, vpar)
    return cals


def virtual_observations(images, cals, cpar, planes=(-4.0, 0.0, 4.0), size=32, step=16):
    """Per camera pair (A, B), plane and window with a band: a two-camera observation with the measured offset (camera A
    at the window centre, camera B where the offset puts its partner; the other cameras NaN). Only the offset across
    the epipolar line is measured; with two cameras the position along it is taken up by the point's depth."""
    out = []
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            for z0 in planes:
                r = ic.measure([im[a] for im in images], [im[b] for im in images], cals[a], cals[b], cpar, z0, Z,
                               size=size, step=step)
                good = np.isfinite(r.offset) & (r.coverage > 0.9) & (r.strength >= 10)
                if not good.any():
                    continue
                centres = r.centres[good]
                nrm = np.column_stack([-r.direction[good, 1], r.direction[good, 0]])
                obs = np.full((len(centres), 4, 2), np.nan)
                obs[:, a] = centres
                obs[:, b] = project_pixels(rectify.on_plane(centres - r.offset[good, None] * nrm, cals[a], cpar, z0),
                                           cals[b], cpar)
                out.append(obs[np.isfinite(obs[:, b, 0])])
    return np.concatenate(out) if out else np.zeros((0, 4, 2))


def fix_images(cals, images, cpar, vpar, anchors, rounds=2):
    for _ in range(rounds):
        obs = virtual_observations(images, cals, cpar)
        if len(obs) < 20:
            break
        fit = quiet(correct_jointly, cals, cpar, vpar, obs, anchors=anchors, free=CANDIDATES["exterior"],
                    anchor_share=0.05, max_points=3000, iterations=20)
        cals = fit.cals
    return cals


def score(store, frames, truth, truth_px):
    """Points, trajectories, velocity and acceleration against the truth. A point is right when all its blobs are
    images of one particle (each blob the nearest particle image within 1.5 px)."""
    links = {}
    for f in frames:
        prev, nxt, pos = (np.asarray(v) for v in store.read_linkage(f))
        links[f] = (prev.astype(int), nxt.astype(int), pos)
    ident = {}
    n_pts = n_right = 0
    for f in frames:
        _, ids = store.read_correspondences(f)
        ids = np.asarray(ids)[:, :4]
        who = np.full(ids.shape, -2)
        for c in range(4):
            tg = np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"])
            has = ids[:, c] >= 0
            if has.any():
                d, i = cKDTree(np.nan_to_num(truth_px[f][c], nan=1e9)).query(tg[ids[has, c], 1:3])
                who[has, c] = np.where(d < 1.5, i, -1)
        first = np.where(who >= 0, who, np.iinfo(int).max).min(axis=1)
        same = np.all((who == -2) | (who == first[:, None]), axis=1) & (first < np.iinfo(int).max)
        ident[f] = np.where(same, first, -1)
        assert len(ident[f]) == len(links[f][2])
        n_pts += len(ids)
        n_right += int(same.sum())
    seen = {f: np.zeros(len(links[f][2]), bool) for f in frames}
    tracks = []
    for f0 in frames:
        for j in range(len(links[f0][2])):
            if seen[f0][j] or (f0 != frames[0] and links[f0][0][j] >= 0):
                continue
            pts, ids, fs, f, k = [], [], [], f0, j
            while True:
                seen[f][k] = True
                pts.append(links[f][2][k])
                ids.append(ident[f][k])
                fs.append(f)
                nk = links[f][1][k]
                if nk < 0 or f + 1 not in links or nk >= len(links[f + 1][2]):
                    break
                f, k = f + 1, nk
            tracks.append((np.array(pts), np.array(ids), np.array(fs)))
    long = [t for t in tracks if len(t[0]) >= 5]
    pure = [t for t in long if (t[1] >= 0).all() and (t[1] == t[1][0]).all()]
    ghost_tracks = [t for t in long if (t[1] < 0).mean() > 0.5]
    pos_err, vel_err, acc_err = [], [], []
    for p, ids, fs in pure:
        if len(p) < 9:
            continue
        true = np.array([truth[f][ids[0]] for f in fs])
        pos_err.append(np.linalg.norm(p - true, axis=1))
        for d, store_ in ((1, vel_err), (2, acc_err)):
            est = savgol_filter(p, 9, 3, deriv=d, axis=0)
            ref = savgol_filter(true, 9, 3, deriv=d, axis=0)
            store_.append(np.linalg.norm(est - ref, axis=1)[4:-4])
    rms = lambda xs: float(np.sqrt(np.mean(np.concatenate(xs) ** 2))) if xs else float("nan")  # noqa: E731
    covered = sum(len(t[0]) for t in pure)
    return dict(points=n_pts / len(frames), ghost_pts=100 * (1 - n_right / max(n_pts, 1)),
                tracks5=len(long), pure5=len(pure), ghost_tracks5=len(ghost_tracks),
                mean_len_pure=float(np.mean([len(t[0]) for t in pure])) if pure else 0.0,
                covered=covered, pos_um=1000 * rms(pos_err), vel_um=1000 * rms(vel_err), acc_um=1000 * rms(acc_err))


def main():
    n = int(sys.argv[1])
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rig = quiet(cavity_rig, imx=SHAPE[1], imy=SHAPE[0])
    cpar, vpar = rig.cpar, rig.vpar
    frames = list(range(1, n_frames + 1))
    pos = paths(n, n_frames, rng)
    truth = dict(zip(frames, pos))
    shutil.rmtree(WORK, ignore_errors=True)
    src = RunStore(f"{WORK}/src.zarr", mode="w")
    images = []
    truth_px = {}
    vis = 0
    for f in frames:
        proj = [rig.project_cam(c, truth[f]) for c in range(4)]
        truth_px[f] = proj
        ims = [render(proj[c], rng) for c in range(4)]
        images.append(ims)
        for c in range(4):
            src.write_targets(c, f, quiet(target_recognition, ims[c].astype(np.uint8), TPAR, c, cpar))
        vis += int(((proj[0][:, 0] > 0) & (proj[0][:, 0] < SHAPE[1]) & (proj[0][:, 1] > 0) & (proj[0][:, 1] < SHAPE[0])).sum())
    ppp = vis / n_frames / (SHAPE[0] * SHAPE[1])
    # cameras off: every camera turned and moved a little (about 0.5-1 px between cameras)
    # the same error and the same target at every density (their own random streams)
    err_rng = np.random.default_rng(100 + seed)
    bad = [copy.deepcopy(c) for c in rig.cals]
    for c in bad:
        c.set_angles(np.array(c.get_angles(), float) + err_rng.normal(0, 0.00012, 3))
        c.set_pos(np.array(c.get_pos(), float) + err_rng.normal(0, 0.03, 3))
    anchors = target(rig, np.random.default_rng(200 + seed))
    sets = {"exact": rig.cals, "off": bad}
    t = time.time()
    sets["fixed from particles"] = fix_particles(bad, src, frames, cpar, vpar, anchors)
    t_part = time.time() - t
    t = time.time()
    sets["fixed from images"] = fix_images(bad, images, cpar, vpar, anchors)
    t_img = time.time() - t
    allpts = np.concatenate(pos[::5])
    rows = []
    for name, cals in sets.items():
        miss, err3d = calibration_quality(cals, rig, cpar, vpar, allpts)
        q = full_quads(src, match(src, frames[:10], cals, cpar, vpar, 3.3))
        band = needed_band(q, cals, cpar, vpar)
        if len(sys.argv) > 4 and sys.argv[4] == "auto":
            blobs = [[np.asarray(src.root[f"targets/cam_{c}/frame_{f:06d}"])[:, 1:3] for c in range(4)]
                     for f in frames[:10]]
            band = min(band_from_candidates(blobs, cals, cpar, Z)[0], 4.0)
        elif len(sys.argv) > 4 and name != "off":  # a band chosen by hand for the calibrated cameras
            band = float(sys.argv[4])
        results = match(src, frames, cals, cpar, vpar, band)
        dst = RunStore(f"{WORK}/{name.replace(' ', '_')}.zarr", mode="w")
        write_store(src, dst, results)
        store = RunStore(f"{WORK}/{name.replace(' ', '_')}.zarr")
        quiet(track_store, store, frames, dict(TRACK), cals, cpar)
        s = score(store, frames, truth, truth_px)
        rows.append(dict(cameras=name, miss_px=round(miss, 3), err3d_um=round(err3d, 1), band_px=round(band, 2),
                         **{k: round(v, 1) if isinstance(v, float) else v for k, v in s.items()}))
    print(json.dumps(dict(n=n, ppp=round(ppp, 4), frames=n_frames, seed=seed, t_fix_particles=round(t_part),
                          t_fix_images=round(t_img), t_total=round(time.time() - t0), rows=rows)))


if __name__ == "__main__":
    main()
