"""Trajectory fit to image points (openptv2.trajectory_fit), on paths whose truth is known: what it gains, whether its
standard errors are right, and when it says it does not apply."""

import contextlib
import io

import numpy as np
import pytest

from openptv2 import trajectory_fit as tf
from openptv2.storage import RunStore
from openptv2.synthetic_rig import cavity_rig

NOISE = 0.15


@pytest.fixture(scope="module")
def rig():
    with contextlib.redirect_stdout(io.StringIO()):
        return cavity_rig()


def paths(n, frames, seed=0, speed=0.3, accel=0.02, wiggle=0.0, period=5.0):
    """Quadratic paths (n, frames, 3), with an optional oscillation the cubic cannot follow; and v, a per frame."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[None, :, None] - frames // 2
    x0 = rng.uniform(-20, 20, (n, 1, 3))
    v = rng.normal(0, speed, (n, 1, 3))
    a = rng.normal(0, accel, (n, 1, 3))
    phase = rng.uniform(0, 6.3, (n, 1, 3))
    w = 2 * np.pi / period
    x = x0 + v * t + 0.5 * a * t**2 + wiggle * np.sin(w * t + phase)
    vel = v + a * t + wiggle * w * np.cos(w * t + phase)
    acc = a - wiggle * w**2 * np.sin(w * t + phase)
    return x, vel, acc


def tracks(rig, x, detect=1.0, wrong=0.0, seed=1, lengths=None):
    """Tracks as :func:`trajectory_fit.read_tracks` would give them, with centroid noise, missed and wrong blobs."""
    rng = np.random.default_rng(seed)
    n, frames, _ = x.shape
    with contextlib.redirect_stdout(io.StringIO()):
        px = rig.observe(x.reshape(-1, 3), NOISE, rng).reshape(n, frames, -1, 2)
    off = rng.random(px.shape[:3]) < wrong
    angle = rng.uniform(0, 2 * np.pi, px.shape[:3])
    px[off] += 1.5 * np.stack([np.cos(angle), np.sin(angle)], axis=3)[off]
    px[rng.random(px.shape[:3]) > detect] = np.nan
    stored = x + rng.normal(0, [0.02, 0.02, 0.08], x.shape)  # what a per-frame triangulation would have stored
    t = np.tile(np.arange(frames), n)
    return tf.Tracks(np.repeat(np.arange(n), frames), t, np.zeros(n * frames, int), stored.reshape(-1, 3),
                     px.reshape(n * frames, -1, 2))


def centre_errors(fit, x, v, a):
    """RMS error of position, velocity, acceleration at each path's middle frame."""
    n, frames, _ = x.shape
    mid = np.arange(n) * frames + frames // 2
    return [float(np.sqrt(np.nanmean(np.sum((got[mid] - true[:, frames // 2]) ** 2, axis=1))))
            for got, true in ((fit.pos, x), (fit.vel, v), (fit.acc, a))]


def test_errors_and_their_estimates(rig):
    x, v, a = paths(600, 9)
    fit = tf.fit_tracks(tracks(rig, x), rig.cals, rig.cpar)
    assert abs(fit.noise_px - NOISE) < 0.15 * NOISE
    assert fit.model_ratio < tf.MODEL_RATIO_LIMIT and not fit.warnings()
    mid = np.arange(600) * 9 + 4
    for got, true, sigma in ((fit.pos, x, fit.sigma_pos), (fit.vel, v, fit.sigma_vel), (fit.acc, a, fit.sigma_acc)):
        ratio = np.std((got[mid] - true[:, 4]) / sigma[mid], axis=0)
        assert np.all((ratio > 0.8) & (ratio < 1.3)), ratio  # the predicted standard error is the real one
    assert (fit.flag[mid] & tf.END).sum() == 0 and (fit.flag[::9] & tf.END).all()
    assert np.mean((fit.flag & tf.POOR) > 0) < 0.01


def test_errors_that_repeat_from_frame_to_frame(rig):
    """As on real recordings: most of a blob's error depends on where it is in the image. It stays in the position and
    hardly reaches the velocities, and the standard errors say so."""
    x, v, a = paths(800, 9, speed=0.1, accel=0.005)
    tr = tracks(rig, x)  # NOISE px of independent noise
    phase = np.random.default_rng(7).uniform(0, 6.3, (4, 2, 2))
    exact = rig.observe(x.reshape(-1, 3), 0.0, np.random.default_rng(0))
    fixed = 0.3 * np.stack([np.sin(exact[:, c] / 40.0 + phase[c, 0]) * np.sin(exact[:, c, ::-1] / 55.0 + phase[c, 1])
                            for c in range(4)], axis=1)
    obs = tr.obs + fixed
    fit = tf.fit_tracks(tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos, obs), rig.cals, rig.cpar)
    assert fit.persists > 0.3 and fit.correlation[4] > 0.3
    mid = np.arange(800) * 9 + 4
    for got, true, sigma, low, high in ((fit.pos, x, fit.sigma_pos, 0.7, 1.4), (fit.vel, v, fit.sigma_vel, 0.7, 1.6),
                                        (fit.acc, a, fit.sigma_acc, 0.7, 1.6)):
        ratio = np.std((got[mid] - true[:, 4]) / sigma[mid], axis=0)
        assert np.all((ratio > low) & (ratio < high)), (ratio, fit.persists)


def test_error_that_fades_over_a_few_frames(rig):
    """As the blob-shape part on wp1/wp2: the error of a blob is 0.8^lag the same ``lag`` frames later. Treating it as
    independent understates the velocity and acceleration errors; the measured fading gets them right."""
    x, v, a = paths(1500, 9)
    n, frames, _ = x.shape
    with contextlib.redirect_stdout(io.StringIO()):
        exact = rig.observe(x.reshape(-1, 3), 0.0, np.random.default_rng(0)).reshape(n, frames, -1, 2)
    rng = np.random.default_rng(3)
    noise = np.zeros_like(exact)
    noise[:, 0] = rng.normal(0, NOISE, noise[:, 0].shape)
    for f in range(1, frames):
        noise[:, f] = 0.8 * noise[:, f - 1] + np.sqrt(1 - 0.8**2) * rng.normal(0, NOISE, noise[:, f].shape)
    tr = tracks(rig, x)
    fit = tf.fit_tracks(tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos, (exact + noise).reshape(n * frames, -1, 2)),
                        rig.cals, rig.cpar)
    assert abs(fit.correlation[1] - 0.8) < 0.1 and abs(fit.correlation[4] - 0.8**4) < 0.1
    mid = np.arange(n) * frames + frames // 2
    for got, true, sigma in ((fit.pos, x, fit.sigma_pos), (fit.vel, v, fit.sigma_vel), (fit.acc, a, fit.sigma_acc)):
        ratio = np.std((got[mid] - true[:, frames // 2]) / sigma[mid], axis=0)
        assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio


def test_large_blobs_count_less(rig):
    """Merged or oversized blobs (here 10 % of them, three times the error): measured from the recording, weighted
    down, and the errors stay right."""
    x, v, a = paths(1000, 9)
    n, frames, _ = x.shape
    rng = np.random.default_rng(5)
    with contextlib.redirect_stdout(io.StringIO()):
        exact = rig.observe(x.reshape(-1, 3), 0.0, rng)
    big = rng.random(exact.shape[:2]) < 0.1
    size = np.where(big, 15.0, 7.0)
    obs = exact + rng.normal(0, NOISE, exact.shape) * np.where(big, 3.0, 1.0)[..., None]
    tr = tracks(rig, x)
    weighted = tf.fit_tracks(tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos, obs, size), rig.cals, rig.cpar)
    robust = tf.fit_tracks(tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos, obs), rig.cals, rig.cpar)
    plain = tf.fit_tracks(tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos, obs), rig.cals, rig.cpar, iterations=1)
    assert 2.6 < weighted.size_factor[(12, 20)] < 3.4
    e_w, e_r, e_p = (centre_errors(f, x, v, a) for f in (weighted, robust, plain))
    assert all(w < 0.95 * r and w < 0.85 * p for w, r, p in zip(e_w, e_r, e_p))  # robust alone already gains much
    mid = np.arange(n) * frames + frames // 2
    ratio = np.std((weighted.vel[mid] - v[:, frames // 2]) / weighted.sigma_vel[mid], axis=0)
    assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio


def test_same_as_the_usual_fit_when_nothing_is_missing(rig):
    x, _, _ = paths(200, 9)
    tr = tracks(rig, x)
    fit = tf.fit_tracks(tr, rig.cals, rig.cpar, iterations=1)
    with contextlib.redirect_stdout(io.StringIO()):
        from openptv2.vsc.dumbbell import triangulate

        points = triangulate(tr.obs, rig.cals, rig.cpar, rig.vpar).reshape(x.shape)
    t = np.arange(9) - 4
    usual = np.stack([np.polynomial.polynomial.polyfit(t, p, 3)[0] for p in points])
    assert np.abs(fit.pos[4::9] - usual).max() < 0.005  # mm


def test_gains_with_missed_and_wrong_blobs(rig):
    x, v, a = paths(800, 9)
    tr = tracks(rig, x, detect=0.75, wrong=0.08)
    robust = centre_errors(tf.fit_tracks(tr, rig.cals, rig.cpar), x, v, a)
    plain = centre_errors(tf.fit_tracks(tr, rig.cals, rig.cpar, iterations=1), x, v, a)
    assert all(r < 0.8 * p for r, p in zip(robust, plain))


def test_short_tracks_are_left_as_they_were(rig):
    x, _, _ = paths(50, 4)
    tr = tracks(rig, x)
    fit = tf.fit_tracks(tr, rig.cals, rig.cpar)
    assert np.all(fit.flag == tf.SHORT) and np.array_equal(fit.pos, tr.pos) and np.isnan(fit.vel).all()


def test_five_frames_are_enough(rig):
    x, _, _ = paths(100, 5)
    fit = tf.fit_tracks(tracks(rig, x), rig.cals, rig.cpar)
    assert np.all((fit.flag & tf.SHORT) == 0) and np.isfinite(fit.vel).all()


def test_says_when_the_window_is_too_long_for_the_motion(rig):
    x, v, a = paths(300, 9, wiggle=0.25, period=5.0)
    long = tf.fit_tracks(tracks(rig, x), rig.cals, rig.cpar)
    assert long.model_ratio > tf.MODEL_RATIO_LIMIT and long.warnings()
    slow, _, _ = paths(300, 9, wiggle=0.25, period=40.0)
    assert not tf.fit_tracks(tracks(rig, slow), rig.cals, rig.cpar).warnings()


def test_warns_before_the_acceleration_is_badly_biased(rig):
    """A motion the residuals barely notice still bends the accelerations: seen by comparing two window lengths."""
    steady, _, _ = paths(600, 15)
    assert tf.window_change(tracks(rig, steady), rig.cals, rig.cpar) < tf.WINDOW_CHANGE_LIMIT
    x, _, _ = paths(600, 15, wiggle=0.25, period=14.0)
    tr = tracks(rig, x)
    assert tf.fit_tracks(tr, rig.cals, rig.cpar).model_ratio < tf.MODEL_RATIO_LIMIT
    assert tf.window_change(tr, rig.cals, rig.cpar) > tf.WINDOW_CHANGE_LIMIT


@pytest.mark.parametrize("jump, least", [(0.3, 0.8), (1.0, 0.98)])
def test_flags_a_wrong_link(rig, jump, least):
    x, _, _ = paths(600, 9)
    x[:60, 5:] += jump * np.array([0.6, -0.6, 0.53])  # the track jumps to another particle
    fit = tf.fit_tracks(tracks(rig, x, wrong=0.03), rig.cals, rig.cpar)
    poor = ((fit.flag & tf.POOR) > 0).reshape(600, 9).any(axis=1)
    assert poor[:60].mean() > least and poor[60:].mean() < 0.02


def test_stuck_particles_are_flagged_not_removed(rig):
    """Particles stuck on a wall: flagged STILL, kept, and left out of the noise estimate. A slow fluid particle
    (a fifth of the typical speed) and short still tracks are not flagged."""
    x, _, _ = paths(400, 20, speed=0.3)
    x[:40] = x[:40, :1]  # 40 stuck particles
    x[40:80] = x[40:80, :1] + 0.2 * (x[40:80] - x[40:80, :1])  # 40 slow ones
    short, _, _ = paths(30, 10, speed=0.0, accel=0.0)
    tr = tracks(rig, x)
    tr2 = tracks(rig, short, seed=4)
    both = tf.Tracks(np.r_[tr.traj, tr2.traj + 400], np.r_[tr.frame, tr2.frame], np.r_[tr.row, tr2.row],
                     np.r_[tr.pos, tr2.pos], np.r_[tr.obs, tr2.obs])
    fit = tf.fit_tracks(both, rig.cals, rig.cpar)
    still = ((fit.flag & tf.STILL) > 0)
    per_track = still[: 400 * 20].reshape(400, 20).all(axis=1)
    assert per_track[:40].all() and not per_track[40:].any()
    assert not still[400 * 20 :].any()  # shorter than STILL_FRAMES
    assert np.isfinite(fit.pos[:40 * 20]).all()  # kept
    assert abs(fit.noise_px - NOISE) < 0.15 * NOISE


def test_the_window_sweep_picks_long_windows_for_noise_and_short_ones_for_curved_paths(rig):
    """Noisy blobs and gentle motion want a long window; precise blobs and strongly curved paths a short one."""
    gentle, _, _ = paths(400, 25, speed=0.2, accel=0.002)
    _, noisy = tf.window_sweep(tracks(rig, gentle), rig.cals, rig.cpar)
    curved, _, _ = paths(400, 25, speed=0.2, accel=0.002, wiggle=0.05, period=10.0)
    tr = tracks(rig, curved)
    precise = tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos,
                        rig.observe(curved.reshape(-1, 3), 0.01, np.random.default_rng(2)).reshape(tr.obs.shape))
    table, sharp = tf.window_sweep(precise, rig.cals, rig.cpar)
    assert noisy >= 13 and sharp <= 7, (noisy, sharp, table)


def test_refuses_what_it_cannot_use(rig):
    x, _, _ = paths(20, 9)
    tr = tracks(rig, x)
    with pytest.raises(ValueError, match="window"):
        tf.fit_tracks(tr, rig.cals, rig.cpar, length=4)
    far = tf.Tracks(tr.traj, tr.frame, tr.row, tr.pos + 3.0, tr.obs)
    with pytest.raises(ValueError, match="not the ones"):
        tf.fit_tracks(far, rig.cals, rig.cpar)


def test_reads_tracks_from_a_store(rig, tmp_path):
    """Two particles over 6 frames, rows swapped every other frame: the chains and their blobs come back."""
    x, _, _ = paths(2, 6)
    store = RunStore(str(tmp_path / "run.zarr"))
    rng = np.random.default_rng(0)
    with contextlib.redirect_stdout(io.StringIO()):
        px = rig.observe(x.reshape(-1, 3), 0.0, rng).reshape(2, 6, -1, 2)
    order = [[0, 1] if f % 2 == 0 else [1, 0] for f in range(6)]
    for f in range(6):
        for c in range(4):
            arr = np.zeros((2, 8))
            arr[:, 0] = [0, 1]
            arr[:, 1:3] = px[order[f], f, c]
            store.root.require_group(f"targets/cam_{c}").create_array(f"frame_{f:06d}", data=arr)
        ids = np.tile(np.arange(2)[:, None], (1, 4))
        store.write_correspondences(f, x[order[f], f], ids)
        prev = np.array([order[f - 1].index(p) for p in order[f]]) if f else np.array([-1, -1])
        nxt = np.array([order[f + 1].index(p) for p in order[f]]) if f < 5 else np.array([-2, -2])
        store.write_linkage(f, prev, nxt, x[order[f], f])
    tr = tf.read_tracks(store, list(range(6)), 4)
    assert len(np.unique(tr.traj)) == 2 and np.all(np.bincount(tr.traj) == 6)
    for number in (0, 1):
        mine = tr.traj == number
        particle = order[0][tr.row[mine][0]]
        assert np.allclose(tr.pos[mine], x[particle]) and np.allclose(tr.obs[mine], px[particle])
    store.write_correspondences(2, x[:1, 2], np.zeros((1, 4), int))
    with pytest.raises(ValueError, match="frame 2"):
        tf.read_tracks(store, list(range(6)), 4)
