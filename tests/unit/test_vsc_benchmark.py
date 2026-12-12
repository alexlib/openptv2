"""The volume self-calibration benchmark measures what it says (openptv2.vsc.benchmark)."""

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.vsc import benchmark as b

pytestmark = pytest.mark.unit

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


@pytest.fixture(scope="module")
def setup():
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    with contextlib.redirect_stdout(io.StringIO()):
        return b.cavity_setup(particles=300, frames=2)


def test_the_true_cameras_have_no_error(setup):
    g = b.geometry(setup.rig, setup.rig.cals, setup, n=300)
    # the library's multimedia lookup table against the exact tracer: below 0.001 px
    assert g.disparity_px < 1e-3 and g.err3d_um < 0.2


@pytest.mark.parametrize("kind, size", [("drift", 1.0), ("wedge", 0.5), ("warp", 0.3)])
def test_a_case_has_the_disparity_it_asks_for(setup, kind, size):
    case = b.make_case(setup, kind, size)
    assert b.geometry(case.truth, case.model, setup, n=300).disparity_px == pytest.approx(size, rel=0.03)


def test_no_warp_is_the_plain_rig(setup):
    base = setup.rig
    plain = b.WarpedRig(**{k: getattr(base, k) for k in b.TruthRig.__dataclass_fields__})
    pts = b.volume_points(setup, 50, seed=0)
    assert np.array_equal(plain.project_cam(0, pts), base.project_cam(0, pts))


def test_a_wrong_calibration_loses_matches(setup, tmp_path):
    case = b.make_case(setup, "drift", 2.0)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        positions = b.record(setup, case.truth, tmp_path / "blobs.zarr")
        right = b.match(setup, case.truth.cals, tmp_path / "blobs.zarr", positions)
        wrong = b.match(setup, case.model, tmp_path / "blobs.zarr", positions)
    assert right["recall"] > 0.95
    assert wrong["recall"] < 0.5 * right["recall"]


def test_a_frame_change_is_told_apart_from_a_change_of_shape():
    from openptv2.vsc.frame import frame_error

    rng = np.random.default_rng(0)
    truth = rng.uniform(-30, 30, (500, 3))
    angle = 0.01
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = 1.002 * truth @ rot.T + [0.5, -0.2, 0.1]
    e = frame_error(moved, truth)
    assert e.total > 400 and e.after_rigid > 30 and e.after_similarity < 1e-6 and e.scale == pytest.approx(1 / 1.002)
    bent = truth + 0.05 * np.sin(truth / 10)
    assert frame_error(bent, truth).after_affine > 10


def test_fixing_the_cameras_with_fixed_points_keeps_the_volume(setup, tmp_path):
    from openptv2.vsc.correct import correct_with_fixed_points

    case = b.make_case(setup, "wedge", 0.5)
    pts = b.volume_points(setup, 1500, seed=4)
    observed = case.truth.observe(pts, 0.1, np.random.default_rng(1))
    ok = np.isfinite(observed).all(axis=(1, 2))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        fixed = correct_with_fixed_points(case.model, setup.rig.cpar, setup.vpar, observed[ok], rounds=3)
        before = b.geometry(case.truth, case.model, setup, n=800)
        after = b.geometry(case.truth, fixed.cals, setup, n=800)
    assert after.disparity_px < 0.1 * before.disparity_px
    assert after.err3d_um < 1.2 * before.err3d_um  # the volume stays where the starting cameras put it


def test_the_candidates_contain_the_true_matches_and_the_filters_keep_them():
    from openptv2.vsc.disparity import candidates, unambiguous

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=150, frames=1)
    case = b.make_case(s, "drift", 1.0)
    pts = b.volume_points(s, s.particles, seed=2)
    px = case.truth.project(pts)
    ok = np.isfinite(px).all(axis=(1, 2))
    px = px[ok]
    found = candidates([px[:, c] for c in range(4)], case.model, s.rig.cpar, s.vpar, band_px=3.0, box=s.box)
    true = (found.targets == found.targets[:, :1]).all(axis=1)
    assert true.sum() >= 0.95 * len(px)
    keep = unambiguous(found)
    assert true[keep].mean() > 0.95


def test_blob_tracks_follow_a_moving_particle():
    from openptv2.vsc.tracks2d import track_blobs

    rng = np.random.default_rng(3)
    start = rng.uniform(0, 500, (200, 2))
    frames = [start + k * np.array([1.5, -0.7]) for k in range(6)]
    labels = track_blobs(frames, radius_px=3.0)
    # every track keeps its particle; two blobs closer than the step are ambiguous and their tracks end
    for lab in labels[1:]:
        assert np.mean(lab == labels[0]) > 0.97
        assert len(set(lab[lab == labels[0]])) == int(np.sum(lab == labels[0]))


@pytest.mark.parametrize("amplitude, expected", [(0.0, []), (0.2, [1])])
def test_the_vibrating_camera_is_found_from_the_tracers(tmp_path, amplitude, expected):
    from openptv2.storage import RunStore
    from openptv2.vsc.motion import attribute_motion

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=400, frames=12)
    shifts = b.vibration(s.frames, len(s.rig.cals), camera=1, amplitude_px=amplitude, period_frames=6, seed=3)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, s.rig, tmp_path / "r.zarr", image_shift=shifts)
        b.match(s, s.rig.cals, tmp_path / "r.zarr", pos)
        att = attribute_motion(RunStore(str(tmp_path / "r.zarr"), mode="r"), list(pos), s.rig.cals, s.rig.cpar, s.vpar)
    assert att.moving() == expected


def test_a_wider_band_finds_more_particles_and_more_ghosts():
    from openptv2.vsc import bandsweep

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=1)
    original = s.vpar.eps0
    rows = bandsweep.sweep(s, {"none": (0.0,)}, bands_px=(0.25, 1.0, 4.0))
    assert s.vpar.eps0 == original  # the sweep leaves the parameters as it found them
    narrow, medium, wide = rows
    assert narrow.recall < 0.5 < medium.recall
    assert wide.ghost_share > medium.ghost_share


def test_heldout_evaluation_helps_frames_it_was_not_fitted_on(tmp_path):
    from openptv2.storage import RunStore
    from openptv2.vsc import heldout

    assert heldout.split_frames(list(range(100)), 10, 5) == (list(range(0, 100, 10)),
                                                             [f for f in range(100) if f % 10][::18][:5])
    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=8)
    case = b.make_case(s, "drift", 0.3)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, case.truth, tmp_path / "r.zarr")
        b.match(s, case.model, tmp_path / "r.zarr", pos)
        setting = heldout.Setting(RunStore(str(tmp_path / "r.zarr"), mode="r"), s.rig.cpar, s.vpar, case.model, {})
        frames = sorted(pos)
        train, test = heldout.split_frames(frames, 4, 3)
        variants = heldout.correct_variants(setting, train, {"exterior": "exterior"})
        text = heldout.yield_table(setting, variants, test, bands_px=(1.0,)) + heldout.change_table(setting, variants, test)
    assert not set(train) & set(test)
    assert "as calibrated" in text and "exterior" in text
    before, after = (b.geometry(case.truth, variants[k], s) for k in ("as calibrated", "exterior"))
    assert after.disparity_px < 0.5 * before.disparity_px
    assert after.err3d_um < 1.3 * before.err3d_um  # the volume stays where the calibration put it


def _choice(tmp_path, kind, size):
    from openptv2.storage import RunStore
    from openptv2.vsc import select

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=8)
    case = b.Case("none", 0.0, s.rig, list(s.rig.cals)) if kind == "none" else b.make_case(s, kind, size)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, case.truth, tmp_path / "r.zarr")
        b.match(s, case.model, tmp_path / "r.zarr", pos)
        store = RunStore(str(tmp_path / "r.zarr"), mode="r")
        s.vpar.eps0 = 1.0 * s.rig.cpar.pix_x
        return s, case, select.choose_model(store, sorted(pos), case.model, s.rig.cpar, s.vpar, folds=2, match_frames=2,
                                             bands_px=(0.5, 1.0, 2.0))


def test_an_exact_calibration_is_left_alone(tmp_path):
    from openptv2.vsc import select

    _, _, choice = _choice(tmp_path, "none", 0.0)
    assert choice.name == select.NONE
    assert "no correction" in choice.reason


def test_a_drifted_camera_gets_a_correction(tmp_path):
    from openptv2.vsc import select

    s, case, choice = _choice(tmp_path, "drift", 0.4)
    assert choice.name != select.NONE
    assert np.mean(choice.scores[choice.name]) > 0.05  # clearly more consistent matches than as calibrated
    assert "chosen" in choice.text()


def test_a_change_of_the_positions_has_the_velocity_error_it_should():
    """A shift of the volume leaves velocities alone, a scale error scales them all and no gradient, a
    rotation turns the vectors, a non-linear deformation changes the gradients."""
    from openptv2.vsc import velocity

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=600, frames=3, step_mm=0.5)
    rows = dict(velocity.analytic(s, 0.0, velocity.particle_pairs(s)))
    shift, scale = rows["shift 1 mm"], rows["scale +1 %"]
    assert abs(shift.isotropic) < 1e-9 and shift.anisotropic < 1e-9 and shift.strain < 1e-9
    assert scale.isotropic == pytest.approx(0.01, abs=1e-6) and scale.anisotropic < 1e-6
    assert scale.strain < 1e-6  # velocities and positions scale together: the gradients do not change
    rotation = rows["rotation 0.5 degree"]
    assert rotation.anisotropic == pytest.approx(np.sqrt(2) * np.radians(0.5), rel=0.02)
    assert abs(rotation.isotropic) < 1e-4  # cos(0.5 degree) - 1 is -4e-5 on two axes
    wave = rows["non-linear, 0.3 mm over one box"]
    assert wave.strain > 0.01 and wave.residual > 0.001


def test_anchor_points_tie_the_cameras_to_where_they_are_known(tmp_path):
    """Points of known position (a calibration target) fitted with the particles pull the cameras towards the
    truth there; fitted alone they do so too, the particles alone do not know about them."""
    from openptv2.calibration_consistency import collect_clean_points
    from openptv2.storage import RunStore
    from openptv2.vsc import correct

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=4)
    case = b.make_case(s, "warp", 0.4)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, case.truth, tmp_path / "r.zarr")
        b.match(s, case.model, tmp_path / "r.zarr", pos)
        observed = collect_clean_points(RunStore(str(tmp_path / "r.zarr"), mode="r"), list(pos), 4)["centre"]
        rng = np.random.default_rng(2)
        xyz = rng.uniform(-30, 30, (60, 3))
        anchors = [(xyz, case.truth.project_cam(c, xyz) + rng.normal(0, 0.1, (60, 2))) for c in range(4)]

        def residual(cals):  # px at the anchors
            return np.mean([np.linalg.norm(anchors[c][1] - b.TruthRig.from_cals(cals, s.rig.cpar).project_cam(c, xyz), axis=1).mean()
                            for c in range(4)])

        free = correct.MODELS["exterior + principal point"]
        particles_only = correct.correct_with_fixed_points(case.model, s.rig.cpar, s.vpar, observed, free=free).cals
        anchored = correct.correct_with_fixed_points(case.model, s.rig.cpar, s.vpar, observed, free=free, anchors=anchors,
                                                     anchor_share=0.5).cals
        alone = correct.fit_to_anchors(case.model, s.rig.cpar, anchors, free=free)
    assert residual(alone) < residual(anchored) < residual(particles_only)


def test_a_curved_window_is_the_flat_one_at_zero_curvature_and_grows_with_it():
    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=200, frames=1)
    pts = b.volume_points(s, 200, seed=4)
    base = s.rig
    flat_px = base.project(pts)
    curved = b.CurvedRig(**{k: getattr(base, k) for k in b.TruthRig.__dataclass_fields__}, centre=tuple(s.box.mean(axis=1)))
    assert np.allclose(curved.project(pts), flat_px, equal_nan=True)
    sizes = []
    for curvature in (2e-3, 8e-3):
        curved.curvature = curvature
        diff = curved.project(pts) - flat_px
        sizes.append(float(np.sqrt(np.nanmean(np.sum(diff**2, axis=2)))))
    assert 0.0 < sizes[0] < sizes[1]  # a stronger curvature is a larger error
    case = b.make_case(s, "cylinder", 0.5)
    assert b.geometry(case.truth, case.model, s).disparity_px == pytest.approx(0.5, rel=0.05)


def test_a_large_change_of_the_velocities_is_warned_about_not_refused(tmp_path):
    """A correction whose displacement of the points has a gradient above the warning level (it scales, stretches or
    bends every velocity by that fraction) is taken, with a warning."""
    from openptv2.storage import RunStore
    from openptv2.vsc import select

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=8)
    case = b.make_case(s, "warp", 0.8)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, case.truth, tmp_path / "r.zarr")
        b.match(s, case.model, tmp_path / "r.zarr", pos)
        s.vpar.eps0 = 1.0 * s.rig.cpar.pix_x
        store = RunStore(str(tmp_path / "r.zarr"), mode="r")

        def choose(level):
            return select.choose_model(store, sorted(pos), case.model, s.rig.cpar, s.vpar, folds=2, match_frames=2,
                                       bands_px=(0.5, 1.0, 2.0), max_velocity_change=level)

        free = choose(None)
        strict = choose(0.0)
    assert free.name != select.NONE and "Warning" not in free.reason
    assert strict.name == free.name  # the level does not change the choice
    assert not any(strict.refused(n) for n in strict.effect)
    assert "Warning" in strict.reason and "(refused)" not in strict.text()


def test_the_velocity_effect_of_the_same_cameras_is_nothing():
    from openptv2.vsc import select

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=300, frames=1)
    pts = b.volume_points(s, 300, seed=2)
    blobs = s.rig.project(pts)
    blobs = blobs[np.isfinite(blobs).all(axis=(1, 2))]
    e = select.velocity_effect(blobs, s.rig.cals, s.rig.cals, s.rig.cpar, s.vpar)
    assert e.size < 1e-9


def _anchors(setup, truth, n=80, seed=4):
    from openptv2.vsc.anchors import Anchors

    xyz = np.random.default_rng(seed).uniform(-30, 30, (n, 3))
    obs = np.stack([truth.project_cam(c, xyz) for c in range(len(truth.cals))], axis=1)
    return Anchors(xyz, obs)


def test_the_block_points_that_a_fit_did_not_use_score_the_cameras():
    from openptv2.vsc.anchors import block_scores

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=100, frames=1)
    case = b.make_case(s, "drift", 0.5)
    anchors = _anchors(s, case.truth)
    folds = anchors.folds(4)
    assert sorted(set(folds.tolist())) == [0, 1, 2, 3] and len(anchors.per_camera(folds != 0)) == 4
    exact = block_scores(anchors, folds == 0, case.truth.cals, s.rig.cpar, s.vpar)
    wrong = block_scores(anchors, folds == 0, case.model, s.rig.cpar, s.vpar)
    assert exact.n_points > 5 and exact.error_um < 5 and exact.residual_px < 1e-3
    assert wrong.error_um > 20 * exact.error_um and wrong.residual_px > 0.1


def test_a_model_that_leaves_the_block_far_behind_is_refused():
    from openptv2.vsc import select

    scores = {select.NONE: np.zeros(2), "a": np.zeros(2), "b": np.zeros(2)}
    # start: 0.3 px on the block, particles 0.9 px off, so a correction may leave up to 1.5 * 0.95 = 1.42 px
    ch = select.Choice(select.NONE, scores, {}, {}, 10, 2, 2, max_move=1.5, start_miss=0.9, max_change=0.005,
                       block_residual={select.NONE: np.array([0.3, 0.3]), "a": np.array([0.7, 0.8]), "b": np.array([3.0, 4.0])},
                       effect={"a": select.VelocityEffect(0.0, 0.001, 0.001), "b": select.VelocityEffect(0.0, 0.001, 0.001)})
    assert not ch.blocked("a") and ch.blocked("b") and ch.refused("b") and not ch.too_big("b")
    ch.max_move = None
    assert not ch.blocked("b")


def test_the_model_choice_uses_the_anchors_and_reports_the_held_out_block(tmp_path):
    from openptv2.storage import RunStore
    from openptv2.vsc import select

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=8)
    case = b.make_case(s, "drift", 0.4)
    anchors = _anchors(s, case.truth, n=60)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, case.truth, tmp_path / "r.zarr")
        b.match(s, case.model, tmp_path / "r.zarr", pos)
        s.vpar.eps0 = 1.0 * s.rig.cpar.pix_x
        choice = select.choose_model(RunStore(str(tmp_path / "r.zarr"), mode="r"), sorted(pos), case.model, s.rig.cpar, s.vpar,
                                     folds=2, match_frames=2, bands_px=(0.5, 1.0, 2.0), anchors=anchors)
    assert choice.name != select.NONE and not choice.blocked(choice.name)
    assert choice.block_mean(choice.name) <= choice.block_mean(select.NONE)  # the left-out block points are no worse
    assert "held-out block 3D error" in choice.text()


def _trust(tmp_path, kind, size, n=10):
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.storage import RunStore
    from openptv2.vsc.frame import MODELS
    from openptv2.vsc.trust import bootstrap_correction

    with contextlib.redirect_stdout(io.StringIO()):
        s = b.cavity_setup(particles=500, frames=10)
        case = b.Case("none", 0.0, s.rig, list(s.rig.cals)) if kind == "none" else b.make_case(s, kind, size)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        pos = b.record(s, case.truth, tmp_path / "r.zarr")
        s.vpar.eps0 = 1.0 * s.rig.cpar.pix_x
        b.match(s, case.model, tmp_path / "r.zarr", pos)
        store, frames = RunStore(str(tmp_path / "r.zarr"), mode="r"), sorted(pos)
        clean = collect_clean_points(store, frames[-2:], 4)
        keep, _ = inlier_mask(clean["centre"], clean["pos"], case.model, s.rig.cpar)
        return bootstrap_correction(store, frames[:-2], case.model, s.rig.cpar, s.vpar, MODELS["exterior + principal point"],
                                    clean["centre"][keep], n=n)


def test_the_bootstrap_says_when_the_tracers_determine_the_correction(tmp_path):
    """A correction of a real error is many standard errors; of nothing, about one (it fits noise)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    nothing = _trust(tmp_path / "a", "none", 0.0)
    real = _trust(tmp_path / "b", "warp", 0.4)
    assert nothing.sigmas < 2.0
    assert real.sigmas > 5.0
    assert real.n == 10 and "standard errors" in real.text() and "well determined" in real.text()
    assert "NOT determined" in nothing.text()


def test_the_bootstrap_refuses_when_there_are_too_few_blobs():
    from openptv2.vsc.trust import bootstrap_correction

    with pytest.raises(ValueError, match="too few"):
        bootstrap_correction(None, [1, 2, 3, 4], [], None, None, (), np.zeros((3, 4, 2)))


def test_the_joint_fit_repairs_the_positions_that_holding_the_points_fixed_leaves_wrong():
    from openptv2.vsc.anchors import Anchors
    from openptv2.vsc.correct import correct, correct_with_fixed_points
    from openptv2.vsc.frame import MODELS, _triangulate

    setup = b.cavity_setup(noise_px=0.1)
    rng = np.random.default_rng(0)
    truth_pts = b.volume_points(setup, 600, seed=1)
    observed = setup.rig.observe(truth_pts, setup.noise_px, rng)
    seen = np.isfinite(observed).all(axis=(1, 2))
    truth_pts, observed = truth_pts[seen], observed[seen]
    # the block lies behind the particles, as it does in the experiments
    block = np.random.default_rng(2).uniform([-30, -30, -60], [30, 30, -35], (80, 3))
    block_px = setup.rig.observe(block, setup.noise_px, rng)
    ok = np.isfinite(block_px).all(axis=(1, 2))
    anchors = Anchors(block[ok], block_px[ok]).per_camera()
    start = b._drifted(setup.rig.cals, 2.0, seed=3)
    free = MODELS["exterior"]

    def error(cals):
        return float(np.sqrt(np.mean(np.sum((_triangulate(observed, cals, setup.rig.cpar, setup.vpar) - truth_pts) ** 2, axis=1))))

    fixed = correct_with_fixed_points(start, setup.rig.cpar, setup.vpar, observed, free=free, anchors=anchors,
                                      anchor_share=0.2).cals
    joint = correct(start, setup.rig.cpar, setup.vpar, observed, free=free, anchors=anchors).cals
    assert error(joint) < 0.2 * error(start)
    assert error(joint) < 0.4 * error(fixed)


def test_without_known_points_the_points_are_held_fixed():
    from openptv2.vsc import correct as module

    calls = []
    original = module.correct_with_fixed_points
    module.correct_with_fixed_points = lambda *a, **k: calls.append(k) or module.Correction([])
    try:
        module.correct([], None, None, np.zeros((0, 4, 2)), anchors=None)
    finally:
        module.correct_with_fixed_points = original
    assert len(calls) == 1
