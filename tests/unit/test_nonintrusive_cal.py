"""End-to-end synthetic image tests for non-intrusive cold-start calibration."""

from __future__ import annotations

import numpy as np
import pytest

from openptv2.loco import pixels_to_flat
from openptv2.nonintrusive.sparse_tracks import calibrate_sparse_particles
from openptv2.nonintrusive.svoboda import (
    calibrate_single_particle,
    extract_single_particle_obs,
)
from openptv2.nonintrusive.synth import (
    detect_targets_in_sequence,
    generate_short_wand_sequence,
    generate_single_particle_sequence,
    generate_sparse_particles_sequence,
)
from openptv2.nonintrusive.wand import calibrate_short_wand
from openptv2.orientation import point_positions
from openptv2.synthetic_rig import cavity_rig


def _affine_error_mm(pred: np.ndarray, truth: np.ndarray) -> float:
    A = np.column_stack([pred, np.ones(len(pred))])
    coef, *_ = np.linalg.lstsq(A, truth, rcond=None)
    err = np.linalg.norm(A @ coef - truth, axis=1)
    return float(np.median(err))


def _triangulate(obs_px: np.ndarray, cals: list, cpar) -> tuple[np.ndarray, np.ndarray]:
    from openptv2.algorithms.constants import COORD_UNUSED

    flat = np.full(obs_px.shape, COORD_UNUSED, dtype=float)
    for c in range(len(cals)):
        ok = np.isfinite(obs_px[:, c, 0])
        if ok.any():
            flat[ok, c] = pixels_to_flat(obs_px[ok, c], cals[c], cpar)
    pos, rcm = point_positions(flat, cpar, cals, None, method="lsq")
    return np.asarray(pos, float), np.asarray(rcm, float)


@pytest.mark.unit
def test_idea1_single_particle_cold_start_from_images():
    """Idea 1: 1 bright particle -> synthetic images -> detection -> cold-start Svoboda -> refractive BA."""
    rig = cavity_rig(imx=640, imy=512, half_width=125.0, truth_lens=True)
    cpar = rig.model_cpar()
    seq = generate_single_particle_sequence(
        rig,
        n_frames=180,
        box=((-22.0, 22.0), (-20.0, 20.0), (-18.0, 18.0)),
        dropout_prob=0.10,
        seed=7,
    )

    dets = detect_targets_in_sequence(seq.images, cpar)
    obs_px = extract_single_particle_obs(dets, min_sumg=80)
    assert (np.isfinite(obs_px[..., 0]).sum(axis=1) >= 2).sum() >= 120

    # Rough tape-measure camera centers (perturbed by +-20 mm) only for world-frame alignment
    rng = np.random.default_rng(11)
    true_centers = np.array([c.get_pos() for c in rig.cals])
    rough_centers = true_centers + rng.normal(0.0, 20.0, true_centers.shape)

    svo, sc_res = calibrate_single_particle(
        obs_px,
        cpar,
        align_centers=rough_centers,
        stage2=True,
        max_nfev_stage1=100,
        max_nfev_stage2=120,
    )
    assert sc_res is not None
    assert svo.reproj_rms_px < 3.0

    valid = np.flatnonzero(np.isfinite(svo.xyz[:, 0]) & (np.isfinite(obs_px[..., 0]).sum(axis=1) >= 3))
    cals_final = sc_res.cals
    assert sc_res.rms_after_px < 0.5

    pred_xyz, rcm_mm = _triangulate(obs_px[valid], cals_final, cpar)
    assert float(np.median(rcm_mm)) < 0.10

    aff_err = _affine_error_mm(pred_xyz, seq.truth_xyz[valid, 0, :])
    assert aff_err < 0.25


@pytest.mark.unit
def test_idea2_sparse_bright_particles_from_images():
    """Idea 2: ~10 bright particles + dim distractors -> 2-D track -> loose-epi match -> refractive BA."""
    rig = cavity_rig(imx=640, imy=512, half_width=125.0, truth_lens=True)
    cpar = rig.model_cpar()
    seq = generate_sparse_particles_sequence(
        rig,
        n_particles=10,
        n_frames=80,
        n_dim_distractors=12,
        box=((-18.0, 18.0), (-16.0, 16.0), (-14.0, 14.0)),
        seed=123,
    )

    dets = detect_targets_in_sequence(seq.images, cpar)

    # Rough initial guess (e.g. bumped/approximate .ori: +-3 mm, +-0.25 deg -> ~25 px off)
    import copy
    rng = np.random.default_rng(99)
    rough_cals = []
    for c in rig.cals:
        rc = copy.deepcopy(c)
        rc.set_pos(c.get_pos() + rng.normal(0.0, 3.0, 3))
        rc.set_angles(c.get_angles() + rng.normal(0.0, np.radians(0.25), 3))
        rough_cals.append(rc)

    obs_fit, sc_res = calibrate_sparse_particles(
        dets,
        cpar,
        init_cals=rough_cals,
        min_sumg=1000,
        min_n_px=8,
        max_step_px=30.0,
        max_epi_px=60.0,
        max_nfev=120,
    )
    assert len(obs_fit) >= 120
    assert sc_res.rms_after_px < 0.5

    _, rcm_mm = _triangulate(obs_fit, sc_res.cals, cpar)
    assert float(np.median(rcm_mm)) < 0.10


@pytest.mark.unit
def test_idea3_short_wand_cold_start_from_images():
    """Idea 3: short 12 mm wand -> images -> detection -> cold-start pose + scale lock -> refractive BA."""
    rig = cavity_rig(imx=640, imy=512, half_width=125.0, truth_lens=True)
    cpar = rig.model_cpar()
    length_mm = 12.0
    seq = generate_short_wand_sequence(
        rig,
        length_mm=length_mm,
        n_frames=160,
        box=((-18.0, 18.0), (-16.0, 16.0), (-14.0, 14.0)),
        dropout_prob=0.05,
        seed=314,
    )

    dets = detect_targets_in_sequence(seq.images, cpar)
    wres = calibrate_short_wand(
        dets,
        length_mm=length_mm,
        cpar=cpar,
        min_sumg=80,
        max_nfev_stage1=100,
        max_nfev_stage2=300,
    )

    sc_res = wres.stage2
    assert sc_res.rms_after_px < 0.5

    obs_a = wres.obs_wand_px[:, 0]
    obs_b = wres.obs_wand_px[:, 1]
    xa, rcm_a = _triangulate(obs_a, sc_res.cals, cpar)
    xb, rcm_b = _triangulate(obs_b, sc_res.cals, cpar)
    assert float(np.median(np.concatenate([rcm_a, rcm_b]))) < 0.10

    lengths = np.linalg.norm(xb - xa, axis=1)
    rel_scale_err = abs(float(np.median(lengths)) - length_mm) / length_mm
    assert rel_scale_err < 0.005
