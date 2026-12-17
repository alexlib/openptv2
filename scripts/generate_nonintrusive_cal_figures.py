"""Generate publication-quality figures for docs/nonintrusive-calibration.md.

Runs all three non-intrusive cold-start calibration paths on synthetic
refractive TruthRig image sequences and saves step-by-step snapshots and
quantitative diagnostic plots to ``docs/images/nonintrusive/``.

Usage:
    PYTHONPATH=src /Users/alex/Documents/Github/openptv2/.venv/bin/python \
        scripts/generate_nonintrusive_cal_figures.py
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from openptv2.algorithms.constants import COORD_UNUSED
from openptv2.loco import pixels_to_flat, project_pixels
from openptv2.nonintrusive.sparse_tracks import (
    calibrate_sparse_particles,
    filter_bright_blobs,
    track_2d_per_camera,
)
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

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images" / "nonintrusive"


def _triangulate(obs_px: np.ndarray, cals: list, cpar) -> tuple[np.ndarray, np.ndarray]:
    flat = np.full(obs_px.shape, COORD_UNUSED, dtype=float)
    for c in range(len(cals)):
        ok = np.isfinite(obs_px[:, c, 0])
        if ok.any():
            flat[ok, c] = pixels_to_flat(obs_px[ok, c], cals[c], cpar)
    pos, rcm = point_positions(flat, cpar, cals, None, method="lsq")
    return np.asarray(pos, float), np.asarray(rcm, float)


def _affine_err(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    A = np.column_stack([pred, np.ones(len(pred))])
    coef, *_ = np.linalg.lstsq(A, truth, rcond=None)
    return np.linalg.norm(A @ coef - truth, axis=1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rig = cavity_rig(imx=640, imy=512, half_width=125.0, truth_lens=True)
    cpar = rig.model_cpar()

    # ------------------------------------------------------------------
    # IDEA 1: Single particle cold-start (Refractive Svoboda)
    # ------------------------------------------------------------------
    seq1 = generate_single_particle_sequence(
        rig,
        n_frames=180,
        box=((-22.0, 22.0), (-20.0, 20.0), (-18.0, 18.0)),
        dropout_prob=0.10,
        seed=7,
    )
    dets1 = detect_targets_in_sequence(seq1.images, cpar)
    obs1 = extract_single_particle_obs(dets1, min_sumg=80)

    rng = np.random.default_rng(11)
    true_centers = np.array([c.get_pos() for c in rig.cals])
    rough_centers = true_centers + rng.normal(0.0, 20.0, true_centers.shape)

    svo1, sc1 = calibrate_single_particle(
        obs1,
        cpar,
        align_centers=rough_centers,
        stage2=True,
        max_nfev_stage1=100,
        max_nfev_stage2=120,
    )
    assert sc1 is not None

    valid1 = np.flatnonzero(np.isfinite(svo1.xyz[:, 0]) & (np.isfinite(obs1[..., 0]).sum(axis=1) >= 3))
    pred1_s1, rcm1_s1 = _triangulate(obs1[valid1], svo1.cals, cpar)
    pred1_s2, rcm1_s2 = _triangulate(obs1[valid1], sc1.cals, cpar)
    aff1_s1 = _affine_err(pred1_s1, seq1.truth_xyz[valid1, 0, :])
    aff1_s2 = _affine_err(pred1_s2, seq1.truth_xyz[valid1, 0, :])

    # Per-point reprojection error Stage 1 vs Stage 2
    err_s1, err_s2 = [], []
    for c in range(4):
        ok = np.isfinite(obs1[valid1, c, 0])
        p1 = project_pixels(pred1_s1[ok], svo1.cals[c], cpar)
        p2 = project_pixels(pred1_s2[ok], sc1.cals[c], cpar)
        err_s1.append(np.linalg.norm(p1 - obs1[valid1][ok, c], axis=1))
        err_s2.append(np.linalg.norm(p2 - obs1[valid1][ok, c], axis=1))
    err_s1_all = np.concatenate(err_s1)
    err_s2_all = np.concatenate(err_s2)

    print(
        f"[Idea 1] Stage1 pinhole rms={svo1.reproj_rms_px:.3f} px | "
        f"Stage2 refractive rms={sc1.rms_after_px:.3f} px | "
        f"RCM median {np.median(rcm1_s1):.4f} -> {np.median(rcm1_s2):.4f} mm | "
        f"Affine 3D median {np.median(aff1_s1):.4f} -> {np.median(aff1_s2):.4f} mm"
    )

    # Figure 1: Synthetic camera snapshots + trajectory overlay (Idea 1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=150)
    f_show = 0
    for c, ax in enumerate(axes.ravel()):
        img = seq1.images[f_show, c]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        # Overlay full trajectory in this camera
        ok_c = np.isfinite(obs1[:, c, 0])
        ax.plot(obs1[ok_c, c, 0], obs1[ok_c, c, 1], ".", markersize=2.5, color="#00e5ff", alpha=0.6, label="Detected path")
        if np.isfinite(obs1[f_show, c, 0]):
            ax.plot(obs1[f_show, c, 0], obs1[f_show, c, 1], "o", ms=9, mfc="none", mec="#ffea00", lw=1.8, label=f"Frame {f_show} blob")
        ax.set_title(f"Camera {c+1} (640x512, n3={cpar.mm.n3:.2f}, d={cpar.mm.d[0]:.1f} mm)")
        ax.set_xlabel("x [px]")
        ax.set_ylabel("y [px]")
        if c == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.suptitle("Idea 1: Synthetic 4-Camera Single-Particle Snapshots & Detected 2-D Sweep", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_idea1_camera_snapshots.png")
    plt.close(fig)

    # Figure 2: Stage 1 (Pinhole) vs Stage 2 (Refractive MmLut) + 3-D Rig
    fig = plt.figure(figsize=(12, 4.8), dpi=150)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.scatter(seq1.truth_xyz[valid1, 0, 0], seq1.truth_xyz[valid1, 0, 1], seq1.truth_xyz[valid1, 0, 2],
                s=6, c="#1f77b4", alpha=0.6, label="Truth 3D path")
    c_pos_true = np.array([c.get_pos() for c in rig.cals])
    c_pos_est = np.array([c.get_pos() for c in sc1.cals])
    ax1.scatter(c_pos_true[:, 0], c_pos_true[:, 1], c_pos_true[:, 2], s=50, c="k", marker="^", label="True cams")
    ax1.scatter(c_pos_est[:, 0], c_pos_est[:, 1], c_pos_est[:, 2], s=40, c="#d62728", marker="o", label="Recovered cams")
    ax1.set_title("3-D Rig & Particle Volume")
    ax1.set_xlabel("X [mm]")
    ax1.set_ylabel("Y [mm]")
    ax1.set_zlabel("Z [mm]")
    ax1.legend(fontsize=7, loc="upper left")

    ax2 = fig.add_subplot(1, 3, 2)
    bins = np.linspace(0, max(2.0, float(np.percentile(err_s1_all, 98))), 35)
    ax2.hist(err_s1_all, bins=bins, alpha=0.6, color="#ff7f0e", label=f"Stage 1 Pinhole\n(med={np.median(err_s1_all):.2f} px)")
    ax2.hist(err_s2_all, bins=bins, alpha=0.75, color="#2ca02c", label=f"Stage 2 Refractive\n(med={np.median(err_s2_all):.2f} px)")
    ax2.set_title("Reprojection Residual (MmLut)")
    ax2.set_xlabel("Residual [px]")
    ax2.set_ylabel("Count")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(1, 3, 3)
    rcm_bins = np.linspace(0, max(0.3, float(np.percentile(rcm1_s1, 95))), 35)
    ax3.hist(rcm1_s1, bins=rcm_bins, alpha=0.6, color="#ff7f0e", label=f"Stage 1\n(med={np.median(rcm1_s1):.3f} mm)")
    ax3.hist(rcm1_s2, bins=rcm_bins, alpha=0.75, color="#2ca02c", label=f"Stage 2\n(med={np.median(rcm1_s2):.3f} mm)")
    ax3.axvline(0.10, color="r", ls="--", lw=1.2, label="0.10 mm target")
    ax3.set_title("Cross-Camera Ray Miss (RCM)")
    ax3.set_xlabel("RCM [mm]")
    ax3.legend(fontsize=8)

    fig.suptitle("Idea 1: Refractive Svoboda Cold-Start (Stage 1 Pinhole -> Stage 2 MmLut BA)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_idea1_stage1_vs_stage2.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # IDEA 2: ~10 Larger, Brighter Sparse Particles
    # ------------------------------------------------------------------
    seq2 = generate_sparse_particles_sequence(
        rig,
        n_particles=10,
        n_frames=80,
        n_dim_distractors=12,
        box=((-18.0, 18.0), (-16.0, 16.0), (-14.0, 14.0)),
        seed=123,
    )
    dets2 = detect_targets_in_sequence(seq2.images, cpar)
    bright2 = filter_bright_blobs(dets2, min_sumg=1000, min_n_px=8)
    tracks2 = track_2d_per_camera(bright2, max_step_px=30.0)

    rng2 = np.random.default_rng(99)
    rough_cals = []
    for c in rig.cals:
        rc = copy.deepcopy(c)
        rc.set_pos(c.get_pos() + rng2.normal(0.0, 3.0, 3))
        rc.set_angles(c.get_angles() + rng2.normal(0.0, np.radians(0.25), 3))
        rough_cals.append(rc)

    obs2_fit, sc2 = calibrate_sparse_particles(
        dets2,
        cpar,
        init_cals=rough_cals,
        min_sumg=1000,
        min_n_px=8,
        max_step_px=30.0,
        max_epi_px=60.0,
        max_nfev=120,
    )
    _, rcm2 = _triangulate(obs2_fit, sc2.cals, cpar)
    print(
        f"[Idea 2] pts={len(obs2_fit)} | rms {sc2.rms_before_px:.2f} -> {sc2.rms_after_px:.3f} px | "
        f"RCM median={np.median(rcm2):.4f} mm"
    )

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    axL.imshow(seq2.images[0, 0], cmap="gray", vmin=0, vmax=255)
    # Show raw detections vs filtered bright tracks in Cam 1
    raw0 = np.array([[d[0], d[1]] for d in dets2[0][0]])
    br0 = np.array(bright2[0][0])
    if len(raw0):
        axL.scatter(raw0[:, 0], raw0[:, 1], s=40, facecolors="none", edgecolors="#ff5252", lw=1.2, label="All blobs (incl. dim)")
    if len(br0):
        axL.scatter(br0[:, 0], br0[:, 1], s=70, facecolors="none", edgecolors="#00e676", lw=1.6, label="Bright cal particles")
    for tr in tracks2[0]:
        axL.plot(tr.xy[:, 0], tr.xy[:, 1], "-", lw=1.0, alpha=0.75, color="#00e5ff")
    axL.set_title("Camera 1: Bright Filtering & 2-D Tracks")
    axL.set_xlabel("x [px]")
    axL.set_ylabel("y [px]")
    axL.legend(fontsize=8, loc="upper right")

    axR.hist(rcm2, bins=30, color="#2ca02c", alpha=0.8, label=f"Post-BA RCM (med={np.median(rcm2):.3f} mm)")
    axR.axvline(0.10, color="r", ls="--", lw=1.2, label="0.10 mm target")
    axR.set_title(f"Idea 2 Convergence (RMS {sc2.rms_before_px:.1f} -> {sc2.rms_after_px:.2f} px)")
    axR.set_xlabel("RCM [mm]")
    axR.set_ylabel("Count")
    axR.legend(fontsize=8)
    fig.suptitle("Idea 2: ~10 Bright Sparse Particles + Dim Distractors", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_idea2_sparse_tracks.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # IDEA 3: Short 12 mm Wand Cold-Start + Metric Scale Lock
    # ------------------------------------------------------------------
    length_mm = 12.0
    seq3 = generate_short_wand_sequence(
        rig,
        length_mm=length_mm,
        n_frames=160,
        box=((-18.0, 18.0), (-16.0, 16.0), (-14.0, 14.0)),
        dropout_prob=0.05,
        seed=314,
    )
    dets3 = detect_targets_in_sequence(seq3.images, cpar)
    wres = calibrate_short_wand(
        dets3,
        length_mm=length_mm,
        cpar=cpar,
        min_sumg=80,
        max_nfev_stage1=100,
        max_nfev_stage2=300,
    )
    sc3 = wres.stage2
    obs_a, obs_b = wres.obs_wand_px[:, 0], wres.obs_wand_px[:, 1]
    xa, rcm_a = _triangulate(obs_a, sc3.cals, cpar)
    xb, rcm_b = _triangulate(obs_b, sc3.cals, cpar)
    lengths = np.linalg.norm(xb - xa, axis=1)
    rel_scale_err = abs(float(np.median(lengths)) - length_mm) / length_mm

    print(
        f"[Idea 3] L_unscaled={wres.length_unscaled:.3f} -> scale={wres.scale_factor:.2f} | "
        f"rms {sc3.rms_before_px:.2f} -> {sc3.rms_after_px:.3f} px | "
        f"wand L_after={np.median(lengths):.3f} mm (err={100*rel_scale_err:.2f}%) | "
        f"RCM={np.median(np.concatenate([rcm_a, rcm_b])):.4f} mm"
    )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4.4), dpi=150)
    ax1.imshow(seq3.images[0, 0], cmap="gray", vmin=0, vmax=255)
    if np.isfinite(obs_a[0, 0, 0]) and np.isfinite(obs_b[0, 0, 0]):
        ax1.plot([obs_a[0, 0, 0], obs_b[0, 0, 0]], [obs_a[0, 0, 1], obs_b[0, 0, 1]], "o-", color="#ffea00", lw=1.8, ms=6, label="12 mm wand")
    ax1.set_title("Camera 1: Short Wand Snapshot")
    ax1.set_xlabel("x [px]")
    ax1.set_ylabel("y [px]")
    ax1.legend(fontsize=8)

    ax2.hist(lengths, bins=25, color="#1f77b4", alpha=0.8, label=f"Median = {np.median(lengths):.3f} mm\n(True = {length_mm:.1f} mm)")
    ax2.axvline(length_mm, color="r", ls="--", lw=1.5, label="True L = 12.0 mm")
    ax2.set_title(f"Recovered Wand Length (err {100*rel_scale_err:.2f}%)")
    ax2.set_xlabel("Triangulated Length [mm]")
    ax2.set_ylabel("Frames")
    ax2.legend(fontsize=8)

    rcm3 = np.concatenate([rcm_a, rcm_b])
    ax3.hist(rcm3, bins=25, color="#2ca02c", alpha=0.8, label=f"Median = {np.median(rcm3):.3f} mm")
    ax3.axvline(0.10, color="r", ls="--", lw=1.2, label="0.10 mm target")
    ax3.set_title(f"Post-BA RCM (RMS = {sc3.rms_after_px:.2f} px)")
    ax3.set_xlabel("RCM [mm]")
    ax3.legend(fontsize=8)

    fig.suptitle("Idea 3: Short 12 mm Wand Cold-Start + Deterministic Scale Lock + Dumbbell BA", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_idea3_short_wand.png")
    plt.close(fig)
    print(f"Saved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
