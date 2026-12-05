"""Keys the offered methods read that no dialog shows: set them in the YAML.

Each is an expert setting without measured advice for choosing it, which is why it has no field.
A key an offered method reads must be in a form, in a parameter model, or listed here
(tests/gui/test_parameter_help.py); the reference page prints this list. Their defaults are in the
code that reads them.
"""

#: "section.key" -> what it does
YAML_ONLY: dict[str, str] = {
    # two_phase: matching and sharing
    "track.cost_mode": "how a candidate's distance is measured (default projected)",
    "track.use_velocity": "predict with the track's velocity",
    "track.allow_shared": "let several tracks claim one point",
    "track.max_shared": "at most this many tracks on one point",
    "track.share_tol": "how much worse a shared claim may be",
    "track.max_group_size": "largest group solved exactly; larger ones greedily",
    # two_phase: confirmation
    "track.confirm_auto": "automatic tolerance = this times the median change (default 8)",
    "track.confirm_auto_max_neighbours": "use the automatic tolerance only up to this density",
    "track.confirm_auto_min_ratio": "use it only when noise dominates by at least this ratio",
    "track.confirm_auto_radius": "radius [mm] for the density above",
    "track.noise_aware_confirm": "loosen the confirmation where the 3D point is uncertain",
    "track.q_weight": "weight of the ghost probability in a link's score",
    # two_phase: spatial consensus
    "track.vfc_weight": "weight of the neighbours' motion in a link's score",
    "track.vfc_post_k": "outlier limit of the after-linking filter",
    "track.vfc_post_reject_cold_start": "also filter a track's first link",
    "track.vfc_affine_min_neighbors": "neighbours needed for the affine fit",
    "track.vfc_bootstrap_grid_size": "bootstrap: grid cell [mm]",
    "track.vfc_bootstrap_passes": "bootstrap: passes",
    "track.vfc_bootstrap_shift_ratio": "bootstrap: accepted shift ratio",
    "track.vfc_bootstrap_max_neighbors": "bootstrap: neighbours used",
    # corrective pass (trackcorr, fast_3d)
    "track.corrective_radius_px": "how close [px] a free blob must be to a track's prediction (default 3)",
    "track.corrective_predictor": "poly or linear prediction",
    "track.corrective_allow_shared_targets": "allow two tracks to take one blob",
    # merged-blob rounds (two_phase, holistic_rounds > 0)
    "track.holistic_births": "create new points from unexplained blobs",
    "track.holistic_birth_bright": "brightness needed for a new point",
    "track.holistic_extend": "extend tracks between rounds",
    "track.holistic_first_forward": "first round forward only",
    "track.holistic_min_resid": "smallest image residual treated as unexplained",
    "track.holistic_observations": "keep per-camera observations",
    "track.holistic_partner_min_len": "shortest track used to split a blob",
    "track.holistic_pixel_fit": "fit the blob pixels, not only centres",
    "track.holistic_positions": "re-estimate 3D positions",
    "track.holistic_refine_rounds": "refinement rounds",
    "track.holistic_relink": "link again after each round",
    "track.holistic_shared_only": "treat shared blobs only",
}
