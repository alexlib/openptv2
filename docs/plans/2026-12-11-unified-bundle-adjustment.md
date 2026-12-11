# Unified bundle adjustment: one sparse-solver core for five drivers

**Date:** 2026-12-11 · **Branch:** `refactor/unified-bundle-adjustment` (from `main` @ `48ea6be6`)
**Status:** plan + characterisation tests first; implementation follows in this branch.

## Why

Five places in openptv2 run a bundle adjustment — tweak camera/point numbers
until projected dots match detected dots — each with its own copy of the same
chores: pack unknowns into one vector, build the Jacobian sparsity hint
(“which knob affects which dot”), call `scipy.optimize.least_squares`, unpack:

| # | Driver | Entry point | Parameters | Residuals | Solver settings today |
|---|---|---|---|---|---|
| 1 | Joint plate bundle | `autocalibration.joint_plate_bundle_adjust` | per-cam exterior (6) + optional distortion groups + shared 3D points | reprojection per cam + nominal-anchor rows (`reg_weight`) | trf, linear loss, numeric jac + sparsity (added in #76), no `x_scale` |
| 2 | Plate free-pose bundle | `plate_bundle.bundle_plate_poses` | cam rvec/tvec blocks + per-frame plate poses (reference frame fixed = gauge) + optional per-cam intrinsics | reprojection + soft vertical-prior rows; trimming rounds rebuild selection | trf, soft_l1, `x_scale='jac'` **only when sensor/intrinsics mode** (dense otherwise — quirk to unify deliberately, see §4) |
| 3 | Tracer self-calibration | `autocalibration.tracer_self_calibrate` | free-cam exterior deltas (held cam fixed) + 3D points (as deltas from seed) | weighted reprojection (all cams incl. held) + point/camera regularisation rows | trf, soft_l1 `f_scale=0.002`, numeric jac + sparsity, ghost-probability refits |
| 4 | Camera self-calibration | `selfcal.joint_self_calibrate` | per-cam groups (ext/pp/cc/radial/decentering/glass, held cam ext fixed) + shared multimedia + 3D points | reprojection + per-param priors + optional known-body rows + dumbbell length rows | trf, Huber with coarse-to-fine annealing, `x_scale='jac'`, `tr_solver='lsmr'`, numeric jac + sparsity |
| 5 | Dumbbell | `pipeline.calibration.dumbbell_ba_*` / `calib_dumbbell` (+ standalone GUI runner) | active-cam exteriors (fixed cams excluded) + per-frame endpoints | reprojection per frame/cam + length rows per frame | trf, soft_l1, numeric jac + `dumbbell_ba_jac_sparsity`, multi-round tolerance tightening |

Parameter *packing* differs legitimately (Calibration-object get/set slices in
1/3/4, raw arrays in 2/5, delta parameterisations in 3) and stays per-driver.
The repeated, pitfall-prone chore is **sparsity construction** — plus the
solver call boilerplate. That is what gets unified.

## Pitfalls the regression tests must lock (before any refactor)

1. **Sparsity shape must equal residual length** — a miscount raises inside
   `least_squares` or, worse, silently misaligns rows.
2. **Sparsity support must cover every nonzero Jacobian entry** — a missing
   entry gives wrong gradients *silently* (the solver still converges, to a
   wrong answer). This is the highest-risk item in the refactor.
3. **Held/fixed parameters must not move:** selfcal `hold_cam` exterior,
   tracer held camera, dumbbell fixed cameras, plate-bundle reference frame
   (gauge), joint-plate nominal points anchored by `reg_weight` (≤0 raises).
4. **Extra-row ordering must match residual concatenation order** in each
   driver (anchors/priors/length/vertical rows appended after observations).
5. **Selection-dependent sparsity:** plate-bundle trimming rebuilds the
   residual subset each round; tracer refits rebuild observations per ghost
   schedule — sparsity must be rebuilt from the *selected* observations, not
   the full set.
6. **Solver settings per driver are behaviour:** losses, `f_scale`, annealing
   sequences, `max_nfev`, tolerances. The unified call must pass them through
   unchanged (no silent default changes).

Existing end-to-end tests per driver already cover 3 and 6 partially
(`test_joint_plate_ba`, `test_plate_bundle`, `test_selfcal`,
`test_tracer_selfcal`, dumbbell cycle tests). Missing, added first in
`tests/unit/test_bundle_sparsity_regression.py`:

- exact support-vs-numeric-Jacobian checks for the two exposed builders
  (`dumbbell_ba_jac_sparsity`, `plate_bundle._jac_sparsity` incl. the
  reference-frame `-1` case and vertical-prior rows);
- shape checks (pattern shape == residual length) for both.

After the refactor, helper-level property tests in `tests/unit/test_bundle.py`
cover the shared builder for all five drivers at once (support ⊇ numeric
Jacobian on random problems, held-camera empty column sets, extra rows,
sentinel point index).

## Unified design (`src/openptv2/bundle.py`, new)

One module, two chores, no parameterisation opinions:

```python
def observation_sparsity(
    obs_cam,          # (n_obs,) camera index per observation, residual order
    obs_pt,           # (n_obs,) point index per observation; -1 = none (gauge frame)
    cam_cols,         # per-camera column indices (empty for held/fixed cameras)
    *, pt_offset, pt_width=3,
    extra_rows=(),    # one iterable of columns per extra residual row, in order
    n_params,
) -> scipy.sparse.csr_matrix
    """2 rows per observation (u, v) depending on its camera's columns and
    its point's columns, followed by the caller's extra rows verbatim."""

def run_bundle(residual_fn, x0, jac_sparsity, *, loss, f_scale, x_scale,
               max_nfev, xtol, ftol, verbose, catch_errors=False)
    """One least_squares(trf) call with the shared sparsity. Driver-specific
    options are passed through unchanged; catch_errors mirrors the existing
    (ValueError, RuntimeError, LinAlgError) -> None drivers."""
```

Design choices, and why:

- **Numeric Jacobian + sparsity colouring for all five** (status quo
  everywhere). Analytic Jacobians are the next rung (pycalib's README ladder,
  step 5) but carry exactly the silent-wrong-gradient risk of pitfall 2 —
  pycalib's own `ba.project` tangential bug is the standing warning. Analytic
  Jacobians only per-driver, only where profiling demands, only with
  finite-difference property tests. Not now.
- **Per-camera column lists, not pycalib's rectangular 17-wide mask.** Our
  drivers have variable per-camera blocks (selfcal groups, joint-plate
  distortion groups, held cameras with no block). A list-per-camera API fits
  all five without padding contortions; tied parameters are already handled
  by the drivers' layouts and are out of scope for the helper.
- **Extra rows are caller-built column lists.** Anchors, priors, vertical
  priors, dumbbell length rows and regularisation rows stay driver-owned;
  the helper only guarantees row ordering (observations first, extras after,
  in the order given) matches the residual builders.
- **No packing unification.** Object get/set slicing (1, 3, 4) and delta
  parameterisations (3) are legitimate per-driver choices; forcing them into
  one packer is the risky refactor this plan deliberately avoids.

## Migration steps (one driver per commit, tests gate each)

1. **bundle.py + helper tests** — `observation_sparsity`, `run_bundle`,
   property tests (support vs numeric Jacobian, shapes, sentinel/held cases).
2. **Dumbbell** — `dumbbell_ba_jac_sparsity` internals via helper (public
   signature/return kept); solver call via `run_bundle` with identical options.
3. **Plate free-pose** — `_jac_sparsity` internals via helper (signature kept);
   pass sparsity also in the no-sensor path (deliberate unification: same
   maths, grouped finite differences; numeric-support test guards it).
4. **Joint plate** — replace the hand-built lil loop with the helper
   (extra rows = anchor identity rows); solver options unchanged (no
   `x_scale` added — that would be a behaviour change, not a refactor).
5. **Tracer self-calibration** — replace lil loop with helper (extra rows =
   point/camera regularisation identity rows, conditional on weights > 0).
6. **Camera self-calibration** — replace ri/ci lists with helper (extra rows =
   prior identity rows + known-body rows + dumbbell length rows); annealing
   loop unchanged apart from the shared solver call.

Each step: full relevant test file green before the next. Rollback is per-commit.

## Non-goals

- No changes to camera models, `.ori`/`.addpar`, residuals' maths, or solver
  settings per driver.
- No analytic Jacobians, no Ceres/C++ — revisit only with profiling evidence.
- No new bundle problems (covariance weighting et al.) in this refactor;
  they become easy *after* it, which is the point.

## References

- Drivers: `autocalibration.joint_plate_bundle_adjust`,
  `autocalibration.tracer_self_calibrate`, `plate_bundle.bundle_plate_poses`,
  `selfcal.joint_self_calibrate`, `pipeline.calibration.dumbbell_ba_*`.
- Prior art: `nbhr/pycalib/pycalib/ba.py` (`bundle_adjustment_sparsity`,
  mask semantics) — ideas adapted, code not copied (Apache-2.0; see
  `2026-12-11-pycalib-adoption-assessment.md`, incl. its verified
  `ba.project` tangential bug as the cautionary tale for pitfall 2).
