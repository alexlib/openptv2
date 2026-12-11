"""Shared sparse bundle-adjustment core for openptv2's joint fits.

Bundle adjustment tweaks camera/point numbers until projected dots match
detected dots. Five drivers do this (joint plate bundle, plate free-pose
bundle, tracer self-calibration, camera self-calibration on tracked
particles, dumbbell), each with its own parameter packing — legitimately
different (Calibration-object get/set slices, delta parameterisations, raw
pose arrays). What they all repeated, with subtly different bugs possible
each time, is building the Jacobian sparsity pattern (“which knob affects
which dot”) and calling the solver.

This module owns those two chores, in the observation-triplet style
popularised by pycalib (reimplemented here, not copied — see
``docs/plans/2026-12-11-unified-bundle-adjustment.md``):

- :func:`observation_sparsity` — rows are residuals in the caller's order:
  two rows (u, v) per observation, each depending on its camera's columns
  and its point's columns, followed by caller-supplied extra rows
  (anchors, priors, length constraints, regularisation) verbatim.
- :func:`run_bundle` — one ``scipy.optimize.least_squares`` call (TRF,
  numeric Jacobian with sparsity colouring) with driver-specific options
  passed through unchanged.

Algorithm choice, for all five drivers: numeric Jacobian + sparsity
colouring over analytic Jacobians. Every driver already works this way;
analytic Jacobians are the next rung only where profiling demands them,
and only with finite-difference support tests (a wrong analytic entry —
or a wrong sparsity entry — silently corrupts gradients; the sparsity
pattern is exactly the place such bugs hide, which is why
`tests/unit/test_bundle.py` checks patterns against numeric Jacobians).
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import least_squares


def observation_sparsity(
    obs_cam: Any,
    obs_pt: Any,
    cam_cols: Sequence[Sequence[int]],
    *,
    pt_offset: int,
    pt_width: int = 3,
    extra_rows: Sequence[Iterable[int]] = (),
    n_params: int,
) -> Any:
    """Jacobian sparsity for observation residuals plus extra rows.

    Parameters
    ----------
    obs_cam, obs_pt:
        Per-observation camera and point indices, in residual order.
        ``obs_pt == -1`` means the observation has no point columns
        (e.g. plate_bundle's reference frame, whose pose is the fixed gauge).
    cam_cols:
        ``cam_cols[c]`` = parameter columns camera ``c``'s residuals may
        depend on (empty for a held/fixed camera). Indexing is by the values
        in ``obs_cam``, so shared columns (e.g. common multimedia params)
        can simply be included in every camera's list.
    pt_offset, pt_width:
        Point ``p`` occupies columns ``pt_offset + pt_width*p .. +pt_width-1``.
    extra_rows:
        Extra residual rows, in residual order. Each entry is either an
        iterable of columns (appended after all observation rows, in the
        order given) or a ``(before_obs_index, cols)`` pair inserting the row
        before that observation's rows (``before_obs_index == n_obs``
        appends at the end) — for residuals that interleave extras between
        observations, like the dumbbell length rows. Their count must match
        the caller's residual function exactly.
    n_params:
        Total parameter-vector length (columns of the pattern).
    """
    from scipy.sparse import coo_matrix

    obs_cam = np.asarray(obs_cam, dtype=int).ravel()
    obs_pt = np.asarray(obs_pt, dtype=int).ravel()
    if obs_cam.shape != obs_pt.shape:
        raise ValueError(f"obs_cam {obs_cam.shape} != obs_pt {obs_pt.shape}")
    cam_cols_arr = [np.asarray(c, dtype=int).ravel() for c in cam_cols]
    n_obs = len(obs_cam)

    # Split extra rows into positioned (interleaved) and appended (at end).
    positioned: dict[int, list[list[int]]] = {}
    appended: list[list[int]] = []
    for entry in extra_rows:
        if (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], (int, np.integer))
        ):
            positioned.setdefault(int(entry[0]), []).append([int(c) for c in entry[1]])
        else:
            appended.append([int(c) for c in entry])

    ri: list[int] = []
    ci: list[int] = []
    row = 0

    def _emit_row(cols: list[int]) -> None:
        nonlocal row
        ri.extend([row] * len(cols))
        ci.extend(cols)
        row += 1

    for i in range(n_obs):
        for cols in positioned.get(i, []):
            _emit_row(cols)
        cols = cam_cols_arr[int(obs_cam[i])].tolist()
        pt = int(obs_pt[i])
        if pt >= 0:
            base = pt_offset + pt_width * pt
            cols = cols + list(range(base, base + pt_width))
        if not cols:
            row += 2
            continue
        r0 = row
        ri.extend([r0] * len(cols) + [r0 + 1] * len(cols))
        ci.extend(cols + cols)
        row += 2
    for cols in positioned.get(n_obs, []):
        _emit_row(cols)
    for cols in appended:
        _emit_row(cols)
    return coo_matrix(
        (np.ones(len(ri), np.int8), (ri, ci)), shape=(row, int(n_params))
    ).tocsr()


def run_bundle(
    residual_fn: Callable[..., Any],
    x0: Any,
    jac_sparsity: Any = None,
    *,
    catch_errors: bool = False,
    **kwargs: Any,
) -> Any:
    """One TRF ``least_squares`` call for a bundle problem.

    ``kwargs`` are forwarded verbatim (``args``, ``loss``, ``f_scale``,
    ``x_scale``, ``max_nfev``, ``xtol``/``ftol``/``gtol``, ``tr_solver``,
    ``verbose``) so each driver keeps its exact current solver settings.
    With ``catch_errors``, solver failures
    (``ValueError``/``RuntimeError``/``LinAlgError``) return ``None``
    instead of raising — the semantics the joint-plate and tracer drivers
    already had.
    """
    method = kwargs.pop("method", "trf")
    try:
        return least_squares(
            residual_fn, x0, jac_sparsity=jac_sparsity, method=method, **kwargs
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        if catch_errors:
            return None
        raise
