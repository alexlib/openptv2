"""Incompressibility as a judge of the measured velocities (optional post-processing).

The fluid is incompressible, so the true velocity field has no divergence, and so has its average over time. The
velocities of ``trajectory_fit`` are averaged in cells of a grid over the recording, and the divergence of that field
is compared with its velocity gradient. What is left is false divergence: noise, uneven sampling, ghosts and broken
tracks, and camera errors that differ from place to place. Three uses:

* **how far from incompressible** the measurement is, and how much of that the noise alone explains;
* **comparing two sets of cameras on the same tracks** (``--compare``, e.g. before and after ``vsc.run``): the one with
  less false divergence is more physical, but only if the difference is larger than the test can resolve. The report
  says how large a camera error (a velocity change varying in space, as ``vsc.run`` reports it) the test would see:
  on wp1/wp2 not 1.5 %, because the noise already puts about 25 % false divergence into the field;
* **post-filtering**: cells whose divergence is far above its own noise are marked, and the points in them listed in
  ``divergence_check.npz`` (aligned with ``trajectory_fit.npz``) to look at or to drop.

    uv run python -m openptv2.divergence_check <trajectory_fit.npz> [--compare <other trajectory_fit.npz>] [--cell 4] [--out <folder>]

Two fits of the same tracks with different cameras: ``trajectory_fit --cameras <folder>``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SHORT, POOR, STILL = 2, 4, 8
SUSPECT_Z = 3.0  # a cell whose divergence is this many of its standard errors from zero is marked
MIN_COUNT = 30  # points a cell needs


@dataclass
class Grid:
    low: np.ndarray  # (3,) mm
    cell: float  # mm
    shape: tuple

    @classmethod
    def around(cls, pos: np.ndarray, cell: float) -> Grid:
        low, high = np.percentile(pos, 2, axis=0), np.percentile(pos, 98, axis=0)
        return cls(low, cell, tuple(int(n) for n in np.maximum(np.ceil((high - low) / cell), 3)))

    def index(self, pos: np.ndarray) -> np.ndarray:
        """(N,) flat cell of each point, -1 outside."""
        ijk = np.floor((pos - self.low) / self.cell).astype(int)
        inside = ((ijk >= 0) & (ijk < np.array(self.shape))).all(axis=1)
        out = np.full(len(pos), -1)
        out[inside] = np.ravel_multi_index(ijk[inside].T, self.shape)
        return out


@dataclass
class Field:
    """Cell averages and the derivatives of the mean velocity, where a cell and its six neighbours have data."""

    grid: Grid
    count: np.ndarray  # (cells,)
    mean: np.ndarray  # (cells, 3) mm/frame
    gradient: np.ndarray  # (cells, 3, 3): d u_i / d x_j, 1/frame
    divergence: np.ndarray  # (cells,)
    sigma_div: np.ndarray  # (cells,) standard error of the divergence from the scatter in the cells
    valid: np.ndarray  # (cells,) bool

    @property
    def ratio(self) -> float:
        """rms divergence over rms velocity gradient (Frobenius) of the valid cells."""
        g = self.gradient[self.valid]
        return float(np.sqrt(np.mean(self.divergence[self.valid] ** 2)) / np.sqrt(np.mean(np.sum(g**2, axis=(1, 2)))))

    @property
    def noise_share(self) -> float:
        """How much of the rms divergence the scatter in the cells explains (1: all of it)."""
        return float(np.sqrt(np.mean(self.sigma_div[self.valid] ** 2) / np.mean(self.divergence[self.valid] ** 2)))


def velocity_field(cells: np.ndarray, vel: np.ndarray, grid: Grid, weight: np.ndarray | None = None,
                   min_count: int = MIN_COUNT) -> Field:
    """The averaged field of the points in ``cells`` (from :meth:`Grid.index`, -1 ignored) with velocities ``vel``."""
    n = int(np.prod(grid.shape))
    use = cells >= 0
    w = np.ones(int(use.sum())) if weight is None else weight[use]
    c, v = cells[use], vel[use]
    count = np.bincount(c, weights=w, minlength=n)
    mean = np.stack([np.bincount(c, weights=w * v[:, k], minlength=n) for k in range(3)], axis=1) / np.maximum(count, 1e-9)[:, None]
    square = np.stack([np.bincount(c, weights=w * v[:, k] ** 2, minlength=n) for k in range(3)], axis=1) / np.maximum(count, 1e-9)[:, None]
    var_mean = np.maximum(square - mean**2, 0) / np.maximum(count - 1, 1)[:, None]  # of the cell mean
    ok = (count >= min_count).reshape(grid.shape)
    valid = ok.copy()
    for ax in range(3):
        valid &= np.roll(ok, 1, ax) & np.roll(ok, -1, ax)
        valid[(slice(None),) * ax + (0,)] = False  # no neighbour across the grid's edge
        valid[(slice(None),) * ax + (-1,)] = False
    u = mean.reshape(*grid.shape, 3)
    var_u = var_mean.reshape(*grid.shape, 3)
    grad = np.zeros((*grid.shape, 3, 3))
    var_div = np.zeros(grid.shape)
    for j in range(3):
        diff = (np.roll(u, -1, j) - np.roll(u, 1, j)) / (2 * grid.cell)
        grad[..., :, j] = diff
        var_div += (np.roll(var_u[..., j], -1, j) + np.roll(var_u[..., j], 1, j)) / (2 * grid.cell) ** 2
    grad = grad.reshape(n, 3, 3)
    return Field(grid, count, mean, grad, np.trace(grad, axis1=1, axis2=2), np.sqrt(var_div.ravel()), valid.ravel())


def _bootstrap_weights(traj: np.ndarray, n: int, seed: int = 0) -> list:
    """``n`` weightings of the points that resample whole tracks."""
    numbers, inverse = np.unique(traj, return_inverse=True)
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, len(numbers), len(numbers)), minlength=len(numbers))[inverse].astype(float)
            for _ in range(n)]


def smooth_error(pos: np.ndarray, vel: np.ndarray, level: float, box: float, seed: int = 0) -> np.ndarray:
    """The velocity change (N, 3) of a smooth made-up camera error whose displacement gradient varies by ``level``
    (rms, a fraction) from place to place, as ``vsc.run`` reports a correction: (grad D) v."""
    rng = np.random.default_rng(seed)
    modes = [(rng.normal(0, 1, 3) * 2 * np.pi / box, rng.uniform(0, 2 * np.pi), rng.normal(0, 1, 3)) for _ in range(4)]
    grad = np.zeros((len(pos), 3, 3))
    for k, phase, a in modes:
        grad += np.cos(pos @ k + phase)[:, None, None] * a[None, :, None] * k[None, None, :]
    varying = np.sqrt(np.mean(np.sum((grad - grad.mean(axis=0)) ** 2, axis=(1, 2))))
    return np.asarray(np.einsum("nij,nj->ni", grad * level / varying, vel))


@dataclass
class Check:
    ratio: float
    ratio_se: float
    noise_share: float
    n_cells: int
    detectable: float  # smallest made-up camera error (velocity change varying in space) a paired comparison sees
    sensitivity: dict = field(default_factory=dict)  # level -> (change of the ratio, its paired standard error)
    suspect: np.ndarray | None = None  # (N,) points in cells with significant divergence
    suspect_share: float = 0.0
    compare: tuple | None = None  # (other ratio, paired change, its standard error)


def check(data: dict, *, cell: float = 4.0, other: dict | None = None, bootstrap: int = 30,
          levels: tuple = (0.01, 0.03, 0.1, 0.3), z: float = SUSPECT_Z) -> Check:
    """``data``/``other``: the arrays of ``trajectory_fit.npz``. Points flagged SHORT, POOR or STILL are left out (in
    either fit, when comparing)."""
    good = (data["flag"] & (SHORT | POOR | STILL)) == 0
    paired = other is not None and len(other["traj"]) == len(data["traj"]) and all(
        np.array_equal(other[k], data[k]) for k in ("traj", "frame", "row"))
    if other is not None and not paired:
        raise ValueError("the two fits are not of the same tracks: fit the same run store with trajectory_fit --cameras")
    if other is not None:
        good &= (other["flag"] & (SHORT | POOR | STILL)) == 0
    pos, vel, traj = data["pos"][good], data["vel"][good], data["traj"][good]
    if len(pos) < 1000:
        raise ValueError(f"only {len(pos)} usable points")
    grid = Grid.around(pos, cell)
    cells = grid.index(pos)  # the cells of the first fit's positions, for both: a paired comparison
    base = velocity_field(cells, vel, grid)
    if base.valid.sum() < 20:
        raise ValueError(f"only {int(base.valid.sum())} cells with enough points: use a larger --cell")
    weights = _bootstrap_weights(traj, bootstrap)
    boot = [velocity_field(cells, vel, grid, w).ratio for w in weights]
    box = float(np.min(np.array(grid.shape) * cell)) / 2
    sensitivity, detectable = {}, float("nan")
    for level in levels:
        changed = vel + smooth_error(pos, vel, level, box)
        diff = velocity_field(cells, changed, grid).ratio - base.ratio
        se = float(np.std([velocity_field(cells, changed, grid, w).ratio - b for w, b in zip(weights, boot, strict=True)]))
        sensitivity[level] = (diff, se)
        if np.isnan(detectable) and abs(diff) > 2 * se and diff > 0:
            detectable = level
    compare = None
    if other is not None:
        ov = other["vel"][good]
        theirs = velocity_field(cells, ov, grid)
        changes = [velocity_field(cells, ov, grid, w).ratio - b for w, b in zip(weights, boot, strict=True)]
        compare = (theirs.ratio, theirs.ratio - base.ratio, float(np.std(changes)))
    suspect_cell = base.valid & (np.abs(base.divergence) > z * np.maximum(base.sigma_div, 1e-12))
    suspect = np.zeros(len(data["traj"]), bool)
    where = np.flatnonzero(good)
    inside = cells >= 0
    suspect[where[inside]] = suspect_cell[cells[inside]]
    return Check(base.ratio, float(np.std(boot)), base.noise_share, int(base.valid.sum()), detectable, sensitivity,
                 suspect, float(suspect[good].mean()), compare)


def report(result: Check, cell: float, names: tuple = ("this fit", "the other fit")) -> str:
    lines = ["# Incompressibility check", "",
             f"Velocities averaged over the recording in {cell:g} mm cells ({result.n_cells} cells with enough points and "
             "neighbours). For an incompressible fluid the divergence of that field is zero.", "",
             f"False divergence: **{result.ratio:.3f}** of the velocity gradient (+- {result.ratio_se:.3f}). The scatter of "
             f"the velocities in the cells explains {100 * min(result.noise_share, 1):.0f} % of it; the rest is uneven "
             "sampling, wrong points, or errors that differ from place to place.", "",
             "How large a camera error this test could see (a smooth error whose velocity change varies in space by the "
             "given amount, as `vsc.run` reports a correction):", "",
             "| velocity change varying in space | change of the false divergence | standard error | seen |",
             "|---|---|---|---|"]
    for level, (diff, se) in result.sensitivity.items():
        lines.append(f"| {100 * level:g} % | {diff:+.4f} | {se:.4f} | {'yes' if diff > 2 * se else 'no'} |")
    if np.isnan(result.detectable):
        lines += ["", "**This recording cannot tell camera errors of these sizes apart by their divergence.**"]
    else:
        lines += ["", f"Camera errors that change the velocities by about {100 * result.detectable:g} % or more from place "
                      "to place are seen; smaller ones are not."]
    if result.compare is not None:
        theirs, change, se = result.compare
        verdict = ("not resolved: neither is shown to be better" if abs(change) <= 2 * se
                   else f"{names[1] if change < 0 else names[0]} is more nearly incompressible")
        lines += ["", "## Comparison on the same tracks", "",
                  f"{names[0]}: {result.ratio:.4f}; {names[1]}: {theirs:.4f}; change {change:+.4f} +- {se:.4f} "
                  f"({verdict})."]
    lines += ["", "## Post-filter", "",
              f"{100 * result.suspect_share:.1f} % of the usable points lie in cells whose divergence is more than "
              f"{SUSPECT_Z:g} standard errors from zero (`suspect` in divergence_check.npz). Look at where they are before "
              "dropping them: uneven sampling of an unsteady flow also gives such cells."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("fit", help="trajectory_fit.npz")
    parser.add_argument("--compare", help="trajectory_fit.npz of the same tracks with other cameras")
    parser.add_argument("--cell", type=float, default=4.0, help="cell size [mm]")
    parser.add_argument("--bootstrap", type=int, default=30)
    parser.add_argument("--out", help="folder for divergence_check.md and divergence_check.npz")
    args = parser.parse_args(argv)
    data = dict(np.load(args.fit))
    other = dict(np.load(args.compare)) if args.compare else None
    try:
        result = check(data, cell=args.cell, other=other, bootstrap=args.bootstrap)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    text = report(result, args.cell, (Path(args.fit).parent.name or "first", Path(args.compare).parent.name if args.compare else ""))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "divergence_check.md").write_text(text + "\n", encoding="utf-8")
        np.savez_compressed(out / "divergence_check.npz", suspect=np.asarray(result.suspect, bool))
    print(text)


if __name__ == "__main__":
    main()
